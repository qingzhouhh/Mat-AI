#!/usr/bin/env python3
"""Use a local Qwen-VL model to blindly compare candidate curve overlays."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


PROMPT = """You are comparing two digitized line-chart candidates with the source image.
The image is a 2x2 comparison:
1. Top-left: SOURCE IMAGE.
2. Top-right: CANDIDATE A drawn over the source.
3. Bottom-left: the same SOURCE IMAGE.
4. Bottom-right: CANDIDATE B drawn over the source.

Your task is visual ranking only. Do not use outside knowledge.
Check whether each candidate follows the actual data ink, preserves peaks and
troughs, avoids axes/text/arrows, separates curves at crossings, and has the
right number of data curves. A smooth line is still wrong if it misses a peak,
draws a long straight chord through a curved region, or follows the wrong
visible curve. Do not default to tie. Choose a winner whenever one candidate
has visibly fewer errors. Use tie only when the two overlays are effectively
equivalent.

Return only strict JSON:
{
  "winner": "A|B|tie|both_bad",
  "confidence": 0.0,
  "source_curve_count": integer,
  "candidate_a_curve_count": integer,
  "candidate_b_curve_count": integer,
  "candidate_a_errors": ["missed_peak|followed_axis|followed_text|followed_arrow|merged_curves|wrong_branch|broken_curve|false_curve|count_mismatch"],
  "candidate_b_errors": ["..."],
  "reason": "one short sentence based on visible ink"
}

Use both_bad when neither candidate follows the source sufficiently. Do not
include markdown.
/no_think"""


MULTI_IMAGE_PROMPT = """You are comparing two digitized line-chart candidates.
You receive three images in this order:
1. SOURCE IMAGE: the original chart.
2. CANDIDATE A: colored predicted curves drawn over the source.
3. CANDIDATE B: another colored prediction drawn over the source.

Use images 2 and 3 against image 1. Check whether each candidate follows the
actual data ink, preserves peaks and troughs, avoids axes/text/arrows, separates
curves at crossings, and has the right number of data curves. A smooth line is
wrong if it misses a peak, crosses a curved region with a long straight chord,
or follows the wrong curve. Do not default to tie. Choose a winner whenever one
candidate has visibly fewer errors. Use tie only when they are effectively
equivalent.

Return only strict JSON:
{
  "winner": "A|B|tie|both_bad",
  "confidence": 0.0,
  "source_curve_count": integer,
  "candidate_a_curve_count": integer,
  "candidate_b_curve_count": integer,
  "candidate_a_errors": ["missed_peak|followed_axis|followed_text|followed_arrow|merged_curves|wrong_branch|broken_curve|false_curve|count_mismatch"],
  "candidate_b_errors": ["..."],
  "reason": "one short sentence based on visible ink"
}
/no_think"""


def _parse_json(text: str) -> dict:
    match = re.search(r"\{.*\}", text, re.S)
    if match:
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            pass
    return {
        "winner": "parse_error",
        "confidence": 0.0,
        "parse_error": True,
        "raw": text[:2000],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--model-root",
        type=Path,
        default=Path(
            "/root/autodl-tmp/local-llama/models/Qwen3-VL-4B-Instruct"
        ),
    )
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--max-new-tokens", type=int, default=500)
    parser.add_argument(
        "--layout",
        choices=["multi_image", "composite"],
        default="multi_image",
    )
    args = parser.parse_args()

    import torch
    from qwen_vl_utils import process_vision_info
    from transformers import AutoProcessor
    if args.model_root.name.startswith("Qwen2.5"):
        from transformers import Qwen2_5_VLForConditionalGeneration as ModelClass
    else:
        from transformers import Qwen3VLForConditionalGeneration as ModelClass

    payload = json.loads(args.manifest.read_text(encoding="utf-8"))
    rows = payload.get("rows", [])
    if args.limit > 0:
        rows = rows[:args.limit]
    processor = AutoProcessor.from_pretrained(
        str(args.model_root),
        local_files_only=True,
    )
    model = ModelClass.from_pretrained(
        str(args.model_root),
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map="auto",
        local_files_only=True,
    )
    model.eval()
    args.output.mkdir(parents=True, exist_ok=True)
    judgments = []
    for index, row in enumerate(rows, 1):
        if args.layout == "multi_image" and row.get("candidate_overlays"):
            content = [
                {
                    "type": "image",
                    "image": row.get(
                        "source_crop_image",
                        row["source_image"],
                    ),
                },
                {
                    "type": "image",
                    "image": row.get(
                        "candidate_overlay_crops",
                        row["candidate_overlays"],
                    )[row["blind_map"]["A"]],
                },
                {
                    "type": "image",
                    "image": row.get(
                        "candidate_overlay_crops",
                        row["candidate_overlays"],
                    )[row["blind_map"]["B"]],
                },
                {"type": "text", "text": MULTI_IMAGE_PROMPT},
            ]
        else:
            content = [
                {
                    "type": "image",
                    "image": row.get(
                        "comparison_image_vertical",
                        row["comparison_image"],
                    ),
                },
                {"type": "text", "text": PROMPT},
            ]
        messages = [{
            "role": "user",
            "content": content,
        }]
        prompt = processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = processor(
            text=[prompt],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        ).to(model.device)
        with torch.inference_mode():
            generated = model.generate(
                **inputs,
                do_sample=False,
                max_new_tokens=max(64, int(args.max_new_tokens)),
            )
        trimmed = [
            output_ids[len(input_ids):]
            for input_ids, output_ids in zip(
                inputs.input_ids,
                generated,
            )
        ]
        raw = processor.batch_decode(
            trimmed,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0].strip()
        judgment = _parse_json(raw)
        blind_winner = str(judgment.get("winner", "parse_error"))
        judged_candidate = (
            row["blind_map"].get(blind_winner, blind_winner)
            if blind_winner in {"A", "B"}
            else blind_winner
        )
        result = {
            "image_id": row["image_id"],
            "comparison_image": row["comparison_image"],
            "blind_map": row["blind_map"],
            "judgment": judgment,
            "judged_candidate": judged_candidate,
            "evaluation_only": row.get("evaluation_only"),
            "raw_response": raw[:4000],
        }
        judgments.append(result)
        (args.output / f"{row['image_id']}.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(json.dumps({
            "index": index,
            "panels": len(rows),
            "image_id": row["image_id"],
            "judged_candidate": judged_candidate,
            "winner_blind": blind_winner,
            "confidence": judgment.get("confidence"),
        }, ensure_ascii=False), flush=True)

    summary = {
        "manifest": str(args.manifest),
        "model_root": str(args.model_root),
        "panels": len(judgments),
        "parse_errors": sum(
            bool(row["judgment"].get("parse_error"))
            for row in judgments
        ),
        "judged_counts": {
            value: sum(
                row["judged_candidate"] == value
                for row in judgments
            )
            for value in (
                "plottracer",
                "instance",
                "tie",
                "both_bad",
                "parse_error",
            )
        },
        "rows": judgments,
    }
    (args.output / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps({
        key: value for key, value in summary.items() if key != "rows"
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
