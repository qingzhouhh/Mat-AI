#!/usr/bin/env python3
"""Audit candidate overlays independently, then compare their visual scores."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


PROMPT = """You receive two images:
1. SOURCE IMAGE: the original scientific chart.
2. CANDIDATE OVERLAY: predicted colored curves drawn over the same image.

Audit only the candidate overlay against the source. Check whether it follows
the actual data ink, preserves peaks and troughs, avoids axes/text/arrows,
separates curves at crossings, and has the right number of data curves. A
smooth predicted line is wrong if it misses a visible peak, draws a long
straight chord through a curved region, or follows the wrong curve.

Return only strict JSON:
{
  "quality": 0.0,
  "overlay_curve_count": integer,
  "source_curve_count": integer,
  "follows_source_ink": true,
  "errors": ["missed_peak|followed_axis|followed_text|followed_arrow|merged_curves|wrong_branch|broken_curve|false_curve|count_mismatch"],
  "reason": "one short visible-evidence sentence"
}

quality=1.0 means every predicted data curve follows the source. quality=0.0
means the overlay is unusable. Do not include markdown.
/no_think"""


def _parse_json(text: str) -> dict:
    match = re.search(r"\{.*\}", text, re.S)
    if match:
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            pass
    return {
        "quality": 0.0,
        "parse_error": True,
        "raw": text[:2000],
    }


def _score(judgment: dict) -> tuple[float, int]:
    try:
        quality = float(judgment.get("quality", 0.0))
    except (TypeError, ValueError):
        quality = 0.0
    errors = judgment.get("errors") or []
    return max(0.0, min(1.0, quality)), len(errors)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--model-root",
        type=Path,
        default=Path(
            "/root/autodl-tmp/local-llama/models/Qwen2.5-VL-7B-Instruct"
        ),
    )
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--max-new-tokens", type=int, default=400)
    parser.add_argument("--winner-margin", type=float, default=0.15)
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
    results = []
    for index, row in enumerate(rows, 1):
        candidate_judgments = {}
        for candidate in ("plottracer", "instance"):
            messages = [{
                "role": "user",
                "content": [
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
                        )[candidate],
                    },
                    {"type": "text", "text": PROMPT},
                ],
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
            candidate_judgments[candidate] = {
                "judgment": judgment,
                "raw_response": raw[:4000],
                "score": _score(judgment),
            }
        plot_quality, plot_errors = candidate_judgments[
            "plottracer"
        ]["score"]
        inst_quality, inst_errors = candidate_judgments[
            "instance"
        ]["score"]
        quality_delta = inst_quality - plot_quality
        error_delta = plot_errors - inst_errors
        if quality_delta >= args.winner_margin and error_delta >= 0:
            winner = "instance"
        elif -quality_delta >= args.winner_margin and error_delta <= 0:
            winner = "plottracer"
        elif plot_quality <= 0.2 and inst_quality <= 0.2:
            winner = "both_bad"
        else:
            winner = "tie"
        result = {
            "image_id": row["image_id"],
            "source_image": row["source_image"],
            "candidates": candidate_judgments,
            "quality_delta_instance_minus_plottracer": quality_delta,
            "error_delta_plottracer_minus_instance": error_delta,
            "judged_candidate": winner,
            "evaluation_only": row.get("evaluation_only"),
        }
        results.append(result)
        (args.output / f"{row['image_id']}.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(json.dumps({
            "index": index,
            "panels": len(rows),
            "image_id": row["image_id"],
            "winner": winner,
            "plottracer_quality": plot_quality,
            "instance_quality": inst_quality,
            "plottracer_errors": plot_errors,
            "instance_errors": inst_errors,
        }, ensure_ascii=False), flush=True)
    summary = {
        "manifest": str(args.manifest),
        "model_root": str(args.model_root),
        "winner_margin": args.winner_margin,
        "panels": len(results),
        "judged_counts": {
            candidate: sum(
                row["judged_candidate"] == candidate
                for row in results
            )
            for candidate in (
                "plottracer",
                "instance",
                "tie",
                "both_bad",
            )
        },
        "parse_errors": sum(
            bool(
                candidate["judgment"].get("parse_error")
            )
            for row in results
            for candidate in row["candidates"].values()
        ),
        "rows": results,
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
