#!/usr/bin/env python3
"""Generate structured VLM proposals for instance-review tasks."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


PROMPT = """You are auditing an overlaid scientific line-chart panel.
The image contains colored curve instance overlays and yellow overlap regions.
Do not assign ambiguous crossing pixels to a curve.

Return only JSON:
{
  "operations": [
    {
      "edit": "split|merge|delete|relabel|crossing_tail_swap",
      "curve_ids": [integer],
      "region_bbox_xyxy": [x0, y0, x1, y1],
      "confidence": 0.0,
      "reason": "short visual evidence"
    }
  ]
}

Return {"operations": []} when the provided instance overlay is already
acceptable. Use image pixel coordinates for bbox.
"""


def _parse_json(text: str):
    start = text.find("{")
    end = text.rfind("}")
    if start >= 0 and end > start:
        try:
            return json.loads(text[start:end + 1])
        except json.JSONDecodeError:
            pass
    return {"operations": [], "parse_error": True, "raw": text[:2000]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queue", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=5)
    parser.add_argument(
        "--model-root",
        type=Path,
        default=Path(
            "/root/autodl-tmp/local-llama/models/Qwen3-VL-4B-Instruct"
        ),
    )
    parser.add_argument("--max-new-tokens", type=int, default=700)
    args = parser.parse_args()

    import torch
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    from qwen_vl_utils import process_vision_info

    queue = json.loads(args.queue.read_text(encoding="utf-8"))
    tasks = queue.get("tasks", [])[: max(1, int(args.limit))]
    processor = AutoProcessor.from_pretrained(
        str(args.model_root),
        local_files_only=True,
    )
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        str(args.model_root),
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map="auto",
        local_files_only=True,
    )
    model.eval()
    proposal_dir = args.output / "proposals"
    proposal_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for task in tasks:
        task_path = Path(task["task_file"])
        task_payload = json.loads(task_path.read_text(encoding="utf-8"))
        messages = [{
            "role": "user",
            "content": [
                {"type": "image", "image": task["preview"]},
                {
                    "type": "text",
                    "text": (
                        PROMPT
                        + "\nTask metadata: "
                        + json.dumps(task_payload.get("metrics", {}))
                    ),
                },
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
        proposal = _parse_json(raw)
        proposal_payload = {
            "task_id": task["task_id"],
            "image_id": task["image_id"],
            "task_file": str(task_path),
            "preview": task["preview"],
            "model": str(args.model_root),
            "proposal": proposal,
            "raw_response": raw[:4000],
        }
        proposal_path = proposal_dir / f"{task['task_id']}.json"
        proposal_path.write_text(
            json.dumps(proposal_payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        rows.append({
            "task_id": task["task_id"],
            "operations": len(proposal.get("operations") or []),
            "parse_error": bool(proposal.get("parse_error")),
            "proposal_file": str(proposal_path),
        })
        print(json.dumps(rows[-1], ensure_ascii=False), flush=True)
    summary = {
        "queue": str(args.queue),
        "tasks": len(rows),
        "operations": sum(row["operations"] for row in rows),
        "parse_errors": sum(row["parse_error"] for row in rows),
        "rows": rows,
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
