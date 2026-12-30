#!/usr/bin/env python3
"""Load one local Qwen-VL directory and execute one minimal real inference."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def probe_vision_model(
    model_path: str | Path,
    *,
    model_id: str = "vision",
    device: str = "cpu",
    max_new_tokens: int = 1,
) -> dict[str, Any]:
    path = Path(model_path).expanduser().resolve()
    if not path.is_dir():
        return {
            "ok": False,
            "loaded": False,
            "inference_ok": False,
            "reason": f"model_directory_missing:{path}",
        }
    started = time.monotonic()
    try:
        import torch
        from PIL import Image
        from transformers import (
            AutoProcessor,
            Qwen2_5_VLForConditionalGeneration,
            Qwen3VLForConditionalGeneration,
        )

        from matcurvs_patch.vision_compat import install_qwen_vl_placeholder_compat

        processor = AutoProcessor.from_pretrained(
            str(path),
            local_files_only=True,
        )
        model_class = (
            Qwen2_5_VLForConditionalGeneration
            if model_id == "vision-qwen2-5-vl-7b" or "qwen2.5" in path.name.lower()
            else Qwen3VLForConditionalGeneration
        )
        model = model_class.from_pretrained(
            str(path),
            dtype=torch.float32,
            attn_implementation="sdpa",
            low_cpu_mem_usage=True,
            local_files_only=True,
        ).to(device).eval()
        install_qwen_vl_placeholder_compat(model)
        load_seconds = round(time.monotonic() - started, 3)

        image = Image.new("RGB", (32, 32), color=(255, 255, 255))
        messages = [{
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": "What color is this image? Answer in one word."},
            ],
        }]
        inputs = processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        )
        inputs = {
            key: value.to(device) if isinstance(value, torch.Tensor) else value
            for key, value in inputs.items()
        }
        inference_started = time.monotonic()
        with torch.inference_mode():
            generated = model.generate(
                **inputs,
                max_new_tokens=max(1, int(max_new_tokens)),
                do_sample=False,
            )
        inference_seconds = round(time.monotonic() - inference_started, 3)
        input_length = int(inputs["input_ids"].shape[-1])
        new_tokens = max(0, int(generated.shape[-1]) - input_length)
        ok = bool(generated.numel() > 0 and torch.isfinite(generated.float()).all())
        return {
            "ok": ok,
            "loaded": True,
            "inference_ok": ok,
            "device": device,
            "model_class": model_class.__name__,
            "load_seconds": load_seconds,
            "inference_seconds": inference_seconds,
            "input_tokens": input_length,
            "generated_tokens": new_tokens,
            "output_tensor_shape": list(generated.shape),
        }
    except Exception as exc:
        return {
            "ok": False,
            "loaded": False,
            "inference_ok": False,
            "duration_ms": round((time.monotonic() - started) * 1000.0, 3),
            "reason": f"{type(exc).__name__}: {exc}",
        }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--model-id", default="vision")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--max-new-tokens", type=int, default=1)
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args(argv)
    result = probe_vision_model(
        args.model_path,
        model_id=args.model_id,
        device=args.device,
        max_new_tokens=args.max_new_tokens,
    )
    if args.as_json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    elif result.get("ok"):
        print(
            f"loaded {args.model_id} in {result.get('load_seconds')}s; "
            f"inference {result.get('inference_seconds')}s"
        )
    else:
        print(result.get("reason") or "vision probe failed", file=sys.stderr)
    return 0 if result.get("ok") else 2


if __name__ == "__main__":
    raise SystemExit(main())
