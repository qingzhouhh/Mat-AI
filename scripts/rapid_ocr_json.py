#!/usr/bin/env python3
"""Run RapidOCR in its isolated environment and emit JSON detections."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
from rapidocr import RapidOCR


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    image = cv2.imread(args.image, cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(args.image)
    output = RapidOCR()(image)
    result = {
        "boxes": output.boxes.tolist() if output.boxes is not None else [],
        "texts": list(output.txts or []),
        "scores": list(output.scores or []),
    }
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({
        "detections": len(result["texts"]),
        "output": str(path),
    }))


if __name__ == "__main__":
    main()
