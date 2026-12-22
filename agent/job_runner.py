"""Execute one worker handler in an isolated child process."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

from agent.errors import classify_exception


def _write_result(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, default=str),
        encoding="utf-8",
    )
    os.replace(temporary, path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--operation", required=True)
    parser.add_argument("--result-file", type=Path, required=True)
    args = parser.parse_args()

    from agent.worker import HANDLERS

    payload = json.load(sys.stdin)
    job = payload.pop("_job")
    handler = HANDLERS.get(args.operation)
    if handler is None:
        _write_result(args.result_file, {
            "ok": False,
            "error": {
                "error_code": "unsupported_operation",
                "error_class": "input_invalid",
                "retryable": False,
                "error_detail": args.operation,
            },
        })
        return
    try:
        result = handler(payload, job)
        _write_result(args.result_file, {"ok": True, "result": result})
    except BaseException as exc:
        error = classify_exception(exc)
        _write_result(args.result_file, {
            "ok": False,
            "error": error.to_dict(),
        })


if __name__ == "__main__":
    main()
