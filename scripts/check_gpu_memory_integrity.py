#!/usr/bin/env python3
"""Check whether GPU VRAM can round-trip known byte patterns without corruption."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent.health_probes import write_gpu_integrity_report  # noqa: E402
from matcurvs_patch.vision_compat import probe_gpu_memory_integrity  # noqa: E402


def _emit(result: dict, args: argparse.Namespace, exit_code: int) -> int:
    if args.report:
        try:
            write_gpu_integrity_report(
                args.report,
                result,
                probe="quick_vram_roundtrip",
                device=args.device,
            )
        except Exception as exc:
            print(
                f"Failed to write GPU integrity report {args.report}: "
                f"{type(exc).__name__}: {exc}",
                file=sys.stderr,
            )
            exit_code = 2
        else:
            print(
                f"GPU integrity state written to {args.report}",
                file=sys.stderr,
            )
    if args.as_json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    elif result.get("ok"):
        print(
            f"GPU memory probe passed: {args.size_mib} MiB x 2 patterns "
            f"on {args.device}"
        )
    else:
        print(result.get("message", "GPU memory probe failed"), file=sys.stderr)
    return exit_code


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--size-mib", type=int, default=256)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--json", action="store_true", dest="as_json")
    parser.add_argument(
        "--report",
        type=Path,
        help="write the machine-readable integrity state for /ready",
    )
    args = parser.parse_args()

    try:
        import torch
    except Exception as exc:
        result = {
            "ok": False,
            "status": "error",
            "size_mib": args.size_mib,
            "message": f"PyTorch unavailable: {type(exc).__name__}: {exc}",
        }
        return _emit(result, args, 2)

    result = probe_gpu_memory_integrity(
        torch,
        size_mib=args.size_mib,
        device=args.device,
    )
    return _emit(result, args, 0 if result.get("ok") else 1)


if __name__ == "__main__":
    raise SystemExit(main())
