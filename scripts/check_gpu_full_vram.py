#!/usr/bin/env python3
"""Reserve a large VRAM working set and verify byte patterns round-trip.

This complements ``check_gpu_memory_integrity.py`` (256 MiB probe).  It allocates
the requested total memory in small chunks in one CUDA process, writes every
chunk from CPU memory, then reads all chunks back and compares them.  A mismatch
means one GPU allocation failed to preserve written bytes; OOM is reported
separately as an allocation failure rather than a corruption result.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent.health_probes import write_gpu_integrity_report  # noqa: E402


DEFAULT_PATTERNS = (0x00, 0xFF)


def _parse_patterns(raw: str) -> tuple[int, ...]:
    values: list[int] = []
    for part in raw.split(","):
        item = part.strip().lower().replace("_", "")
        if not item:
            continue
        value = int(item, 0)
        if not 0 <= value <= 0xFF:
            raise argparse.ArgumentTypeError(
                f"pattern must be in range 0x00..0xFF: {part!r}"
            )
        values.append(value)
    if not values:
        raise argparse.ArgumentTypeError("at least one pattern is required")
    return tuple(values)


def _emit(result: dict[str, Any], as_json: bool) -> None:
    if as_json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return
    if result.get("ok"):
        print(
            "GPU full-VRAM check passed: "
            f"{result['allocated_gib']:.2f} GiB × {result['rounds']} rounds"
        )
        return
    failure = result.get("failure")
    if isinstance(failure, dict):
        print(
            "GPU full-VRAM check failed: "
            f"round={failure['round']} pattern=0x{failure['pattern']:02x} "
            f"global_offset={failure['global_offset']} "
            f"expected=0x{failure['expected']:02x} "
            f"observed=0x{failure['observed']:02x}",
            file=sys.stderr,
        )
    else:
        print(result.get("message", "GPU full-VRAM check failed"), file=sys.stderr)


def _finish(
    result: dict[str, Any],
    args: argparse.Namespace,
    exit_code: int,
) -> int:
    if args.report:
        try:
            write_gpu_integrity_report(
                args.report,
                result,
                probe="full_vram_roundtrip",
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
    _emit(result, args.as_json)
    return exit_code


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Allocate a large chunked GPU buffer and verify CPU->GPU->CPU "
            "byte-pattern integrity in a single process."
        )
    )
    parser.add_argument(
        "--total-gib",
        type=float,
        default=16.0,
        help="total VRAM to reserve in GiB (default: 16)",
    )
    parser.add_argument(
        "--chunk-mib",
        type=int,
        default=256,
        help="size of each reserved chunk in MiB (default: 256)",
    )
    parser.add_argument(
        "--rounds",
        type=int,
        default=3,
        help="number of write/readback rounds (default: 3)",
    )
    parser.add_argument(
        "--device",
        default="cuda:0",
        help="CUDA device string (default: cuda:0)",
    )
    parser.add_argument(
        "--patterns",
        type=_parse_patterns,
        default=DEFAULT_PATTERNS,
        help="comma-separated byte patterns, for example 0x00,0xFF",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="emit a machine-readable JSON result",
    )
    parser.add_argument(
        "--report",
        type=Path,
        help="write the machine-readable integrity state for /ready",
    )
    args = parser.parse_args()

    total_mib = int(round(args.total_gib * 1024))
    if total_mib <= 0 or args.chunk_mib <= 0 or args.rounds <= 0:
        parser.error("--total-gib, --chunk-mib and --rounds must be positive")
    if total_mib % args.chunk_mib:
        parser.error("total MiB must be divisible by --chunk-mib")
    chunks = total_mib // args.chunk_mib
    chunk_bytes = args.chunk_mib * 1024 * 1024
    allocated_gib = chunks * args.chunk_mib / 1024.0

    base_result: dict[str, Any] = {
        "ok": False,
        "status": "error",
        "device": args.device,
        "allocated_gib": allocated_gib,
        "chunk_mib": args.chunk_mib,
        "chunks": chunks,
        "rounds": args.rounds,
        "patterns": [int(value) for value in args.patterns],
        "completed_rounds": 0,
    }

    try:
        import torch
    except Exception as exc:  # pragma: no cover - dependency failure
        base_result["message"] = f"PyTorch unavailable: {type(exc).__name__}: {exc}"
        return _finish(base_result, args, 2)

    if not torch.cuda.is_available():
        base_result["message"] = "CUDA is not available"
        return _finish(base_result, args, 2)

    try:
        torch.cuda.init()
        free_bytes, total_bytes = torch.cuda.mem_get_info(args.device)
    except Exception as exc:  # pragma: no cover - driver/runtime failure
        base_result["message"] = (
            f"CUDA initialization failed: {type(exc).__name__}: {exc}"
        )
        return _finish(base_result, args, 2)

    base_result.update(
        {
            "gpu": torch.cuda.get_device_name(args.device),
            "total_vram_gib": round(total_bytes / (1024 ** 3), 3),
            "free_before_gib": round(free_bytes / (1024 ** 3), 3),
        }
    )

    src = None
    dst = None
    gpu_chunks = []
    try:
        src = torch.empty(chunk_bytes, dtype=torch.uint8, device="cpu")
        dst = torch.empty(chunk_bytes, dtype=torch.uint8, device="cpu")
        for _ in range(chunks):
            gpu_chunks.append(
                torch.empty(chunk_bytes, dtype=torch.uint8, device=args.device)
            )
        torch.cuda.synchronize(args.device)

        for round_index in range(1, args.rounds + 1):
            for pattern in args.patterns:
                src.fill_(pattern)
                for chunk in gpu_chunks:
                    chunk.copy_(src, non_blocking=False)
                torch.cuda.synchronize(args.device)

                for block_index, chunk in enumerate(gpu_chunks):
                    dst.copy_(chunk)
                    if torch.equal(dst, src):
                        continue

                    mismatch = dst != src
                    mismatch_count = int(mismatch.sum().item())
                    first = int(torch.nonzero(mismatch, as_tuple=False)[0].item())
                    failure = {
                        "round": round_index,
                        "pattern": int(pattern),
                        "block_index": block_index,
                        "block_offset": first,
                        "global_offset": block_index * chunk_bytes + first,
                        "mismatch_count": mismatch_count,
                        "expected": int(src[first].item()),
                        "observed": int(dst[first].item()),
                    }
                    base_result.update(
                        {
                            "status": "failed",
                            "failure": failure,
                            "message": (
                                "gpu_memory_integrity_failed: "
                                f"{mismatch_count} byte mismatches in chunk "
                                f"{block_index} round {round_index} pattern "
                                f"0x{pattern:02x}; first block offset={first}, "
                                f"global offset={failure['global_offset']}; "
                                f"expected=0x{failure['expected']:02x}, "
                                f"observed=0x{failure['observed']:02x}"
                            ),
                        }
                    )
                    return _finish(base_result, args, 1)
            base_result["completed_rounds"] = round_index

        base_result.update({"ok": True, "status": "passed"})
        base_result["message"] = (
            f"all {chunks} chunks survived {args.rounds} rounds across "
            f"{len(args.patterns)} byte patterns"
        )
        return _finish(base_result, args, 0)
    except Exception as exc:
        is_oom = type(exc).__name__ == "OutOfMemoryError" or "out of memory" in str(exc).lower()
        base_result.update(
            {
                "status": "allocation_failed" if is_oom else "error",
                "message": f"{type(exc).__name__}: {exc}",
            }
        )
        return _finish(base_result, args, 2)
    finally:
        gpu_chunks.clear()
        src = None
        dst = None
        try:
            torch.cuda.empty_cache()
            if torch.cuda.is_available():
                torch.cuda.synchronize(args.device)
        except Exception:
            pass


if __name__ == "__main__":
    raise SystemExit(main())
