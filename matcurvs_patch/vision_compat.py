"""Qwen-VL runtime compatibility guards.

##20261220 qing.zhou [PROJECT-ONLY] [UPSTREAM-COMPAT]
Transformers 4.57.6 validates image/video placeholder counts in Qwen3-VL and
Qwen2.5-VL by building a full 3-D boolean mask and indexing the embedding
tensor solely to call ``.numel()``. On PyTorch 2.5.1+cu124 with the local
RTX 3090 stack, that CUDA boolean-index path can return invalid indices after
a large vision model is loaded and trigger ``device-side assert triggered``.

The count is already available from the 2-D token mask, so the compatibility
shim performs the same validation as
``placeholder_count * hidden_size == image_features.numel()`` without running
the faulty indexing kernel. It is installed on the loaded inner model instance
only; no global Transformers classes or site-packages files are modified.
"""
from __future__ import annotations

from types import MethodType
from typing import Any


GPU_MEMORY_PROBE_MIB = 256


def probe_gpu_memory_integrity(
    torch_module: Any,
    *,
    size_mib: int = GPU_MEMORY_PROBE_MIB,
    device: str = "cuda:0",
) -> dict[str, Any]:
    """Detect reproducible stuck-bit faults with H2D/D2H pattern checks.

    Software allocators cannot reserve around defective physical VRAM cells.
    A 256 MiB block was the smallest reliable size on the local RTX 3090 to
    expose its stuck-at-1 cells: every 256 MiB allocation produced 171 bad
    bytes. We write 0x00 and 0xFF from CPU memory (avoiding a GPU fill kernel)
    and verify the D2H readback on CPU. Any mismatch makes the GPU unsafe for
    model inference because weights, masks, and index tensors can be silently
    corrupted.

    The temporary allocation is always released before returning. Unexpected
    probe failures are returned rather than raised so callers can degrade
    deterministically instead of poisoning their CUDA context.
    """
    size_bytes = max(1, int(size_mib)) * 1024 * 1024
    gpu_tensor = None
    cpu_source = None
    readback = None
    try:
        device_name = str(device or "")
        cuda = getattr(torch_module, "cuda", None)
        is_available = getattr(cuda, "is_available", None)
        if (
            not device_name.startswith("cuda")
            or not callable(is_available)
            or not is_available()
        ):
            return {
                "ok": False,
                "status": "error",
                "size_mib": int(size_mib),
                "message": (
                    "gpu_memory_probe_failed: CUDA device unavailable or "
                    f"invalid for integrity probe: {device_name or 'empty'}"
                ),
            }
        gpu_tensor = torch_module.empty(
            size_bytes,
            dtype=torch_module.uint8,
            device=device,
        )
        cpu_source = torch_module.empty(
            size_bytes,
            dtype=torch_module.uint8,
            device="cpu",
        )
        for pattern in (0x00, 0xFF):
            cpu_source.fill_(pattern)
            gpu_tensor.copy_(cpu_source, non_blocking=False)
            torch_module.cuda.synchronize()
            readback = gpu_tensor.cpu()
            if torch_module.equal(readback, cpu_source):
                continue
            mismatches = readback != cpu_source
            bad_count = int(mismatches.sum().item())
            first_index = int(mismatches.nonzero()[0].item())
            expected = int(cpu_source[first_index].item())
            observed = int(readback[first_index].item())
            message = (
                "gpu_memory_integrity_failed: "
                f"{bad_count} byte mismatches in {int(size_mib)} MiB "
                f"pattern=0x{pattern:02x} probe; first offset={first_index}, "
                f"expected=0x{expected:02x}, observed=0x{observed:02x}. "
                "GPU VRAM is unreliable; do not run model inference on this GPU "
                "until it is reset or replaced. Deterministic CV fallback is safe."
            )
            return {
                "ok": False,
                "status": "failed",
                "size_mib": int(size_mib),
                "pattern": pattern,
                "mismatch_count": bad_count,
                "first_offset": first_index,
                "expected": expected,
                "observed": observed,
                "message": message,
            }
        return {
            "ok": True,
            "status": "passed",
            "size_mib": int(size_mib),
            "patterns_checked": [0x00, 0xFF],
        }
    except Exception as exc:
        return {
            "ok": False,
            "status": "error",
            "size_mib": int(size_mib),
            "message": f"gpu_memory_probe_failed: {type(exc).__name__}: {exc}",
        }
    finally:
        try:
            del gpu_tensor, cpu_source, readback
        except Exception:
            pass
        try:
            if torch_module.cuda.is_available():
                torch_module.cuda.empty_cache()
        except Exception:
            pass


def _validate_feature_count(
    *,
    placeholder_mask: Any,
    inputs_embeds: Any,
    features: Any,
    label: str,
) -> None:
    """Validate feature cardinality without boolean-indexing ``inputs_embeds``."""
    if features is None:
        return
    expected = int(placeholder_mask.sum().item()) * int(inputs_embeds.shape[-1])
    if expected != int(features.numel()):
        raise ValueError(
            f"{label} features and tokens do not match: "
            f"tokens: {int(placeholder_mask.sum().item())}, "
            f"features {features.shape[0]}"
        )


def _qwen_vl_placeholder_mask_compat(
    self: Any,
    input_ids: Any,
    inputs_embeds: Any,
    image_features: Any = None,
    video_features: Any = None,
) -> tuple[Any, Any]:
    """Compatibility replacement for Qwen-VL ``get_placeholder_mask``.

    The return contract is identical to Transformers 4.57.x: two expanded
    boolean masks shaped like ``inputs_embeds``. Only the count validation is
    changed, avoiding a CUDA boolean-index kernel whose result is used nowhere
    except ``.numel()``.
    """
    if input_ids is None:
        # Kept structurally identical to upstream for the inputs_embeds path.
        import torch

        image_token = torch.tensor(
            self.config.image_token_id,
            dtype=torch.long,
            device=inputs_embeds.device,
        )
        video_token = torch.tensor(
            self.config.video_token_id,
            dtype=torch.long,
            device=inputs_embeds.device,
        )
        image_tokens_2d = (
            inputs_embeds == self.get_input_embeddings()(image_token)
        ).all(-1)
        video_tokens_2d = (
            inputs_embeds == self.get_input_embeddings()(video_token)
        ).all(-1)
    else:
        image_tokens_2d = input_ids == self.config.image_token_id
        video_tokens_2d = input_ids == self.config.video_token_id

    # A stride-0 expanded mask is what upstream passes to ``masked_scatter``.
    # Materializing the small (sequence_len x hidden_size) Boolean buffer avoids
    # intermittent illegal-memory-access failures in the same PyTorch build.
    image_mask = (
        image_tokens_2d.unsqueeze(-1)
        .expand_as(inputs_embeds)
        .to(inputs_embeds.device)
        .contiguous()
    )
    _validate_feature_count(
        placeholder_mask=image_tokens_2d,
        inputs_embeds=inputs_embeds,
        features=image_features,
        label="Image",
    )

    video_mask = (
        video_tokens_2d.unsqueeze(-1)
        .expand_as(inputs_embeds)
        .to(inputs_embeds.device)
        .contiguous()
    )
    _validate_feature_count(
        placeholder_mask=video_tokens_2d,
        inputs_embeds=inputs_embeds,
        features=video_features,
        label="Videos",
    )
    return image_mask, video_mask


def install_qwen_vl_placeholder_compat(generation_model: Any) -> bool:
    """Bind the safe placeholder check to a loaded Qwen-VL inner model.

    Returns ``True`` when the guard was installed or was already present, and
    ``False`` when the object does not expose the expected Transformers layout.
    The instance-only binding keeps mocks and unrelated models untouched.
    """
    inner_model = getattr(generation_model, "model", None)
    if inner_model is None or not hasattr(inner_model, "get_placeholder_mask"):
        return False
    if getattr(inner_model, "_matai_qwen_vl_placeholder_compat", False):
        return True
    inner_model.get_placeholder_mask = MethodType(
        _qwen_vl_placeholder_mask_compat,
        inner_model,
    )
    inner_model._matai_qwen_vl_placeholder_compat = True
    return True
