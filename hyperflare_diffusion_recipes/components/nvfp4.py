# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Online NVFP4 linear quantization and CUDA-graph-safe `b12x` W4A16 GEMM execution.

Converts BF16 `nn.Linear` weights into packed `b12x.gemm.blockscaled.NVFP4LinearWeight`
storage (`uint8` packed E2M1 nibbles, F8_128x4-swizzled per-16 `float8_e4m3fn`
scales, and scalar `float32` global multiplier) during loading, and executes BF16
activations against packed NVFP4 weights via `b12x.gemm.blockscaled` on SM120/SM121.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from typing import Any

from ignition.preparation.persistent import persistent_empty
from ignition.preparation.rebuild_manifest import declare_container_fields, weight_container
from ignition.preparation.tensor_metadata import record_numeric_tensor
import torch
import torch.nn as nn
import torch.nn.functional as F

# Declare weight-bearing fields of b12x NVFP4 packed containers so `declared_views()`
# classifies packed FP4 values, swizzled E4M3 scales, and global multipliers as stored
# weights while excluding shared workspace scratch from `weights/`.
declare_container_fields(
    "b12x.gemm.blockscaled._a16.NVFP4LinearWeight",
    ("values", "scale_mma", "global_scale", "activation_global_scale"),
)

_E2M1_BOUNDS: tuple[float, ...] = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)
_E2M1_LEVELS: tuple[float, ...] = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
# Candidate multipliers around amax / 6.0 evaluated per 16-element block. Evaluating
# 1.0 first guarantees every block achieves unweighted MSE at most round-to-nearest.
_NVFP4_SCALE_MULTIPLIERS: tuple[float, ...] = (
    1.0,
    0.65,
    0.6875,
    0.725,
    0.7625,
    0.80,
    0.8375,
    0.875,
    0.9125,
    0.95,
    0.9875,
    1.025,
    1.0625,
    1.10,
    1.1375,
    1.175,
    1.2125,
    1.25,
    1.2875,
    1.325,
    1.3625,
    1.40,
    1.4375,
    1.475,
    1.5125,
    1.55,
)
_MAX_CHUNK_FP32_BYTES = 64 << 20


def _record_tensor(tensor: torch.Tensor | None, *, core_storage: Any = None) -> None:
    if tensor is None or not isinstance(tensor, torch.Tensor) or tensor.is_meta or tensor.numel() == 0:
        return
    record_numeric_tensor(tensor)
    if core_storage is not None:
        numeric_storage = getattr(core_storage, "numeric_storage", None)
        if numeric_storage is not None:
            numeric_storage.record(tensor)


@torch.no_grad()
def quantize_bf16_linear_as_nvfp4(
    weight: torch.Tensor,
    *,
    chunk_rows: int | None = None,
    core_storage: Any = None,
) -> Any:
    """Convert a 2-D BF16 CUDA projection matrix to packed `b12x` NVFP4 storage.

    Selects per-16-element E4M3 block scales by MSE search around `amax / 6.0`
    under a per-tensor FP32 global multiplier `max_abs / (6.0 * 448.0)` and packs
    swizzled F8_128x4 scales directly into persistent storage when active.
    """
    from b12x.gemm.blockscaled import pack_weight, scale_storage, weight_parts
    from b12x.quantization import swizzle_block_scale

    if (
        weight.ndim != 2
        or weight.dtype != torch.bfloat16
        or not weight.is_cuda
        or min(weight.shape) <= 0
        or weight.shape[0] % 8 != 0
        or weight.shape[1] % 16 != 0
    ):
        raise ValueError(
            "NVFP4 conversion requires a 2-D BF16 CUDA weight matrix with 8-aligned output rows "
            f"and 16-aligned input columns, got shape={tuple(weight.shape)} dtype={weight.dtype} "
            f"device={weight.device}"
        )
    if not bool(torch.isfinite(weight).all()):
        raise ValueError("NVFP4 conversion requires finite BF16 weights")

    rows, columns = weight.shape
    padded = (columns + 63) // 64 * 64
    source = weight if columns == padded else F.pad(weight, (0, padded - columns))
    device = source.device

    if chunk_rows is None:
        row_fp32_bytes = max(1, padded * 4)
        resolved_chunk = max(8, min(rows, _MAX_CHUNK_FP32_BYTES // row_fp32_bytes))
    else:
        if type(chunk_rows) is not int or chunk_rows < 1:
            raise ValueError(f"chunk_rows must be a positive integer, got {chunk_rows!r}")
        resolved_chunk = min(rows, chunk_rows)

    def _alloc_persistent(
        shape: tuple[int, ...],
        *,
        dtype: torch.dtype,
        device: torch.device = device,
    ) -> torch.Tensor:
        if core_storage is not None and device.type == "cuda":
            return persistent_empty(shape, dtype, device)
        return torch.empty(shape, dtype=dtype, device=device)

    max_abs = source.abs().amax().float().clamp_min(1e-8)
    inv_global = (6.0 * 448.0) / max_abs

    values = _alloc_persistent((rows, padded // 2), dtype=torch.uint8, device=device)
    scales = torch.empty((rows, padded // 16), dtype=torch.float8_e4m3fn, device=device)
    bounds = torch.tensor(_E2M1_BOUNDS, dtype=torch.float32, device=device)
    levels = torch.tensor(_E2M1_LEVELS, dtype=torch.float32, device=device)

    for start in range(0, rows, resolved_chunk):
        end = min(start + resolved_chunk, rows)
        block = source[start:end].float().reshape(end - start, padded // 16, 16)
        abs_block = block.abs()
        base_scale = (abs_block.amax(dim=-1) / 6.0) * inv_global
        neg_bit = (block < 0).to(torch.uint8) << 3

        best_err: torch.Tensor | None = None
        best_scale: torch.Tensor | None = None
        best_mag: torch.Tensor | None = None
        for mult in _NVFP4_SCALE_MULTIPLIERS:
            cand_scale = (base_scale * mult).clamp(max=448.0).to(torch.float8_e4m3fn)
            effective = cand_scale.float() / inv_global
            safe_eff = torch.where(effective > 0, effective, torch.ones_like(effective)).unsqueeze(-1)
            mag_codes = torch.bucketize(abs_block / safe_eff, bounds, out_int32=True)
            err = (levels[mag_codes] * effective.unsqueeze(-1) - abs_block).pow(2).sum(dim=-1)
            mag_u8 = mag_codes.to(torch.uint8)
            if best_err is None:
                best_err = err
                best_scale = cand_scale
                best_mag = mag_u8
            else:
                better = err < best_err
                best_err = torch.where(better, err, best_err)
                best_scale = torch.where(better, cand_scale, best_scale)
                best_mag = torch.where(better.unsqueeze(-1), mag_u8, best_mag)

        assert best_scale is not None and best_mag is not None
        codes = (best_mag | neg_bit).reshape(end - start, padded)
        values[start:end] = codes[:, 0::2] | (codes[:, 1::2] << 4)
        scales[start:end] = best_scale

    swizzled_scales = swizzle_block_scale(scales, allocate=_alloc_persistent)
    del scales
    gain = _alloc_persistent((1,), dtype=torch.float32, device=device)
    gain.copy_((1.0 / inv_global).reshape(1).to(torch.float32))

    packed = pack_weight(
        values,
        swizzled_scales,
        recipe="nvfp4",
        global_scale=gain,
        global_scale_kind="multiplier",
        allocate=_alloc_persistent,
    )
    if columns != padded:
        packed = replace(packed, in_features=columns)

    p_vals, p_scales, p_gain, _ = weight_parts(packed)
    flat_scales = scale_storage(p_scales, rows, padded, 16)
    for tensor in (p_vals, p_scales, flat_scales, p_gain):
        _record_tensor(tensor, core_storage=core_storage)
    return packed


class NVFP4WorkspacePool:
    """Shared reusable CUDA scratch buffer for sequential `b12x` NVFP4 GEMMs.

    All `NVFP4Linear` layers in a single-stream captured CUDA graph execute
    sequentially and share one scratch allocation sized to the maximum
    `scratch_nbytes` requested by any prepared plan during pre-capture warmup.
    """

    def __init__(
        self,
        device: torch.device | str,
        *,
        initial_bytes: int = 16 << 20,
        core_storage: Any = None,
    ) -> None:
        self.device = torch.device(device)
        self.core_storage = core_storage
        self._nbytes = max(256, int(initial_bytes))
        self._buffer = torch.empty((self._nbytes,), dtype=torch.uint8, device=self.device)
        _record_tensor(self._buffer, core_storage=core_storage)

    @property
    def buffer(self) -> torch.Tensor:
        return self._buffer

    @property
    def nbytes(self) -> int:
        return self._nbytes

    def reserve(self, required_bytes: int) -> torch.Tensor:
        """Ensure the shared workspace holds at least `required_bytes` bytes."""
        needed = max(256, int(required_bytes))
        if needed <= self._nbytes:
            return self._buffer
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                f"NVFP4 workspace ({self._nbytes} B) too small for {needed} B during CUDA graph capture; "
                "warm up all NVFP4 projections before capture or increase initial_bytes"
            )
        self._nbytes = needed
        self._buffer = torch.empty((self._nbytes,), dtype=torch.uint8, device=self.device)
        _record_tensor(self._buffer, core_storage=self.core_storage)
        return self._buffer

    def numeric_tensors(self) -> tuple[torch.Tensor, ...]:
        return (self._buffer,)


@weight_container(("nvfp4_weight", "bias"))
class NVFP4Linear(nn.Module):
    """Drop-in CUDA-graph-safe linear layer backed by `b12x.gemm.blockscaled` NVFP4 W4A16.

    Stores packed `NVFP4LinearWeight` operands (`uint8` E2M1 nibbles, swizzled
    `float8_e4m3fn` per-16 scales, and `float32` global multiplier) plus optional
    BF16 bias. Execution plans are cached per flattened token count (`M`) during
    eager warmup before CUDA-graph capture so captured forwards allocate no plan
    metadata or dynamic workspaces.
    """

    def __init__(
        self,
        weight: Any,
        bias: torch.Tensor | None = None,
        *,
        workspace_pool: NVFP4WorkspacePool,
        core_storage: Any = None,
        allow_bf16_atomic_reduction: bool = True,
    ) -> None:
        super().__init__()
        self.nvfp4_weight = weight
        self.in_features = int(weight.in_features)
        self.padded_in_features = int(weight.padded_in_features)
        self.out_features = int(weight.out_features)
        self.workspace_pool = workspace_pool
        self.core_storage = core_storage
        self.allow_bf16_atomic_reduction = bool(allow_bf16_atomic_reduction)
        self._plans: dict[int, tuple[Any, int]] = {}
        if bias is not None:
            bias_bf16 = bias.detach().to(dtype=torch.bfloat16).contiguous()
            if core_storage is not None and workspace_pool.device.type == "cuda":
                bias_dst = persistent_empty(bias_bf16.shape, torch.bfloat16, workspace_pool.device)
                bias_dst.copy_(bias_bf16)
            else:
                bias_dst = bias_bf16.to(device=workspace_pool.device)
            self.bias: nn.Parameter | None = nn.Parameter(bias_dst, requires_grad=False)
        else:
            self.register_parameter("bias", None)

    @property
    def weight(self) -> None:
        """Expose `weight = None` for upstream modules checking `isinstance(layer.weight, Tensor)`."""
        return None

    @classmethod
    def from_bf16_tensor(
        cls,
        weight: torch.Tensor,
        bias: torch.Tensor | None = None,
        *,
        workspace_pool: NVFP4WorkspacePool,
        core_storage: Any = None,
        chunk_rows: int | None = None,
    ) -> NVFP4Linear:
        """Quantize a CPU or CUDA BF16 weight matrix straight into packed NVFP4 storage."""
        weight_cuda = weight.detach().to(device=workspace_pool.device, dtype=torch.bfloat16).contiguous()
        packed = quantize_bf16_linear_as_nvfp4(
            weight_cuda,
            chunk_rows=chunk_rows,
            core_storage=core_storage,
        )
        del weight_cuda
        return cls(packed, bias=bias, workspace_pool=workspace_pool, core_storage=core_storage)

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        *,
        workspace_pool: NVFP4WorkspacePool,
        core_storage: Any = None,
        chunk_rows: int | None = None,
    ) -> NVFP4Linear:
        """Convert an existing `nn.Linear` module to `NVFP4Linear`."""
        return cls.from_bf16_tensor(
            linear.weight,
            bias=linear.bias,
            workspace_pool=workspace_pool,
            core_storage=core_storage,
            chunk_rows=chunk_rows,
        )

    def numeric_tensors(self) -> tuple[torch.Tensor, ...]:
        """Return packed FP4 values, swizzled scale storage, and workspace tensors for numeric tagging."""
        from b12x.gemm.blockscaled import scale_storage, weight_parts

        values, scales, gain, _ = weight_parts(self.nvfp4_weight)
        flat_scales = scale_storage(scales, self.out_features, self.padded_in_features, 16)
        act_scale = getattr(self.nvfp4_weight, "activation_global_scale", None)
        tensors = [
            t
            for t in (values, scales, flat_scales, gain, act_scale)
            if isinstance(t, torch.Tensor)
        ]
        tensors.append(self.workspace_pool.buffer)
        return tuple(tensors)

    def _plan_for_rows(self, rows: int, source_2d: torch.Tensor, out_2d: torch.Tensor) -> tuple[Any, int]:
        cached = self._plans.get(rows)
        if cached is not None:
            return cached
        from b12x.gemm import blockscaled

        act_mode = "auto" if getattr(self.nvfp4_weight, "activation_global_scale", None) is not None else "a16"
        query = blockscaled.query_from_call(
            source_2d,
            self.nvfp4_weight,
            out=out_2d,
            activation_mode=act_mode,
            allow_bf16_atomic_reduction=self.allow_bf16_atomic_reduction,
            workspace=None,
        )
        query = replace(query, workspace_form="provided", workspace_nbytes=None)
        plan = blockscaled.plan(query)
        scratch_nbytes = int(plan.memory_requirements().scratch_nbytes)
        self.workspace_pool.reserve(scratch_nbytes)
        self._plans[rows] = (plan, scratch_nbytes)
        return plan, scratch_nbytes

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        from b12x.gemm import blockscaled

        if x.shape[-1] != self.in_features:
            raise ValueError(f"NVFP4Linear expected trailing width {self.in_features}, got {tuple(x.shape)}")
        orig_dtype = x.dtype
        leading_shape = x.shape[:-1]
        rows = x.numel() // self.in_features
        x_2d = x.reshape(rows, self.in_features)
        if x_2d.dtype != torch.bfloat16:
            x_2d = x_2d.to(torch.bfloat16)
        x_2d = x_2d.contiguous()

        out_2d = torch.empty((rows, self.out_features), dtype=torch.bfloat16, device=x_2d.device)
        plan, scratch_nbytes = self._plan_for_rows(rows, x_2d, out_2d)
        ws = self.workspace_pool.buffer[: max(256, scratch_nbytes)]
        blockscaled.mm(x_2d, self.nvfp4_weight, out=out_2d, plan=plan, workspace=ws)
        if self.bias is not None:
            out_2d = out_2d + self.bias
        out = out_2d.reshape(*leading_shape, self.out_features)
        return out if orig_dtype == torch.bfloat16 else out.to(orig_dtype)


def quantize_module_linears_to_nvfp4(
    module: nn.Module,
    *,
    workspace_pool: NVFP4WorkspacePool,
    predicate: Callable[[str, nn.Linear], bool] | None = None,
    core_storage: Any = None,
    chunk_rows: int | None = None,
) -> int:
    """Replace matching `nn.Linear` submodules of `module` with `NVFP4Linear` in place.

    Returns the number of quantized linear layers. By default replaces every
    `nn.Linear` whose input width is divisible by 16 and output row count is
    divisible by 8.
    """
    replacements: list[tuple[nn.Module, str, str, nn.Linear]] = []
    for full_name, child in module.named_modules():
        if not isinstance(child, nn.Linear):
            continue
        if child.in_features % 16 != 0 or child.out_features % 8 != 0:
            continue
        if predicate is not None and not predicate(full_name, child):
            continue
        parent_name, _, attr = full_name.rpartition(".")
        parent = module.get_submodule(parent_name) if parent_name else module
        replacements.append((parent, attr, full_name, child))

    for parent, attr, _, linear in replacements:
        quantized = NVFP4Linear.from_linear(
            linear,
            workspace_pool=workspace_pool,
            core_storage=core_storage,
            chunk_rows=chunk_rows,
        )
        setattr(parent, attr, quantized)
    return len(replacements)
