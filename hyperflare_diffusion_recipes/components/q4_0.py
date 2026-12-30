# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM87 aligned Q4_0 and Q4_G128 linear, embedding, and workspace primitives.

Implements two CUDA-graph-safe 4-bit symmetric weight formats for NVIDIA SM87
(`ga10b`) serving:

- **Q4_0 (`hyperflare_q4_0_aligned_v1`)**: group-32 symmetric INT4
  (`val[j] = d * (u[j] - 8)` with FP16 block scales and 16-byte-aligned
  nibble words) matching `hyperflare_pq2_q8_cuda` bit-for-bit:
  - `qs`: contiguous `int32[nb32 * 4]` (low nibbles `0..15`, high nibbles
    `16..31`, bias `+8`).
  - `scales`: contiguous `float16[nb32]` (`d = amax / 7.0`).
  On CUDA, `Q4Linear` dispatches `quantize_q8_32_q4_bf16` + `q4_0_mmvq_bf16`
  for small rows (`1 <= M <= 16`) and fused W4A16 (`q4_0_gemm_bf16` /
  `q4_0_hmma_bf16`, with chunked `q4_0_dequant_bf16` + `torch.mm` fallback when
  only the legacy dequant kernel is present) for `M > 16`. `Q4Embedding`
  dispatches `q4_0_embedding_bf16`.
- **Q4_G128 (`hyperflare_q4_g128_v1`)**: group-128 symmetric INT4 with
  per-row INT8 activation quantization (`IMMA.16832` via
  `hyperflare_sm87_int8tc_cuda` on CUDA, and exact integer-dot CPU fallback):
  - `qs`: contiguous `uint8[N, K // 2]` with split-half 32-element nibble
    packing (`low = u[0..15]`, `high = u[16..31]`, `u = q + 8`).
  - `scales`: contiguous `float16[N, K // 128]` with optional MSE clipping.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import lru_cache
import importlib
from typing import Any

from ignition.preparation.persistent import persistent_empty
from ignition.preparation.rebuild_manifest import weight_container
from ignition.preparation.tensor_metadata import record_numeric_tensor
import torch
import torch.nn as nn
import torch.nn.functional as F

Q4_0_GROUP_SIZE = 32
Q4_0_WORDS_PER_GROUP = 4  # 4 x int32 = 16 bytes of packed 4-bit nibbles.
Q4_0_BYTES_PER_GROUP = 18  # 16 B nibbles + 2 B float16 scale = 0.5625 B/weight.
Q4_0_FORMAT_VERSION = "hyperflare_q4_0_aligned_v1"
Q4_G128_GROUP_SIZE = 128
Q4_G128_FORMAT_VERSION = "hyperflare_q4_g128_v1"
DEFAULT_Q4_GEMM_BACKEND = "auto"
Q4_GEMM_BACKEND_CHOICES: tuple[str, ...] = ("auto", "w4a16", "dequant")

# Shared BF16 dequantization scratch capacity: 16M BF16 elements (32 MiB),
# allocated only when the legacy `dequant` fallback path is active.
DEFAULT_Q4_WORKSPACE_ELEMS = 16 * 1024 * 1024


def validate_q4_gemm_backend(backend: str) -> str:
    """Validate an internal Q4_0 M>16 GEMM backend selector."""
    if backend not in Q4_GEMM_BACKEND_CHOICES:
        raise ValueError(
            f"unsupported Q4_0 gemm_backend {backend!r}; expected one of {Q4_GEMM_BACKEND_CHOICES}"
        )
    return backend


def resolve_q4_gemm_backend(backend: str, *, ext: Any | None = None) -> str:
    """Resolve `auto` to fused W4A16 when available, else the legacy `dequant` fallback."""
    validate_q4_gemm_backend(backend)
    if backend != "auto":
        return backend
    if ext is None or hasattr(ext, "q4_0_gemm_bf16") or hasattr(ext, "q4_0_hmma_bf16"):
        return "w4a16"
    return "dequant"


def q4_linear_needs_workspace(gemm_backend: str = DEFAULT_Q4_GEMM_BACKEND, *, device: torch.device | str | None = None) -> bool:
    """Return True only when the 32 MiB BF16 weight dequantization workspace is required."""
    validate_q4_gemm_backend(gemm_backend)
    if gemm_backend == "dequant":
        return True
    if gemm_backend == "w4a16":
        return False
    torch_dev = torch.device(device) if device is not None else None
    if torch_dev is not None and torch_dev.type == "cuda":
        try:
            ext = _load_q4_cuda_ext()
        except RuntimeError:
            return True
        return resolve_q4_gemm_backend("auto", ext=ext) == "dequant"
    return False


def q4_0_tensor_bytes(out_features: int, in_features: int) -> int:
    """Return exact aligned Q4_0 storage bytes (`qs` + `scales`) for a 2-D matrix."""
    if out_features <= 0 or in_features <= 0 or in_features % Q4_0_GROUP_SIZE != 0:
        raise ValueError(
            f"Q4_0 requires positive out_features and {Q4_0_GROUP_SIZE}-aligned in_features, "
            f"got ({out_features}, {in_features})"
        )
    return out_features * (in_features // Q4_0_GROUP_SIZE) * Q4_0_BYTES_PER_GROUP


def q4_g128_tensor_bytes(out_features: int, in_features: int) -> int:
    """Return exact SM87 group-128 Q4 storage bytes (`uint8[N, K//2]` + `float16[N, K//128]`)."""
    if out_features <= 0 or in_features <= 0 or in_features % Q4_G128_GROUP_SIZE != 0:
        raise ValueError(
            f"Q4_G128 requires positive out_features and {Q4_G128_GROUP_SIZE}-aligned in_features, "
            f"got ({out_features}, {in_features})"
        )
    return out_features * (in_features // 2) + out_features * (in_features // Q4_G128_GROUP_SIZE) * 2


def q8_32_activation_bytes(rows: int, in_features: int) -> int:
    """Return byte size of the unified Q8_32 activation buffer for `1 <= rows <= 16`."""
    if rows <= 0 or in_features <= 0 or in_features % Q4_0_GROUP_SIZE != 0:
        raise ValueError(
            f"Q8_32 activation buffer requires positive rows and {Q4_0_GROUP_SIZE}-aligned K, "
            f"got rows={rows}, K={in_features}"
        )
    cpad = rows if (rows & 1) else (rows + 1)
    return (in_features // Q4_0_GROUP_SIZE) * cpad * 40


def _record_numeric(tensor: torch.Tensor | None, *, core_storage: Any = None) -> None:
    if tensor is None or not isinstance(tensor, torch.Tensor) or tensor.is_meta or tensor.numel() == 0:
        return
    record_numeric_tensor(tensor)
    if core_storage is not None:
        numeric_storage = getattr(core_storage, "numeric_storage", None)
        if numeric_storage is not None:
            numeric_storage.record(tensor)


def _materialize_buffer(
    src: torch.Tensor,
    *,
    device: torch.device,
    dtype: torch.dtype,
    core_storage: Any = None,
) -> torch.Tensor:
    contig = src.detach().to(dtype=dtype).contiguous()
    if core_storage is not None and device.type == "cuda":
        dst = persistent_empty(contig.shape, dtype, device)
        dst.copy_(contig)
    else:
        dst = contig.to(device=device)
    _record_numeric(dst, core_storage=core_storage)
    return dst


@lru_cache(maxsize=1)
def _load_q4_cuda_ext() -> Any:
    """Import the prebuilt SM87 `hyperflare_pq2_q8_cuda` CUDA extension without JIT compilation."""
    try:
        return importlib.import_module("hyperflare_pq2_q8_cuda")
    except ImportError:
        pass
    try:
        from hyperflare_jetson_recipes.components.pq2_q8_linear import _pq2_q8_ext

        return _pq2_q8_ext()
    except ImportError as exc:
        raise RuntimeError(
            "CUDA Q4_0 execution requires the compiled SM87 `hyperflare_pq2_q8_cuda` extension "
            "to be importable on sys.path (for example in site-packages)."
        ) from exc


@lru_cache(maxsize=1)
def _load_int8tc_cuda_ext() -> Any:
    """Import the prebuilt SM87 `hyperflare_sm87_int8tc_cuda` CUDA extension without JIT compilation."""
    try:
        return importlib.import_module("hyperflare_sm87_int8tc_cuda")
    except ImportError:
        pass
    try:
        from hyperflare_jetson_recipes.components.sm87_int8tc import _sm87_int8tc_ext

        return _sm87_int8tc_ext()
    except ImportError as exc:
        raise RuntimeError(
            "CUDA Q4_G128 execution requires the compiled SM87 `hyperflare_sm87_int8tc_cuda` "
            "extension on sys.path; install it or fall back to `--weight-quant q4_0`."
        ) from exc


def _search_mse_scale_g128(
    blocks: torch.Tensor,
    amax: torch.Tensor,
    *,
    grid_steps: int = 16,
    min_alpha: float = 0.55,
) -> torch.Tensor:
    """Grid-search per-group symmetric Q4 clipping factor minimizing L2 error in FP16 scales."""
    best_err = torch.full_like(amax, float("inf"))
    best_scale = amax * (1.0 / 7.0)
    steps = max(2, int(grid_steps))
    for idx in range(steps):
        alpha = min_alpha + (1.0 - min_alpha) * (idx / (steps - 1))
        cand = amax * (alpha / 7.0)
        cand_eval = cand.to(torch.float16).float()
        inv = torch.where(cand_eval > 0.0, 1.0 / cand_eval, torch.zeros_like(cand_eval))
        q = torch.round(blocks * inv.unsqueeze(-1)).clamp_(-8.0, 7.0)
        err = ((q * cand_eval.unsqueeze(-1) - blocks) ** 2).mean(dim=-1)
        better = err < best_err
        best_err = torch.where(better, err, best_err)
        best_scale = torch.where(better, cand, best_scale)
    return best_scale


def quantize_tensor_to_q4_g128(
    weight: torch.Tensor,
    *,
    mse_clip: bool = True,
    mse_grid_steps: int = 16,
    row_chunk: int = 4096,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a finite 2-D float matrix `(N, K)` into SM87 group-128 Q4 `(qs, scales)`."""
    if weight.ndim != 2 or min(weight.shape) <= 0 or weight.shape[1] % Q4_G128_GROUP_SIZE != 0:
        raise ValueError(
            f"Q4_G128 quantization requires a 2-D matrix with {Q4_G128_GROUP_SIZE}-aligned columns, "
            f"got shape={tuple(weight.shape)}"
        )
    if not weight.is_floating_point():
        raise ValueError(f"Q4_G128 quantization requires a floating-point weight, got {weight.dtype}")
    if row_chunk <= 0:
        raise ValueError(f"row_chunk must be positive, got {row_chunk}")

    out_features, in_features = int(weight.shape[0]), int(weight.shape[1])
    num_groups = in_features // Q4_G128_GROUP_SIZE
    nb32_per_row = in_features // Q4_0_GROUP_SIZE
    qs_out = torch.empty((out_features, in_features // 2), dtype=torch.uint8, device=weight.device)
    scales_out = torch.empty((out_features, num_groups), dtype=torch.float16, device=weight.device)

    for start in range(0, out_features, row_chunk):
        end = min(start + row_chunk, out_features)
        chunk = weight[start:end].detach().to(torch.float32)
        if not bool(torch.isfinite(chunk).all()):
            raise ValueError("Q4_G128 quantization requires finite weight values")
        blocks = chunk.reshape(end - start, num_groups, Q4_G128_GROUP_SIZE)
        amax = blocks.abs().amax(dim=-1)
        raw_scales = _search_mse_scale_g128(blocks, amax, grid_steps=mse_grid_steps) if mse_clip else (amax * (1.0 / 7.0))
        d_fp16 = raw_scales.to(torch.float16)
        d_f32 = d_fp16.to(torch.float32)
        inv_d = torch.where(d_f32 > 0.0, 1.0 / d_f32, torch.zeros_like(d_f32))
        q = torch.round(blocks * inv_d.unsqueeze(-1)).clamp_(-8.0, 7.0).to(torch.int16)
        u = (q + 8).to(torch.uint8).reshape(end - start, nb32_per_row, Q4_0_GROUP_SIZE)
        packed = (u[..., :16] | (u[..., 16:] << 4)).reshape(end - start, in_features // 2).contiguous()
        qs_out[start:end].copy_(packed)
        scales_out[start:end].copy_(d_fp16)

    return qs_out, scales_out


def quantize_per_row_s8_for_q4_g128(x_2d: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a 2-D activation matrix `[M, K]` into per-row INT8 `(int8[M, K], float32[M])`."""
    x_bf16 = x_2d if x_2d.dtype == torch.bfloat16 else x_2d.to(torch.bfloat16)
    x_bf16 = x_bf16.contiguous()
    if x_bf16.is_cuda:
        ext = _load_int8tc_cuda_ext()
        return ext.quantize_per_row_s8_bf16(x_bf16, None)
    x_f32 = x_bf16.to(torch.float32)
    x_amax = x_f32.abs().amax(dim=-1)
    x_scale = (x_amax * (1.0 / 127.0)).to(torch.float32)
    x_inv = torch.where(x_amax > 0.0, 127.0 / x_amax, torch.zeros_like(x_amax))
    x_q8 = torch.round(x_f32 * x_inv.unsqueeze(-1)).clamp_(-127.0, 127.0).to(torch.int8)
    return x_q8.contiguous(), x_scale.contiguous()


def _cpu_q4_g128_w4a8_linear(
    x_2d: torch.Tensor,
    qs: torch.Tensor,
    scales: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    pre_q8: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
    """Exact CPU reference matching `quantize_per_row_s8_bf16` + `q4_g128_w4a8_gemm_bf16`."""
    m, k = int(x_2d.shape[0]), int(x_2d.shape[1])
    n = int(qs.shape[0])
    num_groups = k // Q4_G128_GROUP_SIZE
    if pre_q8 is not None:
        x_q8_raw, x_scale = pre_q8
        x_q8 = x_q8_raw.to(torch.int64)
        x_scale = x_scale.to(torch.float32)
    else:
        x_q8_raw, x_scale = quantize_per_row_s8_for_q4_g128(x_2d)
        x_q8 = x_q8_raw.to(torch.int64)

    blocks = qs.reshape(n, k // Q4_0_GROUP_SIZE, 16)
    lo = (blocks & 0x0F).to(torch.int64) - 8
    hi = ((blocks >> 4) & 0x0F).to(torch.int64) - 8
    w_s8 = torch.cat((lo, hi), dim=-1).reshape(n, num_groups, Q4_G128_GROUP_SIZE)
    xq_g = x_q8.reshape(m, num_groups, Q4_G128_GROUP_SIZE)
    w_sc = scales.to(torch.float32)

    acc = torch.zeros((m, n), dtype=torch.float32, device=x_2d.device)
    for g in range(num_groups):
        dots = torch.matmul(xq_g[:, g, :], w_s8[:, g, :].t()).to(torch.float32)
        acc = acc + dots * w_sc[:, g].unsqueeze(0)
    y = acc * x_scale.unsqueeze(-1)
    if bias is not None:
        y = y + bias.to(torch.float32).unsqueeze(0)
    return y.to(torch.bfloat16)


def quantize_tensor_to_q4_0(
    weight: torch.Tensor,
    *,
    row_chunk: int = 4096,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a finite 2-D float matrix `(N, K)` into aligned Q4_0 `(qs, scales)`."""
    if weight.ndim != 2 or min(weight.shape) <= 0 or weight.shape[1] % Q4_0_GROUP_SIZE != 0:
        raise ValueError(
            f"Q4_0 quantization requires a 2-D matrix with {Q4_0_GROUP_SIZE}-aligned columns, "
            f"got shape={tuple(weight.shape)}"
        )
    if not weight.is_floating_point():
        raise ValueError(f"Q4_0 quantization requires a floating-point weight, got {weight.dtype}")
    if row_chunk <= 0:
        raise ValueError(f"row_chunk must be positive, got {row_chunk}")

    out_features, in_features = int(weight.shape[0]), int(weight.shape[1])
    nb32_per_row = in_features // Q4_0_GROUP_SIZE
    qs_out = torch.empty(
        (out_features, nb32_per_row * Q4_0_WORDS_PER_GROUP),
        dtype=torch.int32,
        device=weight.device,
    )
    scales_out = torch.empty((out_features, nb32_per_row), dtype=torch.float16, device=weight.device)

    for start in range(0, out_features, row_chunk):
        end = min(start + row_chunk, out_features)
        chunk = weight[start:end].detach().to(torch.float32)
        if not bool(torch.isfinite(chunk).all()):
            raise ValueError("Q4_0 quantization requires finite weight values")
        blocks = chunk.reshape(end - start, nb32_per_row, Q4_0_GROUP_SIZE)
        amax = blocks.abs().amax(dim=-1)
        d_fp16 = (amax * (1.0 / 7.0)).to(torch.float16)
        d_f32 = d_fp16.to(torch.float32)
        inv_d = torch.where(d_f32 > 0.0, 1.0 / d_f32, torch.zeros_like(d_f32))
        q = torch.round(blocks * inv_d.unsqueeze(-1)).clamp_(-8.0, 7.0).to(torch.int32)
        u = (q + 8).to(torch.uint8)
        packed_u8 = (u[..., :16] | (u[..., 16:] << 4)).contiguous()
        qs_out[start:end].copy_(packed_u8.view(torch.int32).reshape(end - start, nb32_per_row * Q4_0_WORDS_PER_GROUP))
        scales_out[start:end].copy_(d_fp16)

    return qs_out, scales_out


def dequantize_q4_0_tensor(
    qs: torch.Tensor,
    scales: torch.Tensor,
    out_features: int,
    in_features: int,
    *,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Dequantize aligned Q4_0 `(qs, scales)` back to `(out_features, in_features)`."""
    if out_features <= 0 or in_features <= 0 or in_features % Q4_0_GROUP_SIZE != 0:
        raise ValueError(
            f"Q4_0 dequantization requires positive out_features and {Q4_0_GROUP_SIZE}-aligned in_features, "
            f"got ({out_features}, {in_features})"
        )
    nb32 = out_features * (in_features // Q4_0_GROUP_SIZE)
    if qs.dtype != torch.int32 or qs.numel() != nb32 * Q4_0_WORDS_PER_GROUP:
        raise ValueError(
            f"expected int32 qs with {nb32 * Q4_0_WORDS_PER_GROUP} elements, "
            f"got dtype={qs.dtype} numel={qs.numel()}"
        )
    if scales.dtype != torch.float16 or scales.numel() != nb32:
        raise ValueError(
            f"expected float16 scales with {nb32} elements, got dtype={scales.dtype} numel={scales.numel()}"
        )

    packed_u8 = qs.contiguous().view(torch.uint8).reshape(nb32, 16)
    u_lo = (packed_u8 & 0x0F).to(torch.float32) - 8.0
    u_hi = ((packed_u8 >> 4) & 0x0F).to(torch.float32) - 8.0
    d = scales.contiguous().reshape(nb32, 1).to(torch.float32)
    deq = torch.cat((u_lo * d, u_hi * d), dim=-1).reshape(out_features, in_features)
    return deq.to(dtype=dtype)


class Q4WorkspacePool:
    """Shared reusable BF16 scratch buffer for legacy Q4_0 dequant + cuBLAS fallback."""

    def __init__(
        self,
        device: torch.device | str,
        *,
        max_dequant_elems: int = DEFAULT_Q4_WORKSPACE_ELEMS,
        core_storage: Any = None,
    ) -> None:
        if type(max_dequant_elems) is not int or max_dequant_elems < 64 * Q4_0_GROUP_SIZE:
            raise ValueError(f"max_dequant_elems must be at least {64 * Q4_0_GROUP_SIZE}, got {max_dequant_elems}")
        self.device = torch.device(device)
        self.max_dequant_elems = max_dequant_elems
        self.core_storage = core_storage
        self._buffer = torch.empty((max_dequant_elems,), dtype=torch.bfloat16, device=self.device)
        _record_numeric(self._buffer, core_storage=core_storage)

    @property
    def buffer(self) -> torch.Tensor:
        return self._buffer

    @property
    def nbytes(self) -> int:
        return int(self._buffer.nbytes)

    def ensure_device(self, device: torch.device) -> torch.Tensor:
        """Ensure the shared scratch buffer resides on `device` (outside graph capture)."""
        if self._buffer.device != device:
            if device.type == "cuda" and torch.cuda.is_current_stream_capturing():
                raise RuntimeError("Q4WorkspacePool cannot migrate devices during CUDA graph capture")
            self.device = device
            self._buffer = torch.empty((self.max_dequant_elems,), dtype=torch.bfloat16, device=device)
            _record_numeric(self._buffer, core_storage=self.core_storage)
        return self._buffer

    def view(self, rows: int, cols: int, *, device: torch.device | None = None) -> torch.Tensor:
        """Return a contiguous `(rows, cols)` BF16 view backed by the shared workspace."""
        needed = rows * cols
        if needed > self.max_dequant_elems:
            raise ValueError(
                f"requested Q4 workspace slice ({rows}, {cols}) = {needed} elems exceeds "
                f"pool capacity {self.max_dequant_elems}"
            )
        buf = self._buffer if device is None else self.ensure_device(device)
        return buf[:needed].view(rows, cols)

    def numeric_tensors(self) -> tuple[torch.Tensor, ...]:
        return (self._buffer,)


@weight_container(("qs", "scales", "bias"))
class Q4Linear(nn.Module):
    """Drop-in CUDA-graph-safe linear layer backed by SM87 aligned Q4_0 weights."""

    def __init__(
        self,
        qs: torch.Tensor,
        scales: torch.Tensor,
        out_features: int,
        in_features: int,
        *,
        bias: torch.Tensor | None = None,
        workspace_pool: Q4WorkspacePool | None = None,
        gemm_backend: str = DEFAULT_Q4_GEMM_BACKEND,
        core_storage: Any = None,
    ) -> None:
        super().__init__()
        validate_q4_gemm_backend(gemm_backend)
        if out_features <= 0 or in_features <= 0 or in_features % Q4_0_GROUP_SIZE != 0:
            raise ValueError(
                f"Q4Linear requires positive out_features and {Q4_0_GROUP_SIZE}-aligned in_features, "
                f"got ({out_features}, {in_features})"
            )
        nb32 = out_features * (in_features // Q4_0_GROUP_SIZE)
        if qs.dtype != torch.int32 or qs.numel() != nb32 * Q4_0_WORDS_PER_GROUP:
            raise ValueError(
                f"Q4Linear qs expected int32[{nb32 * Q4_0_WORDS_PER_GROUP}], "
                f"got dtype={qs.dtype} shape={tuple(qs.shape)}"
            )
        if scales.dtype != torch.float16 or scales.numel() != nb32:
            raise ValueError(
                f"Q4Linear scales expected float16[{nb32}], "
                f"got dtype={scales.dtype} shape={tuple(scales.shape)}"
            )

        self.out_features = int(out_features)
        self.in_features = int(in_features)
        self.workspace_pool = workspace_pool
        self.gemm_backend = gemm_backend
        self.core_storage = core_storage

        qs_flat = qs.reshape(-1).contiguous()
        scales_flat = scales.reshape(-1).contiguous()
        self.register_buffer("qs", qs_flat)
        self.register_buffer("scales", scales_flat)
        _record_numeric(self.qs, core_storage=core_storage)
        _record_numeric(self.scales, core_storage=core_storage)

        if bias is not None:
            bias_t = _materialize_buffer(
                bias, device=qs_flat.device, dtype=torch.bfloat16, core_storage=core_storage
            )
            self.bias: nn.Parameter | None = nn.Parameter(bias_t, requires_grad=False)
        else:
            self.register_parameter("bias", None)

    @classmethod
    def from_prepacked(
        cls,
        qs: torch.Tensor,
        scales: torch.Tensor,
        out_features: int,
        in_features: int,
        *,
        bias: torch.Tensor | None = None,
        workspace_pool: Q4WorkspacePool | None = None,
        device: torch.device | str | None = None,
        gemm_backend: str = DEFAULT_Q4_GEMM_BACKEND,
        core_storage: Any = None,
    ) -> Q4Linear:
        """Materialize pre-packed Q4_0 `(qs, scales)` tensors onto target device."""
        if device is not None:
            target_device = torch.device(device)
        elif workspace_pool is not None:
            target_device = workspace_pool.device
        else:
            target_device = qs.device
        qs_dev = _materialize_buffer(qs.reshape(-1), device=target_device, dtype=torch.int32, core_storage=core_storage)
        scales_dev = _materialize_buffer(
            scales.reshape(-1), device=target_device, dtype=torch.float16, core_storage=core_storage
        )
        return cls(
            qs_dev,
            scales_dev,
            out_features,
            in_features,
            bias=bias,
            workspace_pool=workspace_pool,
            gemm_backend=gemm_backend,
            core_storage=core_storage,
        )

    @classmethod
    def from_float_tensor(
        cls,
        weight: torch.Tensor,
        *,
        bias: torch.Tensor | None = None,
        workspace_pool: Q4WorkspacePool | None = None,
        device: torch.device | str | None = None,
        gemm_backend: str = DEFAULT_Q4_GEMM_BACKEND,
        core_storage: Any = None,
    ) -> Q4Linear:
        """Quantize a floating-point 2-D weight matrix straight into Q4_0 storage."""
        out_features, in_features = int(weight.shape[0]), int(weight.shape[1])
        target_device = device if device is not None else (workspace_pool.device if workspace_pool is not None else weight.device)
        qs_cpu, scales_cpu = quantize_tensor_to_q4_0(weight.detach().to("cpu"))
        return cls.from_prepacked(
            qs_cpu,
            scales_cpu,
            out_features,
            in_features,
            bias=bias,
            workspace_pool=workspace_pool,
            device=target_device,
            gemm_backend=gemm_backend,
            core_storage=core_storage,
        )

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        *,
        workspace_pool: Q4WorkspacePool | None = None,
        device: torch.device | str | None = None,
        gemm_backend: str = DEFAULT_Q4_GEMM_BACKEND,
        core_storage: Any = None,
    ) -> Q4Linear:
        """Convert an existing `nn.Linear` module to `Q4Linear`."""
        return cls.from_float_tensor(
            linear.weight,
            bias=linear.bias,
            workspace_pool=workspace_pool,
            device=device,
            gemm_backend=gemm_backend,
            core_storage=core_storage,
        )

    def numeric_tensors(self) -> tuple[torch.Tensor, ...]:
        """Return quantized buffers (and workspace scratch when active) that must be tagged numeric."""
        if self.workspace_pool is not None:
            return (self.qs, self.scales, self.workspace_pool.buffer)
        return (self.qs, self.scales)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-1] != self.in_features:
            raise ValueError(f"Q4Linear expected trailing width {self.in_features}, got {tuple(x.shape)}")
        orig_dtype = x.dtype
        leading_shape = x.shape[:-1]
        rows = x.numel() // self.in_features
        if rows == 0:
            return torch.empty((*leading_shape, self.out_features), dtype=orig_dtype, device=x.device)

        x_2d = x.reshape(rows, self.in_features)
        if not x_2d.is_cuda:
            weight_f32 = dequantize_q4_0_tensor(
                self.qs, self.scales, self.out_features, self.in_features, dtype=torch.float32
            )
            bias_f32 = None if self.bias is None else self.bias.to(torch.float32)
            out_2d = F.linear(x_2d.to(torch.float32), weight_f32, bias_f32).to(torch.bfloat16)
            out = out_2d.reshape(*leading_shape, self.out_features)
            return out if orig_dtype == torch.bfloat16 else out.to(orig_dtype)

        ext = _load_q4_cuda_ext()
        x_bf16 = x_2d if x_2d.dtype == torch.bfloat16 else x_2d.to(torch.bfloat16)
        x_bf16 = x_bf16.contiguous()
        in_features = self.in_features
        out_features = self.out_features

        if rows <= 16:
            q8 = torch.empty((q8_32_activation_bytes(rows, in_features),), dtype=torch.uint8, device=x_bf16.device)
            ext.quantize_q8_32_q4_bf16(x_bf16, q8)
            out_2d = torch.empty((rows, out_features), dtype=torch.bfloat16, device=x_bf16.device)
            ext.q4_0_mmvq_bf16(self.qs, self.scales, q8, out_2d, in_features)
            if self.bias is not None:
                out_2d.add_(self.bias)
            out = out_2d.reshape(*leading_shape, out_features)
            return out if orig_dtype == torch.bfloat16 else out.to(orig_dtype)

        backend = resolve_q4_gemm_backend(self.gemm_backend, ext=ext)
        if backend == "w4a16":
            if hasattr(ext, "q4_0_gemm_bf16"):
                out_2d = ext.q4_0_gemm_bf16(x_bf16, self.qs, self.scales, self.bias)
            elif hasattr(ext, "q4_0_hmma_bf16"):
                out_2d = torch.empty((rows, out_features), dtype=torch.bfloat16, device=x_bf16.device)
                ext.q4_0_hmma_bf16(self.qs, self.scales, x_bf16, out_2d, self.bias, in_features)
            else:
                raise RuntimeError(
                    "Q4Linear gemm_backend='w4a16' requires `q4_0_gemm_bf16` or `q4_0_hmma_bf16` "
                    "in `hyperflare_pq2_q8_cuda`"
                )
            out = out_2d.reshape(*leading_shape, out_features)
            return out if orig_dtype == torch.bfloat16 else out.to(orig_dtype)

        if self.workspace_pool is None:
            raise RuntimeError("Q4Linear gemm_backend='dequant' requires a Q4WorkspacePool")

        max_elems = self.workspace_pool.max_dequant_elems
        chunk_rows = max(64, (max_elems // in_features) & ~63)
        if chunk_rows >= out_features:
            w_bf16 = self.workspace_pool.view(out_features, in_features, device=x_bf16.device)
            ext.q4_0_dequant_bf16(self.qs, self.scales, w_bf16)
            out_2d = torch.mm(x_bf16, w_bf16.t())
        else:
            nb32_per_row = in_features // Q4_0_GROUP_SIZE
            out_2d = torch.empty((rows, out_features), dtype=torch.bfloat16, device=x_bf16.device)
            for start in range(0, out_features, chunk_rows):
                end = min(start + chunk_rows, out_features)
                w_view = self.workspace_pool.view(end - start, in_features, device=x_bf16.device)
                ext.q4_0_dequant_bf16(
                    self.qs[start * nb32_per_row * Q4_0_WORDS_PER_GROUP : end * nb32_per_row * Q4_0_WORDS_PER_GROUP],
                    self.scales[start * nb32_per_row : end * nb32_per_row],
                    w_view,
                )
                torch.mm(x_bf16, w_view.t(), out=out_2d[:, start:end])

        if self.bias is not None:
            out_2d.add_(self.bias)
        out = out_2d.reshape(*leading_shape, out_features)
        return out if orig_dtype == torch.bfloat16 else out.to(orig_dtype)


@weight_container(("qs", "scales", "bias"))
class Q4G128Linear(nn.Module):
    """Drop-in CUDA-graph-safe linear layer backed by SM87 group-128 W4A8 INT8 TC GEMM (`IMMA.16832`)."""

    def __init__(
        self,
        qs: torch.Tensor,
        scales: torch.Tensor,
        out_features: int,
        in_features: int,
        *,
        bias: torch.Tensor | None = None,
        core_storage: Any = None,
    ) -> None:
        super().__init__()
        if out_features <= 0 or in_features <= 0 or in_features % Q4_G128_GROUP_SIZE != 0:
            raise ValueError(
                f"Q4G128Linear requires positive out_features and {Q4_G128_GROUP_SIZE}-aligned in_features, "
                f"got ({out_features}, {in_features})"
            )
        expected_qs_shape = (out_features, in_features // 2)
        expected_scales_shape = (out_features, in_features // Q4_G128_GROUP_SIZE)
        if qs.dtype != torch.uint8 or tuple(qs.shape) != expected_qs_shape:
            raise ValueError(
                f"Q4G128Linear qs expected uint8{expected_qs_shape}, got dtype={qs.dtype} shape={tuple(qs.shape)}"
            )
        if scales.dtype not in (torch.float16, torch.bfloat16) or tuple(scales.shape) != expected_scales_shape:
            raise ValueError(
                f"Q4G128Linear scales expected f16/bf16{expected_scales_shape}, "
                f"got dtype={scales.dtype} shape={tuple(scales.shape)}"
            )

        self.out_features = int(out_features)
        self.in_features = int(in_features)
        self.core_storage = core_storage
        qs_c = qs.contiguous()
        scales_c = scales.contiguous()
        self.register_buffer("qs", qs_c)
        self.register_buffer("scales", scales_c)
        _record_numeric(self.qs, core_storage=core_storage)
        _record_numeric(self.scales, core_storage=core_storage)

        if bias is not None:
            bias_t = _materialize_buffer(
                bias, device=qs_c.device, dtype=torch.bfloat16, core_storage=core_storage
            )
            self.bias: nn.Parameter | None = nn.Parameter(bias_t, requires_grad=False)
        else:
            self.register_parameter("bias", None)

    @classmethod
    def from_prepacked(
        cls,
        qs: torch.Tensor,
        scales: torch.Tensor,
        out_features: int,
        in_features: int,
        *,
        bias: torch.Tensor | None = None,
        device: torch.device | str | None = None,
        core_storage: Any = None,
    ) -> Q4G128Linear:
        target_device = torch.device(device) if device is not None else qs.device
        qs_dev = _materialize_buffer(
            qs.reshape(out_features, in_features // 2),
            device=target_device,
            dtype=torch.uint8,
            core_storage=core_storage,
        )
        scale_dtype = scales.dtype if scales.dtype in (torch.float16, torch.bfloat16) else torch.float16
        scales_dev = _materialize_buffer(
            scales.reshape(out_features, in_features // Q4_G128_GROUP_SIZE),
            device=target_device,
            dtype=scale_dtype,
            core_storage=core_storage,
        )
        return cls(
            qs_dev,
            scales_dev,
            out_features,
            in_features,
            bias=bias,
            core_storage=core_storage,
        )

    @classmethod
    def from_float_tensor(
        cls,
        weight: torch.Tensor,
        *,
        bias: torch.Tensor | None = None,
        device: torch.device | str | None = None,
        mse_clip: bool = True,
        core_storage: Any = None,
    ) -> Q4G128Linear:
        out_features, in_features = int(weight.shape[0]), int(weight.shape[1])
        target_device = device if device is not None else weight.device
        qs_cpu, scales_cpu = quantize_tensor_to_q4_g128(weight.detach().to("cpu"), mse_clip=mse_clip)
        return cls.from_prepacked(
            qs_cpu,
            scales_cpu,
            out_features,
            in_features,
            bias=bias,
            device=target_device,
            core_storage=core_storage,
        )

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        *,
        device: torch.device | str | None = None,
        mse_clip: bool = True,
        core_storage: Any = None,
    ) -> Q4G128Linear:
        return cls.from_float_tensor(
            linear.weight,
            bias=linear.bias,
            device=device,
            mse_clip=mse_clip,
            core_storage=core_storage,
        )

    def numeric_tensors(self) -> tuple[torch.Tensor, ...]:
        return (self.qs, self.scales)

    def forward(
        self,
        x: torch.Tensor,
        *,
        pre_q8: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        if x.shape[-1] != self.in_features:
            raise ValueError(f"Q4G128Linear expected trailing width {self.in_features}, got {tuple(x.shape)}")
        orig_dtype = x.dtype
        leading_shape = x.shape[:-1]
        rows = x.numel() // self.in_features
        if rows == 0:
            return torch.empty((*leading_shape, self.out_features), dtype=orig_dtype, device=x.device)

        x_2d = x.reshape(rows, self.in_features)
        if not x_2d.is_cuda:
            out_2d = _cpu_q4_g128_w4a8_linear(x_2d, self.qs, self.scales, self.bias, pre_q8=pre_q8)
            out = out_2d.reshape(*leading_shape, self.out_features)
            return out if orig_dtype == torch.bfloat16 else out.to(orig_dtype)

        ext = _load_int8tc_cuda_ext()
        if pre_q8 is not None:
            x_q8, x_scale = pre_q8
        else:
            x_bf16 = x_2d if x_2d.dtype == torch.bfloat16 else x_2d.to(torch.bfloat16)
            x_q8, x_scale = ext.quantize_per_row_s8_bf16(x_bf16.contiguous(), None)
        out_2d = ext.q4_g128_w4a8_gemm_bf16(x_q8, x_scale, self.qs, self.scales, self.bias)
        out = out_2d.reshape(*leading_shape, self.out_features)
        return out if orig_dtype == torch.bfloat16 else out.to(orig_dtype)


@weight_container(("qs", "scales"))
class Q4Embedding(nn.Module):
    """Drop-in CUDA-graph-safe embedding table backed by SM87 aligned Q4_0 rows."""

    def __init__(
        self,
        qs: torch.Tensor,
        scales: torch.Tensor,
        num_embeddings: int,
        embedding_dim: int,
        *,
        core_storage: Any = None,
    ) -> None:
        super().__init__()
        if num_embeddings <= 0 or embedding_dim <= 0 or embedding_dim % Q4_0_GROUP_SIZE != 0:
            raise ValueError(
                f"Q4Embedding requires positive num_embeddings and {Q4_0_GROUP_SIZE}-aligned embedding_dim, "
                f"got ({num_embeddings}, {embedding_dim})"
            )
        nb32 = num_embeddings * (embedding_dim // Q4_0_GROUP_SIZE)
        if qs.dtype != torch.int32 or qs.numel() != nb32 * Q4_0_WORDS_PER_GROUP:
            raise ValueError(
                f"Q4Embedding qs expected int32[{nb32 * Q4_0_WORDS_PER_GROUP}], "
                f"got dtype={qs.dtype} shape={tuple(qs.shape)}"
            )
        if scales.dtype != torch.float16 or scales.numel() != nb32:
            raise ValueError(
                f"Q4Embedding scales expected float16[{nb32}], "
                f"got dtype={scales.dtype} shape={tuple(scales.shape)}"
            )

        self.num_embeddings = int(num_embeddings)
        self.embedding_dim = int(embedding_dim)
        self.core_storage = core_storage
        self.register_buffer("qs", qs.reshape(-1).contiguous())
        self.register_buffer("scales", scales.reshape(-1).contiguous())
        _record_numeric(self.qs, core_storage=core_storage)
        _record_numeric(self.scales, core_storage=core_storage)

    @classmethod
    def from_prepacked(
        cls,
        qs: torch.Tensor,
        scales: torch.Tensor,
        num_embeddings: int,
        embedding_dim: int,
        *,
        device: torch.device | str,
        core_storage: Any = None,
    ) -> Q4Embedding:
        torch_device = torch.device(device)
        qs_dev = _materialize_buffer(qs.reshape(-1), device=torch_device, dtype=torch.int32, core_storage=core_storage)
        scales_dev = _materialize_buffer(
            scales.reshape(-1), device=torch_device, dtype=torch.float16, core_storage=core_storage
        )
        return cls(qs_dev, scales_dev, num_embeddings, embedding_dim, core_storage=core_storage)

    @classmethod
    def from_float_tensor(
        cls,
        weight: torch.Tensor,
        *,
        device: torch.device | str,
        core_storage: Any = None,
    ) -> Q4Embedding:
        num_embeddings, embedding_dim = int(weight.shape[0]), int(weight.shape[1])
        qs_cpu, scales_cpu = quantize_tensor_to_q4_0(weight.detach().to("cpu"))
        return cls.from_prepacked(
            qs_cpu,
            scales_cpu,
            num_embeddings,
            embedding_dim,
            device=device,
            core_storage=core_storage,
        )

    @classmethod
    def from_embedding(
        cls,
        embedding: nn.Embedding,
        *,
        device: torch.device | str,
        core_storage: Any = None,
    ) -> Q4Embedding:
        return cls.from_float_tensor(embedding.weight, device=device, core_storage=core_storage)

    def numeric_tensors(self) -> tuple[torch.Tensor, ...]:
        return (self.qs, self.scales)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        flat_ids = input_ids.reshape(-1).contiguous()
        if not self.qs.is_cuda:
            nb32_per_row = self.embedding_dim // Q4_0_GROUP_SIZE
            qs_rows = self.qs.view(self.num_embeddings, nb32_per_row * Q4_0_WORDS_PER_GROUP)
            sc_rows = self.scales.view(self.num_embeddings, nb32_per_row)
            valid = (flat_ids >= 0) & (flat_ids < self.num_embeddings)
            safe_ids = flat_ids.to(torch.long).clamp(0, self.num_embeddings - 1)
            gathered_qs = qs_rows.index_select(0, safe_ids).contiguous()
            gathered_sc = sc_rows.index_select(0, safe_ids).contiguous()
            out_2d = dequantize_q4_0_tensor(
                gathered_qs,
                gathered_sc,
                int(flat_ids.numel()),
                self.embedding_dim,
                dtype=torch.bfloat16,
            )
            out_2d = torch.where(valid.unsqueeze(-1), out_2d, torch.zeros_like(out_2d))
            return out_2d.view(*input_ids.shape, self.embedding_dim)

        ext = _load_q4_cuda_ext()
        out_2d = torch.empty((int(flat_ids.numel()), self.embedding_dim), dtype=torch.bfloat16, device=self.qs.device)
        ext.q4_0_embedding_bf16(self.qs, self.scales, flat_ids, out_2d, self.num_embeddings)
        return out_2d.view(*input_ids.shape, self.embedding_dim)


def quantize_module_linears_to_q4(
    module: nn.Module,
    *,
    weight_quant: str = "q4_0",
    workspace_pool: Q4WorkspacePool | None = None,
    device: torch.device | str | None = None,
    gemm_backend: str = DEFAULT_Q4_GEMM_BACKEND,
    predicate: Callable[[str, nn.Linear], bool] | None = None,
    core_storage: Any = None,
) -> int:
    """Replace matching `nn.Linear` submodules of `module` with `Q4Linear` or `Q4G128Linear`."""
    if weight_quant not in ("q4_0", "q4_g128"):
        raise ValueError(f"unsupported weight_quant {weight_quant!r}; expected 'q4_0' or 'q4_g128'")
    use_g128 = weight_quant == "q4_g128"
    group_size = Q4_G128_GROUP_SIZE if use_g128 else Q4_0_GROUP_SIZE
    if not use_g128:
        validate_q4_gemm_backend(gemm_backend)

    replacements: list[tuple[nn.Module, str, nn.Linear]] = []
    for full_name, child in module.named_modules():
        if not isinstance(child, nn.Linear) or child.in_features % group_size != 0:
            continue
        if predicate is not None and not predicate(full_name, child):
            continue
        parent_name, _, attr = full_name.rpartition(".")
        parent = module.get_submodule(parent_name) if parent_name else module
        replacements.append((parent, attr, child))

    for parent, attr, linear in replacements:
        if use_g128:
            quantized: nn.Module = Q4G128Linear.from_linear(
                linear,
                device=device,
                core_storage=core_storage,
            )
        else:
            quantized = Q4Linear.from_linear(
                linear,
                workspace_pool=workspace_pool,
                device=device,
                gemm_backend=gemm_backend,
                core_storage=core_storage,
            )
        setattr(parent, attr, quantized)
    return len(replacements)
