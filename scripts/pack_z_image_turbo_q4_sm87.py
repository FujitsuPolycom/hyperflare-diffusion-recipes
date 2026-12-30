#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Offline CPU shard-by-shard SM87 Q4_0 / Q4_G128 pre-packer for Tongyi-MAI/Z-Image-Turbo.

Reads a full BF16/FP32 `Tongyi-MAI/Z-Image-Turbo` Diffusers snapshot one tensor
at a time on CPU (requiring no GPU and bounded peak RAM), quantizes eligible
`transformer` (`ZImageTransformer2DModel`) and `text_encoder` (`Qwen3Model`)
linear weights into SM87 `q4_0` (`hyperflare_q4_0_aligned_v1`) or `q4_g128`
(`hyperflare_q4_g128_v1`), quantizes `embed_tokens` into aligned `q4_0`, drops
weights unused in text-to-image serving (Qwen3 final layer `layers[-1]`, Qwen3
final `norm`, VAE `encoder`, and VAE `quant_conv`), casts the VAE decoder to
BF16 (or FP32), and writes a compact pre-packed snapshot directory with
`q4_manifest.json` and `SHA256SUMS`.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import shutil
from typing import Any

from safetensors import safe_open
from safetensors.torch import save_file
import torch

_COPY_SUBDIRS = ("tokenizer", "scheduler")
_COPY_ROOT_FILES = ("model_index.json", "LICENSE", "README.md")

# Standalone Q4 constants and predicates matching `components/q4_0.py` and
# `recipes/z_image_turbo/bootstrap.py` so this script runs on any CPU host with
# only `torch` and `safetensors` installed (no `ignition` or `diffusers` needed).
Q4_0_GROUP_SIZE = 32
Q4_0_WORDS_PER_GROUP = 4
Q4_0_FORMAT_VERSION = "hyperflare_q4_0_aligned_v1"
Q4_G128_GROUP_SIZE = 128
Q4_G128_FORMAT_VERSION = "hyperflare_q4_g128_v1"

_DIT_QUANTIZED_BLOCK_ROOTS = frozenset({"layers", "noise_refiner", "context_refiner"})
_DIT_QUANTIZED_ATTN_LEAF = frozenset({"to_q", "to_k", "to_v"})
_DIT_QUANTIZED_FFN_LEAF = frozenset({"w1", "w2", "w3"})
_QWEN3_QUANTIZED_ATTN_LEAF = frozenset({"q_proj", "k_proj", "v_proj", "o_proj"})
_QWEN3_QUANTIZED_MLP_LEAF = frozenset({"gate_proj", "up_proj", "down_proj"})


def is_z_image_transformer_q4_linear(module_name: str) -> bool:
    parts = module_name.split(".")
    if len(parts) < 4 or parts[0] not in _DIT_QUANTIZED_BLOCK_ROOTS or not parts[1].isdigit():
        return False
    if parts[2] == "attention":
        if len(parts) == 4 and parts[3] in _DIT_QUANTIZED_ATTN_LEAF:
            return True
        if len(parts) == 5 and parts[3] == "to_out" and parts[4] == "0":
            return True
        return False
    if parts[2] == "feed_forward" and len(parts) == 4 and parts[3] in _DIT_QUANTIZED_FFN_LEAF:
        return True
    if parts[2] == "adaLN_modulation" and len(parts) == 4 and parts[3] == "0":
        return True
    return False


def is_qwen3_text_encoder_q4_linear(module_name: str) -> bool:
    parts = module_name.split(".")
    if len(parts) != 4 or parts[0] != "layers" or not parts[1].isdigit():
        return False
    if parts[2] == "self_attn":
        return parts[3] in _QWEN3_QUANTIZED_ATTN_LEAF
    if parts[2] == "mlp":
        return parts[3] in _QWEN3_QUANTIZED_MLP_LEAF
    return False


def resolve_vae_dtype(name: str) -> torch.dtype:
    if name == "bfloat16":
        return torch.bfloat16
    if name == "float32":
        return torch.float32
    raise ValueError(f"unsupported vae_dtype {name!r}; expected 'bfloat16' or 'float32'")


def quantize_tensor_to_q4_0(weight: torch.Tensor, *, row_chunk: int = 4096) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a finite 2-D float matrix `(N, K)` into SM87 aligned Q4_0 `(qs, scales)`."""
    if weight.ndim != 2 or min(weight.shape) <= 0 or weight.shape[1] % Q4_0_GROUP_SIZE != 0:
        raise ValueError(f"Q4_0 requires 2-D matrix with 32-aligned K, got {tuple(weight.shape)}")
    out_features, in_features = int(weight.shape[0]), int(weight.shape[1])
    nb32_per_row = in_features // Q4_0_GROUP_SIZE
    qs_out = torch.empty((out_features, nb32_per_row * Q4_0_WORDS_PER_GROUP), dtype=torch.int32)
    scales_out = torch.empty((out_features, nb32_per_row), dtype=torch.float16)
    for start in range(0, out_features, row_chunk):
        end = min(start + row_chunk, out_features)
        chunk = weight[start:end].detach().to("cpu", dtype=torch.float32)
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


def _search_mse_scale_g128(
    blocks: torch.Tensor,
    amax: torch.Tensor,
    *,
    grid_steps: int = 16,
    min_alpha: float = 0.55,
) -> torch.Tensor:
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
    """Quantize a finite 2-D float matrix `(N, K)` into SM87 group-128 Q4 `(uint8[N,K//2], float16[N,K//128])`."""
    if weight.ndim != 2 or min(weight.shape) <= 0 or weight.shape[1] % Q4_G128_GROUP_SIZE != 0:
        raise ValueError(f"Q4_G128 requires 2-D matrix with 128-aligned K, got {tuple(weight.shape)}")
    out_features, in_features = int(weight.shape[0]), int(weight.shape[1])
    num_groups = in_features // Q4_G128_GROUP_SIZE
    nb32_per_row = in_features // Q4_0_GROUP_SIZE
    qs_out = torch.empty((out_features, in_features // 2), dtype=torch.uint8)
    scales_out = torch.empty((out_features, num_groups), dtype=torch.float16)
    for start in range(0, out_features, row_chunk):
        end = min(start + row_chunk, out_features)
        chunk = weight[start:end].detach().to("cpu", dtype=torch.float32)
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


@dataclass
class ComponentStats:
    """Byte and tensor accounting for one packed component."""

    quantized_tensors: int = 0
    kept_tensors: int = 0
    dropped_tensors: int = 0
    input_bytes: int = 0
    output_bytes: int = 0
    shards_written: int = 0

    def to_dict(self) -> dict[str, int]:
        return {
            "quantized_tensors": self.quantized_tensors,
            "kept_tensors": self.kept_tensors,
            "dropped_tensors": self.dropped_tensors,
            "input_bytes": self.input_bytes,
            "output_bytes": self.output_bytes,
            "shards_written": self.shards_written,
        }


class _ShardedSafetensorsWriter:
    """Accumulates packed tensors up to `max_shard_bytes` and flushes numbered shards."""

    def __init__(
        self,
        dst_dir: Path,
        *,
        stem: str,
        max_shard_bytes: int,
        format_version: str = Q4_0_FORMAT_VERSION,
    ) -> None:
        self.dst_dir = dst_dir
        self.stem = stem
        self.max_shard_bytes = max(64 << 20, int(max_shard_bytes))
        self.format_version = format_version
        self._buf: dict[str, torch.Tensor] = {}
        self._buf_bytes = 0
        self._temp_files: list[tuple[Path, list[str]]] = []
        self.total_bytes = 0

    def add(self, name: str, tensor: torch.Tensor) -> None:
        t = tensor.detach().to("cpu").contiguous()
        nbytes = int(t.numel() * t.element_size())
        if self._buf and self._buf_bytes + nbytes > self.max_shard_bytes:
            self._flush()
        self._buf[name] = t
        self._buf_bytes += nbytes
        self.total_bytes += nbytes

    def _flush(self) -> None:
        if not self._buf:
            return
        idx = len(self._temp_files) + 1
        tmp_path = self.dst_dir / f".{self.stem}.tmp-{idx:05d}.safetensors"
        keys = list(self._buf.keys())
        save_file(self._buf, str(tmp_path))
        self._temp_files.append((tmp_path, keys))
        self._buf.clear()
        self._buf_bytes = 0

    def finalize(self) -> int:
        self._flush()
        n_shards = len(self._temp_files)
        if n_shards == 0:
            raise RuntimeError(f"no tensors written for {self.dst_dir}")
        if n_shards == 1:
            tmp_path, _ = self._temp_files[0]
            final_path = self.dst_dir / f"{self.stem}.safetensors"
            tmp_path.replace(final_path)
            return 1

        weight_map: dict[str, str] = {}
        for idx, (tmp_path, keys) in enumerate(self._temp_files, start=1):
            shard_name = f"{self.stem}-{idx:05d}-of-{n_shards:05d}.safetensors"
            tmp_path.replace(self.dst_dir / shard_name)
            for key in keys:
                weight_map[key] = shard_name
        index_path = self.dst_dir / f"{self.stem}.safetensors.index.json"
        index_payload = {
            "metadata": {"total_size": self.total_bytes, "format": self.format_version},
            "weight_map": weight_map,
        }
        index_path.write_text(json.dumps(index_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return n_shards


def _discover_shards(component_dir: Path, index_names: tuple[str, ...]) -> list[Path]:
    for index_name in index_names:
        index_path = component_dir / index_name
        if index_path.is_file():
            weight_map = json.loads(index_path.read_text(encoding="utf-8")).get("weight_map", {})
            shard_names = sorted(set(weight_map.values()))
            if not shard_names:
                raise FileNotFoundError(f"safetensors index {index_path} lists no shards")
            return [component_dir / name for name in shard_names]
    shards = sorted(component_dir.glob("*.safetensors"))
    if not shards:
        raise FileNotFoundError(f"no .safetensors shards found in {component_dir}")
    return shards


def _pack_transformer(
    src_dir: Path,
    dst_dir: Path,
    *,
    quant_format: str = "q4_0",
    mse_grid_steps: int = 16,
    max_shard_bytes: int,
    dry_run: bool,
) -> ComponentStats:
    stats = ComponentStats()
    use_g128 = quant_format == "q4_g128"
    group_size = Q4_G128_GROUP_SIZE if use_g128 else Q4_0_GROUP_SIZE
    fmt_version = Q4_G128_FORMAT_VERSION if use_g128 else Q4_0_FORMAT_VERSION
    if not dry_run:
        dst_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_dir / "config.json", dst_dir / "config.json")
        writer = _ShardedSafetensorsWriter(
            dst_dir, stem="diffusion_pytorch_model", max_shard_bytes=max_shard_bytes, format_version=fmt_version
        )
    else:
        writer = None

    shards = _discover_shards(
        src_dir, ("diffusion_pytorch_model.safetensors.index.json", "model.safetensors.index.json")
    )
    for shard_path in shards:
        with safe_open(str(shard_path), framework="pt", device="cpu") as reader:
            for key in reader.keys():
                module_path, _, attr_name = key.rpartition(".")
                quantize_this = attr_name == "weight" and is_z_image_transformer_q4_linear(module_path)
                if dry_run:
                    t_slice = reader.get_slice(key)
                    shape = tuple(int(d) for d in t_slice.get_shape())
                    in_elems = 1
                    for d in shape:
                        in_elems *= d
                    stats.input_bytes += in_elems * 4
                    if quantize_this and len(shape) == 2 and shape[1] % group_size == 0:
                        stats.quantized_tensors += 1
                        if use_g128:
                            stats.output_bytes += shape[0] * (shape[1] // 2) + shape[0] * (shape[1] // Q4_G128_GROUP_SIZE) * 2
                        else:
                            stats.output_bytes += shape[0] * (shape[1] // Q4_0_GROUP_SIZE) * 18
                    else:
                        stats.kept_tensors += 1
                        stats.output_bytes += in_elems * 2
                    continue

                tensor = reader.get_tensor(key)
                stats.input_bytes += int(tensor.numel() * tensor.element_size())
                if quantize_this and tensor.ndim == 2 and tensor.shape[1] % group_size == 0:
                    if use_g128:
                        qs, scales = quantize_tensor_to_q4_g128(tensor, mse_clip=True, mse_grid_steps=mse_grid_steps)
                    else:
                        qs, scales = quantize_tensor_to_q4_0(tensor)
                    del tensor
                    assert writer is not None
                    writer.add(f"{module_path}.q4_qs", qs)
                    writer.add(f"{module_path}.q4_scales", scales)
                    stats.quantized_tensors += 1
                    stats.output_bytes += int(qs.nbytes + scales.nbytes)
                else:
                    out_t = tensor.to(torch.bfloat16) if tensor.is_floating_point() else tensor
                    del tensor
                    assert writer is not None
                    writer.add(key, out_t)
                    stats.kept_tensors += 1
                    stats.output_bytes += int(out_t.nbytes)

    if writer is not None:
        stats.shards_written = writer.finalize()
    return stats


def _pack_text_encoder(
    src_dir: Path,
    dst_dir: Path,
    *,
    quant_format: str = "q4_0",
    mse_grid_steps: int = 16,
    quantize_embed_tokens: bool,
    max_shard_bytes: int,
    dry_run: bool,
) -> ComponentStats:
    stats = ComponentStats()
    use_g128 = quant_format == "q4_g128"
    lin_group_size = Q4_G128_GROUP_SIZE if use_g128 else Q4_0_GROUP_SIZE
    fmt_version = Q4_G128_FORMAT_VERSION if use_g128 else Q4_0_FORMAT_VERSION
    cfg = json.loads((src_dir / "config.json").read_text(encoding="utf-8"))
    last_layer_idx = int(cfg["num_hidden_layers"]) - 1
    skip_prefix = (f"layers.{last_layer_idx}.", "norm.")

    if not dry_run:
        dst_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_dir / "config.json", dst_dir / "config.json")
        writer = _ShardedSafetensorsWriter(
            dst_dir, stem="model", max_shard_bytes=max_shard_bytes, format_version=fmt_version
        )
    else:
        writer = None

    shards = _discover_shards(src_dir, ("model.safetensors.index.json", "pytorch_model.safetensors.index.json"))
    for shard_path in shards:
        with safe_open(str(shard_path), framework="pt", device="cpu") as reader:
            for key in reader.keys():
                norm_key = key.removeprefix("model.")
                if norm_key.startswith(skip_prefix):
                    stats.dropped_tensors += 1
                    continue
                module_path, _, attr_name = norm_key.rpartition(".")
                is_embed = attr_name == "weight" and quantize_embed_tokens and module_path == "embed_tokens"
                is_lin = attr_name == "weight" and is_qwen3_text_encoder_q4_linear(module_path)
                if dry_run:
                    t_slice = reader.get_slice(key)
                    shape = tuple(int(d) for d in t_slice.get_shape())
                    in_elems = 1
                    for d in shape:
                        in_elems *= d
                    stats.input_bytes += in_elems * 2
                    if is_embed and len(shape) == 2 and shape[1] % Q4_0_GROUP_SIZE == 0:
                        stats.quantized_tensors += 1
                        stats.output_bytes += shape[0] * (shape[1] // Q4_0_GROUP_SIZE) * 18
                    elif is_lin and len(shape) == 2 and shape[1] % lin_group_size == 0:
                        stats.quantized_tensors += 1
                        if use_g128:
                            stats.output_bytes += shape[0] * (shape[1] // 2) + shape[0] * (shape[1] // Q4_G128_GROUP_SIZE) * 2
                        else:
                            stats.output_bytes += shape[0] * (shape[1] // Q4_0_GROUP_SIZE) * 18
                    else:
                        stats.kept_tensors += 1
                        stats.output_bytes += in_elems * 2
                    continue

                tensor = reader.get_tensor(key)
                stats.input_bytes += int(tensor.numel() * tensor.element_size())
                if is_embed and tensor.ndim == 2 and tensor.shape[1] % Q4_0_GROUP_SIZE == 0:
                    qs, scales = quantize_tensor_to_q4_0(tensor)
                    del tensor
                    assert writer is not None
                    writer.add(f"{module_path}.q4_qs", qs)
                    writer.add(f"{module_path}.q4_scales", scales)
                    stats.quantized_tensors += 1
                    stats.output_bytes += int(qs.nbytes + scales.nbytes)
                elif is_lin and tensor.ndim == 2 and tensor.shape[1] % lin_group_size == 0:
                    if use_g128:
                        qs, scales = quantize_tensor_to_q4_g128(tensor, mse_clip=True, mse_grid_steps=mse_grid_steps)
                    else:
                        qs, scales = quantize_tensor_to_q4_0(tensor)
                    del tensor
                    assert writer is not None
                    writer.add(f"{module_path}.q4_qs", qs)
                    writer.add(f"{module_path}.q4_scales", scales)
                    stats.quantized_tensors += 1
                    stats.output_bytes += int(qs.nbytes + scales.nbytes)
                else:
                    out_t = tensor.to(torch.bfloat16) if tensor.is_floating_point() else tensor
                    del tensor
                    assert writer is not None
                    writer.add(norm_key, out_t)
                    stats.kept_tensors += 1
                    stats.output_bytes += int(out_t.nbytes)

    if writer is not None:
        stats.shards_written = writer.finalize()
    return stats


def _pack_vae(
    src_dir: Path,
    dst_dir: Path,
    *,
    vae_dtype_name: str,
    dry_run: bool,
) -> ComponentStats:
    stats = ComponentStats()
    target_dtype = resolve_vae_dtype(vae_dtype_name)
    out_elem_bytes = 2 if target_dtype == torch.bfloat16 else 4
    skip_prefix = ("encoder.", "quant_conv.")

    if not dry_run:
        dst_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_dir / "config.json", dst_dir / "config.json")
        out_tensors: dict[str, torch.Tensor] = {}
    else:
        out_tensors = None

    shards = _discover_shards(
        src_dir, ("diffusion_pytorch_model.safetensors.index.json", "model.safetensors.index.json")
    )
    for shard_path in shards:
        with safe_open(str(shard_path), framework="pt", device="cpu") as reader:
            for key in reader.keys():
                if key.startswith(skip_prefix):
                    stats.dropped_tensors += 1
                    continue
                if dry_run:
                    t_slice = reader.get_slice(key)
                    shape = tuple(int(d) for d in t_slice.get_shape())
                    in_elems = 1
                    for d in shape:
                        in_elems *= d
                    stats.input_bytes += in_elems * 4
                    stats.kept_tensors += 1
                    stats.output_bytes += in_elems * out_elem_bytes
                    continue

                tensor = reader.get_tensor(key)
                stats.input_bytes += int(tensor.numel() * tensor.element_size())
                out_t = (tensor.to(target_dtype) if tensor.is_floating_point() else tensor).contiguous()
                del tensor
                assert out_tensors is not None
                out_tensors[key] = out_t
                stats.kept_tensors += 1
                stats.output_bytes += int(out_t.nbytes)

    if out_tensors is not None:
        save_file(out_tensors, str(dst_dir / "diffusion_pytorch_model.safetensors"))
        stats.shards_written = 1
    return stats


def _write_sha256sums(root_dir: Path) -> Path:
    lines: list[str] = []
    for path in sorted(root_dir.rglob("*")):
        if not path.is_file() or path.name == "SHA256SUMS":
            continue
        digest = hashlib.sha256()
        with path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(4 << 20), b""):
                digest.update(chunk)
        rel = path.relative_to(root_dir).as_posix()
        lines.append(f"{digest.hexdigest()}  {rel}")
    out_path = root_dir / "SHA256SUMS"
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def pack_z_image_turbo_q4_sm87(
    src: str | Path,
    dst: str | Path,
    *,
    quant_format: str = "q4_0",
    mse_grid_steps: int = 16,
    vae_dtype: str = "bfloat16",
    quantize_embed_tokens: bool = True,
    max_shard_bytes: int = 2 << 30,
    overwrite: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Stream and pack a Tongyi-MAI/Z-Image-Turbo snapshot into SM87 Q4_0 or Q4_G128 format."""
    if quant_format not in ("q4_0", "q4_g128"):
        raise ValueError(f"unsupported quant_format {quant_format!r}; expected 'q4_0' or 'q4_g128'")
    src_path = Path(src).resolve()
    dst_path = Path(dst).resolve()
    if not (src_path / "transformer").is_dir() or not (src_path / "text_encoder").is_dir() or not (src_path / "vae").is_dir():
        raise FileNotFoundError(
            f"source directory {src_path} must contain transformer/, text_encoder/, and vae/ subdirectories"
        )
    if not dry_run:
        if dst_path.exists():
            if not overwrite:
                raise FileExistsError(f"destination {dst_path} already exists (pass --overwrite to replace)")
            shutil.rmtree(dst_path)
        dst_path.mkdir(parents=True, exist_ok=True)
        for subdir in _COPY_SUBDIRS:
            src_sub = src_path / subdir
            if src_sub.is_dir():
                shutil.copytree(src_sub, dst_path / subdir)
        for fname in _COPY_ROOT_FILES:
            src_file = src_path / fname
            if src_file.is_file():
                shutil.copy2(src_file, dst_path / fname)

    transformer_stats = _pack_transformer(
        src_path / "transformer",
        dst_path / "transformer",
        quant_format=quant_format,
        mse_grid_steps=mse_grid_steps,
        max_shard_bytes=max_shard_bytes,
        dry_run=dry_run,
    )
    text_encoder_stats = _pack_text_encoder(
        src_path / "text_encoder",
        dst_path / "text_encoder",
        quant_format=quant_format,
        mse_grid_steps=mse_grid_steps,
        quantize_embed_tokens=quantize_embed_tokens,
        max_shard_bytes=max_shard_bytes,
        dry_run=dry_run,
    )
    vae_stats = _pack_vae(
        src_path / "vae",
        dst_path / "vae",
        vae_dtype_name=vae_dtype,
        dry_run=dry_run,
    )

    total_output_bytes = (
        transformer_stats.output_bytes + text_encoder_stats.output_bytes + vae_stats.output_bytes
    )
    fmt_version = Q4_G128_FORMAT_VERSION if quant_format == "q4_g128" else Q4_0_FORMAT_VERSION
    grp_size = Q4_G128_GROUP_SIZE if quant_format == "q4_g128" else Q4_0_GROUP_SIZE
    manifest: dict[str, Any] = {
        "format": fmt_version,
        "group_size": grp_size,
        "source_repository": "Tongyi-MAI/Z-Image-Turbo",
        "quantized_components": ["text_encoder", "transformer"],
        "embed_tokens_quantized": bool(quantize_embed_tokens),
        "embed_tokens_format": Q4_0_FORMAT_VERSION if quantize_embed_tokens else "bf16",
        "vae_dtype": vae_dtype,
        "total_output_bytes": total_output_bytes,
        "stats": {
            "transformer": transformer_stats.to_dict(),
            "text_encoder": text_encoder_stats.to_dict(),
            "vae": vae_stats.to_dict(),
        },
    }
    if not dry_run:
        (dst_path / "q4_manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        _write_sha256sums(dst_path)
    return manifest


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Offline CPU shard-by-shard SM87 Q4_0 / Q4_G128 pre-packer for Tongyi-MAI/Z-Image-Turbo.",
    )
    parser.add_argument("--src", type=Path, required=True, help="Source Tongyi-MAI/Z-Image-Turbo snapshot directory")
    parser.add_argument("--dst", type=Path, required=True, help="Destination directory for pre-packed Q4 snapshot")
    parser.add_argument(
        "--quant-format",
        choices=("q4_0", "q4_g128"),
        default="q4_0",
        help="Linear quantization format: q4_0 (group-32 W4A16) or q4_g128 (group-128 INT8 TC W4A8)",
    )
    parser.add_argument(
        "--mse-grid-steps",
        type=int,
        default=16,
        help="MSE clipping search grid steps for q4_g128 (default: 16)",
    )
    parser.add_argument(
        "--vae-dtype",
        choices=("bfloat16", "float32"),
        default="bfloat16",
        help="Target AutoencoderKL decoder dtype (default: bfloat16)",
    )
    parser.add_argument(
        "--quantize-embed-tokens",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Quantize Qwen3 embed_tokens to aligned Q4_0 (default: true; saves 533 MiB vs BF16)",
    )
    parser.add_argument(
        "--shard-max-gb",
        type=float,
        default=2.0,
        help="Maximum safetensors shard size in GiB (default: 2.0)",
    )
    parser.add_argument("--overwrite", action="store_true", help="Replace existing --dst directory")
    parser.add_argument("--dry-run", action="store_true", help="Audit tensor shapes and packed sizes without writing")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    manifest = pack_z_image_turbo_q4_sm87(
        args.src,
        args.dst,
        quant_format=args.quant_format,
        mse_grid_steps=args.mse_grid_steps,
        vae_dtype=args.vae_dtype,
        quantize_embed_tokens=args.quantize_embed_tokens,
        max_shard_bytes=int(args.shard_max_gb * (1 << 30)),
        overwrite=args.overwrite,
        dry_run=args.dry_run,
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
