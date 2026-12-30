# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Preparation bootstrap and SM87 Q4 streaming loader for single-GPU Z-Image-Turbo cores."""

from __future__ import annotations

from dataclasses import dataclass, field
import gc
import importlib
import json
import math
import os
from pathlib import Path
import types
from typing import Any

from diffusers.models.autoencoders import AutoencoderKL
from diffusers.models.normalization import RMSNorm
from diffusers.models.transformers.transformer_z_image import ZImageTransformer2DModel
from ignition.preparation.bootstrap import BasePreparationConfig
from ignition.preparation.model import PreparedModel
from ignition.preparation.persistent import persistent_empty
from ignition.preparation.rebuild_manifest import WeightDeclaration, declare_weights
from safetensors import safe_open
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import Qwen3Config, Qwen3Model
from transformers.models.qwen3.modeling_qwen3 import Qwen3RotaryEmbedding

from hyperflare_diffusion_recipes.components.preparation import (
    DiffusionResolutionSpec,
    prepare_diffusion_frontend_and_assets,
    prepare_diffusion_model,
    resolution_specs_from_canvas,
)
from hyperflare_diffusion_recipes.components.q4_0 import (
    Q4_0_FORMAT_VERSION,
    Q4_0_GROUP_SIZE,
    Q4_G128_FORMAT_VERSION,
    Q4_G128_GROUP_SIZE,
    Q4Embedding,
    Q4G128Linear,
    Q4Linear,
    Q4WorkspacePool,
    q4_linear_needs_workspace,
    quantize_module_linears_to_q4,
    quantize_per_row_s8_for_q4_g128,
)
from hyperflare_diffusion_recipes.recipes.z_image_turbo.model import (
    ZImageTurboDecoder,
    ZImageTurboDenoiser,
    ZImageTurboTextEncoder,
)
from hyperflare_diffusion_recipes.recipes.z_image_turbo.recipe import (
    ATTENTION_BACKEND_CHOICES,
    DEFAULT_ATTENTION_BACKEND,
    PATCH_SIZE,
    RECIPE,
    ZImageTurboParameters,
)

_DIT_QUANTIZED_BLOCK_ROOTS = frozenset({"layers", "noise_refiner", "context_refiner"})
_DIT_QUANTIZED_ATTN_LEAF = frozenset({"to_q", "to_k", "to_v"})
_DIT_QUANTIZED_FFN_LEAF = frozenset({"w1", "w2", "w3"})
_QWEN3_QUANTIZED_ATTN_LEAF = frozenset({"q_proj", "k_proj", "v_proj", "o_proj"})
_QWEN3_QUANTIZED_MLP_LEAF = frozenset({"gate_proj", "up_proj", "down_proj"})

_VAE_DTYPE_MAP: dict[str, torch.dtype] = {
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
}


def resolve_vae_dtype(name: str) -> torch.dtype:
    """Resolve a validated CLI `--vae-dtype` name to its `torch.dtype`."""
    if name not in _VAE_DTYPE_MAP:
        raise ValueError(f"unsupported vae_dtype {name!r}; expected one of {tuple(_VAE_DTYPE_MAP)}")
    return _VAE_DTYPE_MAP[name]


def is_z_image_transformer_q4_linear(module_name: str) -> bool:
    """Return True when `module_name` is a Z-Image DiT block linear eligible for 4-bit quantization.

    Quantizes attention projections (`to_q`, `to_k`, `to_v`, `to_out.0`), FFN
    projections (`w1`, `w2`, `w3`), and per-layer `adaLN_modulation.0` across
    `layers`, `noise_refiner`, and `context_refiner` while leaving
    `all_x_embedder`, `all_final_layer`, `t_embedder`, `cap_embedder`, norms,
    and learned pad tokens in BF16.
    """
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
    """Return True when `module_name` is a Qwen3 text-encoder layer linear eligible for 4-bit quantization."""
    parts = module_name.split(".")
    if len(parts) != 4 or parts[0] != "layers" or not parts[1].isdigit():
        return False
    if parts[2] == "self_attn":
        return parts[3] in _QWEN3_QUANTIZED_ATTN_LEAF
    if parts[2] == "mlp":
        return parts[3] in _QWEN3_QUANTIZED_MLP_LEAF
    return False


def _drop_file_page_cache(path: Path) -> None:
    """Advise the OS to release read-once shard pages on unified-memory hosts."""
    if not hasattr(os, "posix_fadvise"):
        return
    try:
        fd = os.open(str(path), os.O_RDONLY)
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)
    except OSError:
        pass


def _discover_component_shards(component_dir: Path, *, index_names: tuple[str, ...]) -> list[Path]:
    """Resolve ordered safetensors shard paths in a Diffusers or Transformers component directory."""
    for index_name in index_names:
        index_path = component_dir / index_name
        if index_path.is_file():
            weight_map = json.loads(index_path.read_text(encoding="utf-8")).get("weight_map", {})
            shard_names = sorted(set(weight_map.values()))
            if not shard_names:
                raise FileNotFoundError(f"safetensors index {index_path} lists no weight shards")
            shards = [component_dir / name for name in shard_names]
            missing = [str(p) for p in shards if not p.is_file()]
            if missing:
                raise FileNotFoundError(f"missing safetensors shard(s) in {component_dir}: {missing}")
            return shards

    discovered = sorted(component_dir.glob("*.safetensors"))
    if not discovered:
        raise FileNotFoundError(f"no .safetensors files found in {component_dir}")
    return discovered


def _materialize_param_tensor(
    cpu_tensor: torch.Tensor,
    *,
    device: torch.device,
    dtype: torch.dtype,
    core_storage: Any = None,
) -> torch.Tensor:
    src = cpu_tensor.detach().to(dtype=dtype).contiguous()
    if core_storage is not None and device.type == "cuda":
        dst = persistent_empty(src.shape, dtype, device)
        dst.copy_(src)
        return dst
    return src.to(device=device)


def _load_q4_manifest(snapshot_path: Path) -> dict[str, Any] | None:
    manifest_path = snapshot_path / "q4_manifest.json"
    if not manifest_path.is_file():
        return None
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    fmt = manifest.get("format")
    if fmt not in (Q4_0_FORMAT_VERSION, Q4_G128_FORMAT_VERSION):
        raise ValueError(
            f"unsupported pre-packed Q4 manifest format {fmt!r} in {manifest_path}; "
            f"expected {Q4_0_FORMAT_VERSION!r} or {Q4_G128_FORMAT_VERSION!r}"
        )
    return manifest


_SAGE_EXT_CACHE: Any = False


def _try_load_sage_attn_ext() -> Any:
    """Return prebuilt SM87 `hyperflare_sage_sm87_cuda` extension if available, else None."""
    global _SAGE_EXT_CACHE
    if _SAGE_EXT_CACHE is not False:
        return _SAGE_EXT_CACHE
    try:
        _SAGE_EXT_CACHE = importlib.import_module("hyperflare_sage_sm87_cuda")
    except ImportError:
        _SAGE_EXT_CACHE = None
    return _SAGE_EXT_CACHE


def _install_prepacked_q4_linear(
    root: nn.Module,
    module_path: str,
    qs: torch.Tensor,
    scales: torch.Tensor,
    *,
    bias: torch.Tensor | None,
    use_g128: bool,
    workspace_pool: Q4WorkspacePool | None,
    device: torch.device,
    core_storage: Any,
) -> None:
    parent_path, _, attr = module_path.rpartition(".")
    parent_mod = root.get_submodule(parent_path) if parent_path else root
    target_mod = getattr(parent_mod, attr)
    if isinstance(target_mod, nn.Embedding):
        q4_emb = Q4Embedding.from_prepacked(
            qs,
            scales,
            num_embeddings=target_mod.num_embeddings,
            embedding_dim=target_mod.embedding_dim,
            device=device,
            core_storage=core_storage,
        )
        setattr(parent_mod, attr, q4_emb)
        return
    if not isinstance(target_mod, nn.Linear):
        raise RuntimeError(f"expected nn.Linear at {module_path!r}, found {type(target_mod).__name__}")
    if use_g128 or qs.dtype == torch.uint8:
        q4_mod: nn.Module = Q4G128Linear.from_prepacked(
            qs,
            scales,
            out_features=target_mod.out_features,
            in_features=target_mod.in_features,
            bias=bias,
            device=device,
            core_storage=core_storage,
        )
    else:
        q4_mod = Q4Linear.from_prepacked(
            qs,
            scales,
            out_features=target_mod.out_features,
            in_features=target_mod.in_features,
            bias=bias,
            workspace_pool=workspace_pool,
            device=device,
            core_storage=core_storage,
        )
    setattr(parent_mod, attr, q4_mod)


def _stream_q4_component(
    root: nn.Module,
    shards: list[Path],
    *,
    component_label: str,
    is_q4_linear: Any,
    device: torch.device,
    dtype: torch.dtype,
    weight_quant: str,
    workspace_pool: Q4WorkspacePool | None,
    core_storage: Any,
    skip_prefix: tuple[str, ...] = (),
    strip_prefix: str = "",
    quantize_embed_tokens: bool = False,
) -> None:
    """Stream safetensors shards into a meta-initialized module, quantizing eligible linears."""
    use_g128 = weight_quant == "q4_g128"
    group_size = Q4_G128_GROUP_SIZE if use_g128 else Q4_0_GROUP_SIZE
    pending_qs: dict[str, torch.Tensor] = {}
    pending_scales: dict[str, torch.Tensor] = {}
    pending_biases: dict[str, torch.Tensor] = {}

    for shard_path in shards:
        with safe_open(str(shard_path), framework="pt", device="cpu") as reader:
            for key in reader.keys():
                norm_key = key.removeprefix(strip_prefix) if strip_prefix else key
                if skip_prefix and norm_key.startswith(skip_prefix):
                    continue
                if "." in norm_key:
                    module_path, attr_name = norm_key.rsplit(".", 1)
                else:
                    module_path, attr_name = "", norm_key

                if attr_name == "q4_qs":
                    cpu_qs = reader.get_tensor(key)
                    if module_path in pending_scales:
                        _install_prepacked_q4_linear(
                            root,
                            module_path,
                            cpu_qs,
                            pending_scales.pop(module_path),
                            bias=pending_biases.pop(module_path, None),
                            use_g128=use_g128,
                            workspace_pool=workspace_pool,
                            device=device,
                            core_storage=core_storage,
                        )
                    else:
                        pending_qs[module_path] = cpu_qs
                    continue

                if attr_name == "q4_scales":
                    cpu_scales = reader.get_tensor(key)
                    if module_path in pending_qs:
                        _install_prepacked_q4_linear(
                            root,
                            module_path,
                            pending_qs.pop(module_path),
                            cpu_scales,
                            bias=pending_biases.pop(module_path, None),
                            use_g128=use_g128,
                            workspace_pool=workspace_pool,
                            device=device,
                            core_storage=core_storage,
                        )
                    else:
                        pending_scales[module_path] = cpu_scales
                    continue

                if quantize_embed_tokens and module_path == "embed_tokens" and attr_name == "weight":
                    cpu_tensor = reader.get_tensor(key)
                    if cpu_tensor.shape[1] % Q4_0_GROUP_SIZE == 0:
                        root.embed_tokens = Q4Embedding.from_float_tensor(
                            cpu_tensor, device=device, core_storage=core_storage
                        )
                        del cpu_tensor
                        continue

                if is_q4_linear(module_path):
                    parent_path, _, linear_attr = module_path.rpartition(".")
                    parent_mod = root.get_submodule(parent_path) if parent_path else root
                    target_mod = getattr(parent_mod, linear_attr)
                    cpu_tensor = reader.get_tensor(key)
                    if attr_name == "weight" and isinstance(target_mod, nn.Linear) and target_mod.in_features % group_size == 0:
                        if use_g128:
                            q4_mod: nn.Module = Q4G128Linear.from_float_tensor(
                                cpu_tensor,
                                bias=pending_biases.pop(module_path, None),
                                device=device,
                                core_storage=core_storage,
                            )
                        else:
                            q4_mod = Q4Linear.from_float_tensor(
                                cpu_tensor,
                                bias=pending_biases.pop(module_path, None),
                                workspace_pool=workspace_pool,
                                device=device,
                                core_storage=core_storage,
                            )
                        del cpu_tensor
                        setattr(parent_mod, linear_attr, q4_mod)
                        continue
                    if attr_name == "bias":
                        bias_t = _materialize_param_tensor(
                            cpu_tensor, device=device, dtype=dtype, core_storage=core_storage
                        )
                        del cpu_tensor
                        if isinstance(target_mod, (Q4Linear, Q4G128Linear)):
                            target_mod.bias = nn.Parameter(bias_t, requires_grad=False)
                        else:
                            pending_biases[module_path] = bias_t
                        continue

                owner = root.get_submodule(module_path) if module_path else root
                existing = owner._parameters.get(attr_name)
                if existing is None:
                    raise KeyError(f"unexpected {component_label} parameter {key!r}")
                cpu_tensor = reader.get_tensor(key)
                if tuple(cpu_tensor.shape) != tuple(existing.shape):
                    raise RuntimeError(
                        f"shape mismatch for {component_label} {key!r}: checkpoint has {tuple(cpu_tensor.shape)}, "
                        f"model expects {tuple(existing.shape)}"
                    )
                materialized = _materialize_param_tensor(
                    cpu_tensor, device=device, dtype=dtype, core_storage=core_storage
                )
                del cpu_tensor
                owner._parameters[attr_name] = nn.Parameter(materialized, requires_grad=False)
        _drop_file_page_cache(shard_path)

    if pending_qs or pending_scales or pending_biases:
        raise RuntimeError(
            f"unpaired {component_label} Q4 tensors: qs={sorted(pending_qs)}, "
            f"scales={sorted(pending_scales)}, biases={sorted(pending_biases)}"
        )


def load_z_image_transformer_q4_streaming(
    transformer_dir: str | Path,
    *,
    device: torch.device | str,
    dtype: torch.dtype = torch.bfloat16,
    workspace_pool: Q4WorkspacePool | None = None,
    weight_quant: str = "q4_0",
    core_storage: Any = None,
) -> ZImageTransformer2DModel:
    """Stream `ZImageTransformer2DModel` shards from a raw or pre-packed Q4_0/Q4_G128 directory."""
    directory = Path(transformer_dir)
    config_path = directory / "config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"missing Z-Image transformer config: {config_path}")
    raw_config = json.loads(config_path.read_text(encoding="utf-8"))
    torch_device = torch.device(device)

    with torch.device("meta"):
        transformer = ZImageTransformer2DModel.from_config(raw_config)

    shards = _discover_component_shards(
        directory,
        index_names=("diffusion_pytorch_model.safetensors.index.json", "model.safetensors.index.json"),
    )
    _stream_q4_component(
        transformer,
        shards,
        component_label="transformer",
        is_q4_linear=is_z_image_transformer_q4_linear,
        device=torch_device,
        dtype=dtype,
        weight_quant=weight_quant,
        workspace_pool=workspace_pool,
        core_storage=core_storage,
    )

    meta_params = [name for name, p in transformer.named_parameters() if p.is_meta]
    meta_buffers = [name for name, b in transformer.named_buffers() if b.is_meta]
    if meta_params or meta_buffers:
        raise RuntimeError(
            f"unmaterialized meta tensors remain on ZImageTransformer2DModel: "
            f"params={meta_params}, buffers={meta_buffers}"
        )
    transformer.eval()
    return transformer


def load_z_image_text_encoder_q4_streaming(
    text_encoder_dir: str | Path,
    *,
    device: torch.device | str,
    dtype: torch.dtype = torch.bfloat16,
    workspace_pool: Q4WorkspacePool | None = None,
    weight_quant: str = "q4_0",
    quantize_embed_tokens: bool = True,
    core_storage: Any = None,
) -> Qwen3Model:
    """Stream `Qwen3Model` layers `0..N-2` into Q4_0/Q4_G128 storage, skipping unused final layer and norm."""
    directory = Path(text_encoder_dir)
    config_path = directory / "config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"missing Qwen3 text_encoder config: {config_path}")
    qwen_config = Qwen3Config.from_json_file(str(config_path))
    last_layer_idx = int(qwen_config.num_hidden_layers) - 1
    skip_prefix = (f"layers.{last_layer_idx}.", "norm.")
    torch_device = torch.device(device)

    with torch.device("meta"):
        text_encoder = Qwen3Model(qwen_config)
    rotary_emb = Qwen3RotaryEmbedding(config=qwen_config)
    for buf_name, buf in list(rotary_emb._buffers.items()):
        if buf is not None:
            rotary_emb._buffers[buf_name] = _materialize_param_tensor(
                buf.data, device=torch_device, dtype=buf.dtype, core_storage=core_storage
            )
    text_encoder.rotary_emb = rotary_emb

    shards = _discover_component_shards(
        directory,
        index_names=("model.safetensors.index.json", "pytorch_model.safetensors.index.json"),
    )
    _stream_q4_component(
        text_encoder,
        shards,
        component_label="text_encoder",
        is_q4_linear=is_qwen3_text_encoder_q4_linear,
        device=torch_device,
        dtype=dtype,
        weight_quant=weight_quant,
        workspace_pool=workspace_pool,
        core_storage=core_storage,
        skip_prefix=skip_prefix,
        strip_prefix="model.",
        quantize_embed_tokens=quantize_embed_tokens,
    )

    meta_params = [
        name for name, p in text_encoder.named_parameters() if p.is_meta and not name.startswith(skip_prefix)
    ]
    meta_buffers = [
        name for name, b in text_encoder.named_buffers() if b.is_meta and not name.startswith(skip_prefix)
    ]
    if meta_params or meta_buffers:
        raise RuntimeError(
            f"unmaterialized meta tensors remain on Qwen3Model (layers 0..{last_layer_idx - 1}): "
            f"params={meta_params}, buffers={meta_buffers}"
        )
    text_encoder.eval()
    return text_encoder


def load_z_image_vae_decoder_streaming(
    vae_dir: str | Path,
    *,
    device: torch.device | str,
    dtype: torch.dtype = torch.bfloat16,
    core_storage: Any = None,
) -> AutoencoderKL:
    """Stream `AutoencoderKL` decoder (and optional `post_quant_conv`), dropping unused encoder weights."""
    directory = Path(vae_dir)
    config_path = directory / "config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"missing AutoencoderKL config: {config_path}")
    raw_config = json.loads(config_path.read_text(encoding="utf-8"))
    torch_device = torch.device(device)

    with torch.device("meta"):
        vae = AutoencoderKL.from_config(raw_config)

    shards = _discover_component_shards(
        directory,
        index_names=("diffusion_pytorch_model.safetensors.index.json", "model.safetensors.index.json"),
    )
    skip_prefix = ("encoder.", "quant_conv.")
    for shard_path in shards:
        with safe_open(str(shard_path), framework="pt", device="cpu") as reader:
            for key in reader.keys():
                if key.startswith(skip_prefix):
                    continue
                if "." in key:
                    module_path, attr_name = key.rsplit(".", 1)
                else:
                    module_path, attr_name = "", key
                owner = vae.get_submodule(module_path) if module_path else vae
                existing = owner._parameters.get(attr_name)
                if existing is None:
                    raise KeyError(f"unexpected VAE parameter {key!r}")
                cpu_tensor = reader.get_tensor(key)
                if tuple(cpu_tensor.shape) != tuple(existing.shape):
                    raise RuntimeError(
                        f"shape mismatch for VAE {key!r}: checkpoint has {tuple(cpu_tensor.shape)}, "
                        f"model expects {tuple(existing.shape)}"
                    )
                materialized = _materialize_param_tensor(
                    cpu_tensor, device=torch_device, dtype=dtype, core_storage=core_storage
                )
                del cpu_tensor
                owner._parameters[attr_name] = nn.Parameter(materialized, requires_grad=False)
        _drop_file_page_cache(shard_path)

    meta_decoder = [name for name, p in vae.decoder.named_parameters() if p.is_meta]
    if vae.post_quant_conv is not None:
        meta_decoder.extend(f"post_quant_conv.{n}" for n, p in vae.post_quant_conv.named_parameters() if p.is_meta)
    if meta_decoder:
        raise RuntimeError(f"unmaterialized meta tensors remain on VAE decoder: {meta_decoder}")
    vae.eval()
    return vae


def quantize_z_image_modules_to_q4(
    *,
    encode_stage: ZImageTurboTextEncoder,
    transformer: ZImageTransformer2DModel,
    weight_quant: str = "q4_0",
    workspace_pool: Q4WorkspacePool | None = None,
    device: torch.device | str | None = None,
    quantize_embed_tokens: bool = True,
    core_storage: Any = None,
) -> tuple[int, int]:
    """Quantize in-memory `ZImageTurboTextEncoder` and `ZImageTransformer2DModel` to Q4_0 or Q4_G128."""
    target_device = (
        torch.device(device)
        if device is not None
        else (
            workspace_pool.device
            if workspace_pool is not None
            else next(transformer.parameters()).device
        )
    )
    text_count = quantize_module_linears_to_q4(
        encode_stage,
        weight_quant=weight_quant,
        workspace_pool=workspace_pool,
        device=target_device,
        predicate=lambda name, _lin: is_qwen3_text_encoder_q4_linear(name),
        core_storage=core_storage,
    )
    if (
        quantize_embed_tokens
        and isinstance(encode_stage.embed_tokens, nn.Embedding)
        and encode_stage.embed_tokens.embedding_dim % Q4_0_GROUP_SIZE == 0
    ):
        encode_stage.embed_tokens = Q4Embedding.from_embedding(
            encode_stage.embed_tokens,
            device=target_device,
            core_storage=core_storage,
        )
    dit_count = quantize_module_linears_to_q4(
        transformer,
        weight_quant=weight_quant,
        workspace_pool=workspace_pool,
        device=target_device,
        predicate=lambda name, _lin: is_z_image_transformer_q4_linear(name),
        core_storage=core_storage,
    )
    return text_count, dit_count


@dataclass(frozen=True)
class PreparationConfig(BasePreparationConfig):
    """Preparation settings for Z-Image-Turbo graph capture."""

    parameters: ZImageTurboParameters = field(default_factory=lambda: RECIPE.parameters)
    device: int = 0
    dtype: torch.dtype = torch.bfloat16

    def __post_init__(self) -> None:
        if not isinstance(self.parameters, ZImageTurboParameters):
            raise TypeError("Z-Image-Turbo PreparationConfig requires ZImageTurboParameters")


def declare_z_image_turbo_weights(
    encode_stage: nn.Module,
    transformer: nn.Module,
    vae: nn.Module,
) -> WeightDeclaration:
    """Declare semantic prepared-weight groups for Z-Image-Turbo text encoder, transformer, and VAE decoder."""
    roots: dict[str, object] = {
        "text_encoder": encode_stage,
        "transformer": transformer,
        "vae": vae,
    }
    components: dict[str, str] = {
        "text_encoder.embed_tokens": "text_encoder",
        "transformer.x_pad_token": "transformer",
        "transformer.cap_pad_token": "transformer",
        "transformer.all_x_embedder": "transformer",
        "transformer.all_final_layer": "transformer",
        "transformer.noise_refiner": "transformer",
        "transformer.context_refiner": "transformer",
        "transformer.t_embedder": "transformer",
        "transformer.cap_embedder": "transformer",
        "vae.post_quant_conv": "vae",
        "vae.decoder": "vae",
    }
    return declare_weights(roots, components=components, layers=("layers",))


def _enable_fused_rms_norm(transformer: ZImageTransformer2DModel) -> None:
    """Replace unfused FP32-casting diffusers RMSNorm with fused `F.rms_norm`.

    Eliminates two full `(seq_len, 3840)` FP32 temporary tensors (~135 MiB at 1024x1024)
    in both export graph capture and live serving while preserving FP32 variance accuracy.
    """

    def _rms_forward_fused(self: Any, hidden_states: torch.Tensor) -> torch.Tensor:
        out = F.rms_norm(hidden_states, (hidden_states.shape[-1],), self.weight, self.eps)
        if getattr(self, "bias", None) is not None:
            out = out + self.bias
        return out

    for module in transformer.modules():
        if isinstance(module, RMSNorm) and getattr(module, "elementwise_affine", True):
            module.forward = types.MethodType(_rms_forward_fused, module)


def _maybe_prequant_q4_g128(
    x: torch.Tensor, linear: nn.Module
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Pre-quantize a shared activation once when `Q4G128Linear` is active."""
    if not isinstance(linear, Q4G128Linear):
        return None
    rows = x.numel() // linear.in_features
    if rows <= 0:
        return None
    return quantize_per_row_s8_for_q4_g128(x.reshape(rows, linear.in_features))


class _ZImageTurboFastAttnProcessor:
    """CUDA-graph-safe Z-Image single-stream attention processor without FP32 RoPE copies.

    - Shares one per-row INT8 activation quantization across `to_q`, `to_k`, and `to_v`
      when `Q4G128Linear` is active (3x amortization).
    - Applies 3-axis rotary embeddings directly in working dtype using real/imag parts
      of `freqs_cis`, eliminating two full `(B, S, H, D)` FP32 temporary allocations per block.
    - When `attention_backend="sage"`, dispatches SM87 SageAttention v1 (`HEAD_DIM=128`,
      INT8 QK / BF16 V) for unmasked BF16 sequences with `S >= 4096` if
      `hyperflare_sage_sm87_cuda` is installed, falling back to
      `F.scaled_dot_product_attention` otherwise.
    """

    def __init__(self, *, attention_backend: str = DEFAULT_ATTENTION_BACKEND) -> None:
        if attention_backend not in ATTENTION_BACKEND_CHOICES:
            raise ValueError(
                f"unsupported attention_backend {attention_backend!r}; expected one of {ATTENTION_BACKEND_CHOICES}"
            )
        self.attention_backend = attention_backend

    def __call__(
        self,
        attn: Any,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        freqs_cis: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del encoder_hidden_states
        shared_q8 = _maybe_prequant_q4_g128(hidden_states, attn.to_q)
        if shared_q8 is not None and isinstance(attn.to_k, Q4G128Linear) and isinstance(attn.to_v, Q4G128Linear):
            query = attn.to_q(hidden_states, pre_q8=shared_q8)
            key = attn.to_k(hidden_states, pre_q8=shared_q8)
            value = attn.to_v(hidden_states, pre_q8=shared_q8)
        else:
            query = attn.to_q(hidden_states)
            key = attn.to_k(hidden_states)
            value = attn.to_v(hidden_states)

        query = query.unflatten(-1, (attn.heads, -1))
        key = key.unflatten(-1, (attn.heads, -1))
        value = value.unflatten(-1, (attn.heads, -1))

        if attn.norm_q is not None:
            query = attn.norm_q(query)
        if attn.norm_k is not None:
            key = attn.norm_k(key)

        if freqs_cis is not None:
            dtype = query.dtype
            cos = freqs_cis.real.to(dtype=dtype).unsqueeze(2)
            sin = freqs_cis.imag.to(dtype=dtype).unsqueeze(2)
            q_even = query[..., 0::2]
            q_odd = query[..., 1::2]
            query = torch.stack((q_even * cos - q_odd * sin, q_even * sin + q_odd * cos), dim=-1).flatten(3)
            k_even = key[..., 0::2]
            k_odd = key[..., 1::2]
            key = torch.stack((k_even * cos - k_odd * sin, k_even * sin + k_odd * cos), dim=-1).flatten(3)

        if attention_mask is not None and attention_mask.ndim == 2:
            attention_mask = attention_mask[:, None, None, :]

        sage_ext = (
            _try_load_sage_attn_ext()
            if (
                self.attention_backend == "sage"
                and query.is_cuda
                and attention_mask is None
                and query.dtype == torch.bfloat16
                and query.shape[1] >= 4096
                and query.shape[-1] == 128
            )
            else None
        )
        if sage_ext is not None:
            q_t = query.transpose(1, 2).contiguous()
            del query
            k_t = key.transpose(1, 2).contiguous()
            del key
            v_t = value.transpose(1, 2).contiguous()
            del value
            attn_out = sage_ext.sage_attn_hd128_bf16(
                q_t,
                k_t,
                v_t,
                None,
                1.0 / math.sqrt(128.0),
            )
            del q_t, k_t, v_t
        else:
            attn_out = F.scaled_dot_product_attention(
                query.transpose(1, 2),
                key.transpose(1, 2),
                value.transpose(1, 2),
                attn_mask=attention_mask,
                dropout_p=0.0,
                is_causal=False,
            )
        hidden_states = attn_out.transpose(1, 2).flatten(2, 3)

        output = attn.to_out[0](hidden_states)
        if len(attn.to_out) > 1:
            output = attn.to_out[1](output)
        return output


def _enable_fast_z_image_attention(
    transformer: ZImageTransformer2DModel,
    *,
    attention_backend: str = DEFAULT_ATTENTION_BACKEND,
) -> None:
    """Install `_ZImageTurboFastAttnProcessor` across all Z-Image attention blocks."""
    proc = _ZImageTurboFastAttnProcessor(attention_backend=attention_backend)
    for module in transformer.modules():
        if hasattr(module, "set_processor") and hasattr(module, "to_q") and hasattr(module, "to_out"):
            module.set_processor(proc)


def _enable_inplace_vae_silu(vae: AutoencoderKL) -> None:
    """Switch `AutoencoderKL.decoder` SiLU activations to bit-exact in-place execution."""
    for module in vae.decoder.modules():
        if isinstance(module, nn.SiLU) and not module.inplace:
            module.inplace = True


def _enable_inplace_ffn_silu_gating(transformer: ZImageTransformer2DModel) -> None:
    """Replace out-of-place `F.silu(x1) * x3` on Z-Image FeedForward blocks with in-place gating.

    Chunks tokens into 1536-token slices for sequences longer than 1536 tokens so peak
    FFN activations fit inside the shared SM87 graph pool, and shares one per-row INT8
    activation quantization across `w1` and `w3` when `Q4G128Linear` is active.
    """

    def _run_ffn_slice(self: Any, xc: torch.Tensor) -> torch.Tensor:
        shared_q8 = _maybe_prequant_q4_g128(xc, self.w1)
        if shared_q8 is not None and isinstance(self.w3, Q4G128Linear):
            x1 = self.w1(xc, pre_q8=shared_q8)
            F.silu(x1, inplace=True)
            x3 = self.w3(xc, pre_q8=shared_q8)
        else:
            x1 = self.w1(xc)
            F.silu(x1, inplace=True)
            x3 = self.w3(xc)
        x1.mul_(x3)
        del x3
        return self.w2(x1)

    def _ffn_forward_inplace(self: Any, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 3 and x.shape[1] > 1536:
            seq_len = x.shape[1]
            chunk = 1536
            out = torch.empty_like(x)
            for start in range(0, seq_len, chunk):
                end = min(start + chunk, seq_len)
                out[:, start:end, :].copy_(_run_ffn_slice(self, x[:, start:end, :]))
            return out
        return _run_ffn_slice(self, x)

    for module in transformer.modules():
        if (
            hasattr(module, "w1")
            and hasattr(module, "w2")
            and hasattr(module, "w3")
            and hasattr(module, "_forward_silu_gating")
        ):
            module.forward = types.MethodType(_ffn_forward_inplace, module)


def prepare_from_modules(
    *,
    text_encoder: nn.Module,
    transformer: ZImageTransformer2DModel,
    vae: AutoencoderKL,
    tokenizer_dir: str | Path,
    config: PreparationConfig,
    model_id: str = "Tongyi-MAI/Z-Image-Turbo",
    served_model_name: str = RECIPE.served_model_name,
    core_storage: Any = None,
    text_buckets: tuple[int, ...] | None = None,
    vae_spatial_compression: int = 8,
    workspace_pool: Q4WorkspacePool | None = None,
) -> PreparedModel:
    """Capture Z-Image-Turbo CUDA graphs from already-loaded Diffusers/Transformers modules."""
    params = config.parameters
    patch_stride = vae_spatial_compression * PATCH_SIZE
    resolutions = resolution_specs_from_canvas(params.resolutions.parsed(), patch_stride=patch_stride)
    max_text_tokens = params.max_text_tokens
    patch_dim = PATCH_SIZE * PATCH_SIZE * int(transformer.in_channels)
    input_vocabulary = int(text_encoder.config.vocab_size)

    encode_stage = ZImageTurboTextEncoder(text_encoder)
    text_embed_dim = encode_stage.hidden_size

    extra_resources: list[Any] = [transformer, vae]
    zero_ranges_extra: list[torch.Tensor] = []
    if params.weight_quant in ("q4_0", "q4_g128"):
        already_quantized = any(isinstance(m, (Q4Linear, Q4G128Linear)) for m in transformer.modules())
        if not already_quantized:
            torch_device = torch.device("cuda", config.device)
            if (
                params.weight_quant == "q4_0"
                and workspace_pool is None
                and q4_linear_needs_workspace(device=torch_device)
            ):
                workspace_pool = Q4WorkspacePool(torch_device, core_storage=core_storage)
            quantize_z_image_modules_to_q4(
                encode_stage=encode_stage,
                transformer=transformer,
                weight_quant=params.weight_quant,
                workspace_pool=workspace_pool,
                device=torch_device,
                quantize_embed_tokens=True,
                core_storage=core_storage,
            )
            _enable_inplace_ffn_silu_gating(transformer)
            _enable_fused_rms_norm(transformer)
            _enable_fast_z_image_attention(transformer, attention_backend=params.attention_backend)
            _enable_inplace_vae_silu(vae)
        if workspace_pool is not None:
            extra_resources.append(workspace_pool)
            zero_ranges_extra.append(workspace_pool.buffer)
    elif params.attention_backend == "sage":
        _enable_fast_z_image_attention(transformer, attention_backend="sage")

    vae_dtype = resolve_vae_dtype(params.vae_dtype)
    vae.decoder.to(dtype=vae_dtype)
    if vae.post_quant_conv is not None:
        vae.post_quant_conv.to(dtype=vae_dtype)

    def build_denoiser(patch_tokens: int, group_resolutions: tuple[tuple[int, int], ...]) -> ZImageTurboDenoiser:
        del patch_tokens
        return ZImageTurboDenoiser(
            transformer,
            width=group_resolutions[0][0],
            height=group_resolutions[0][1],
            text_seq_len=max_text_tokens,
            resolutions=group_resolutions,
            num_steps=params.steps,
            shift=params.shift,
            patch_size=PATCH_SIZE,
            vae_spatial_compression=vae_spatial_compression,
        )

    tile_latent_size = 32 if params.weight_quant in ("q4_0", "q4_g128") else None

    def build_decoder(spec: DiffusionResolutionSpec) -> ZImageTurboDecoder:
        return ZImageTurboDecoder(
            vae,
            width=spec.width,
            height=spec.height,
            patch_size=PATCH_SIZE,
            vae_spatial_compression=vae_spatial_compression,
            squeeze_batch=False,
            tile_latent_size=tile_latent_size,
            tile_latent_overlap=8,
        )

    frontend, assets = prepare_diffusion_frontend_and_assets(
        tokenizer_dir, prompt_encoder=params.prompt_encoder
    )

    return prepare_diffusion_model(
        model_id=model_id,
        served_model_name=served_model_name,
        input_vocabulary=input_vocabulary,
        max_active=config.max_active,
        max_text_tokens=max_text_tokens,
        text_embed_dim=text_embed_dim,
        patch_dim=patch_dim,
        resolutions=resolutions,
        default_steps=params.steps,
        min_steps=1,
        max_steps=params.steps,
        encode_module=encode_stage,
        denoise_builder=build_denoiser,
        decode_builder=build_decoder,
        frontend=frontend,
        assets=assets,
        device=config.device,
        prompt_dtype=config.dtype,
        text_buckets=text_buckets,
        core_storage=core_storage,
        retain_graphs=config.retain_graphs,
        headroom_bytes=config.headroom_bytes,
        extra_resources=tuple(extra_resources),
        zero_ranges_extra=tuple(zero_ranges_extra),
        rebuild_weights=declare_z_image_turbo_weights(encode_stage, transformer, vae),
    )


def load_z_image_turbo_components(
    snapshot: str | Path,
    *,
    device: torch.device | str,
    dtype: torch.dtype = torch.bfloat16,
    weight_quant: str = "bf16",
    vae_dtype: str = "bfloat16",
    attention_backend: str = DEFAULT_ATTENTION_BACKEND,
    quantize_embed_tokens: bool = True,
    core_storage: Any = None,
) -> tuple[Qwen3Model, ZImageTransformer2DModel, AutoencoderKL, Q4WorkspacePool | None]:
    """Load `text_encoder`, `transformer`, and `vae` from a raw or pre-packed Q4 snapshot."""
    snapshot_path = Path(snapshot)
    resolved_vae_dtype = resolve_vae_dtype(vae_dtype)
    q4_manifest = _load_q4_manifest(snapshot_path)

    if weight_quant in ("q4_0", "q4_g128"):
        if q4_manifest is not None:
            expected_fmt = Q4_G128_FORMAT_VERSION if weight_quant == "q4_g128" else Q4_0_FORMAT_VERSION
            if q4_manifest.get("format") != expected_fmt:
                raise ValueError(
                    f"snapshot {snapshot_path} has format {q4_manifest.get('format')!r}, "
                    f"which does not match --weight-quant {weight_quant!r} (expected {expected_fmt!r})"
                )
        workspace_pool = (
            Q4WorkspacePool(device, core_storage=core_storage)
            if (weight_quant == "q4_0" and q4_linear_needs_workspace(device=device))
            else None
        )
        text_encoder = load_z_image_text_encoder_q4_streaming(
            snapshot_path / "text_encoder",
            device=device,
            dtype=dtype,
            workspace_pool=workspace_pool,
            weight_quant=weight_quant,
            quantize_embed_tokens=quantize_embed_tokens,
            core_storage=core_storage,
        )
        transformer = load_z_image_transformer_q4_streaming(
            snapshot_path / "transformer",
            device=device,
            dtype=dtype,
            workspace_pool=workspace_pool,
            weight_quant=weight_quant,
            core_storage=core_storage,
        )
        _enable_inplace_ffn_silu_gating(transformer)
        _enable_fused_rms_norm(transformer)
        _enable_fast_z_image_attention(transformer, attention_backend=attention_backend)
        gc.collect()
        vae = load_z_image_vae_decoder_streaming(
            snapshot_path / "vae",
            device=device,
            dtype=resolved_vae_dtype,
            core_storage=core_storage,
        )
        _enable_inplace_vae_silu(vae)
        return text_encoder, transformer, vae, workspace_pool

    if q4_manifest is not None:
        fmt = q4_manifest.get("format")
        hint = "q4_g128" if fmt == Q4_G128_FORMAT_VERSION else "q4_0"
        raise ValueError(
            f"snapshot {snapshot_path} is a pre-packed Q4 checkpoint ({fmt}); "
            f"pass `--weight-quant {hint}` to load it"
        )

    text_encoder = Qwen3Model.from_pretrained(snapshot_path, subfolder="text_encoder", dtype=dtype)
    transformer = ZImageTransformer2DModel.from_pretrained(
        snapshot_path, subfolder="transformer", torch_dtype=dtype
    )
    if attention_backend == "sage":
        _enable_fast_z_image_attention(transformer, attention_backend="sage")
    vae = AutoencoderKL.from_pretrained(
        snapshot_path, subfolder="vae", torch_dtype=resolved_vae_dtype
    )
    return text_encoder, transformer, vae, None


def prepare(
    snapshot: str | Path,
    config: PreparationConfig,
    *,
    progress: Any = None,
    core_storage: Any = None,
) -> PreparedModel:
    """Load Z-Image-Turbo from `snapshot` and capture its `ENCODE`, `DENOISE`, and `DECODE` graphs."""
    del progress
    snapshot_path = Path(snapshot)
    params = config.parameters
    torch_device = torch.device("cuda", config.device)
    text_encoder, transformer, vae, workspace_pool = load_z_image_turbo_components(
        snapshot_path,
        device=torch_device,
        dtype=config.dtype,
        weight_quant=params.weight_quant,
        vae_dtype=params.vae_dtype,
        attention_backend=params.attention_backend,
        quantize_embed_tokens=True,
        core_storage=core_storage,
    )
    tokenizer_dir = snapshot_path / "tokenizer"
    if not tokenizer_dir.is_dir():
        tokenizer_dir = snapshot_path

    return prepare_from_modules(
        text_encoder=text_encoder,
        transformer=transformer,
        vae=vae,
        tokenizer_dir=tokenizer_dir,
        config=config,
        model_id="Tongyi-MAI/Z-Image-Turbo",
        core_storage=core_storage,
        workspace_pool=workspace_pool,
    )
