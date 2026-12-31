# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Preparation bootstrap for single-GPU ACE-Step v1.5 XL Turbo 48 kHz stereo audio cores."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import gc
import hashlib
import json
import math
from pathlib import Path
from typing import Any

from diffusers.models.autoencoders.autoencoder_oobleck import AutoencoderOobleck
from diffusers.models.condition_embedders.condition_embedder_ace_step import AceStepConditionEncoder
from diffusers.models.transformers.ace_step_transformer import AceStepTransformer1DModel
from ignition.components.capacity import request_capacity
from ignition.components.completion import COMPLETION_FRAMES
from ignition.preparation import contract as contract_lib
from ignition.preparation import runtime_core_pb2 as pb
from ignition.preparation.bootstrap import BasePreparationConfig
from ignition.preparation.disposable import storage_ranges
from ignition.preparation.execution import GraphSignature, OutputReadback
from ignition.preparation.model import PreparedModel
from ignition.preparation.persistent import persistent_empty
from ignition.preparation.rebuild_manifest import (
    WeightDeclaration,
    declare_module_buffers,
    declare_weights,
)
from ignition.preparation.runtime_core import (
    CUDA_GRAPH_INSTANTIATE_FLAG_USE_NODE_PRIORITY,
    capture_graph,
    instantiate_graph,
    record_export_graph,
)
from safetensors import safe_open
from tokenizers import Tokenizer
import torch
import torch.nn as nn

from hyperflare_diffusion_recipes.components.mxfp8 import (
    MXFP8Linear,
    MXFP8WorkspacePool,
    quantize_module_linears_to_mxfp8,
)
from hyperflare_diffusion_recipes.components.nv12 import zero_kv_media_server_config
from hyperflare_diffusion_recipes.components.philox import PhiloxGaussianNoise
from hyperflare_diffusion_recipes.components.preparation import (
    COMPLETION_RECORD_FIELDS,
    STATUS_FINISHED,
    STATUS_RUNNING,
    DiffusionSession,
    prepare_diffusion_frontend_and_assets,
    register_module_numeric_buffers,
    register_numeric_buffers,
    write_diffusion_completion,
)
from hyperflare_diffusion_recipes.components.state_layout import (
    DiffusionStateArena,
    DiffusionStateLayout,
)
from hyperflare_diffusion_recipes.parameters import diffusion_text_buckets
from hyperflare_diffusion_recipes.recipes.acestep_v15.model import (
    AceStepDecoder,
    AceStepDenoiser,
    AceStepEncodeStage,
    fold_oobleck_decoder_and_drop_encoder,
)
from hyperflare_diffusion_recipes.recipes.acestep_v15.recipe import (
    DEFAULT_QUANTIZATION,
    DEFAULT_SHIFT,
    MAX_LYRIC_TOKENS,
    MAX_SFT_TEXT_TOKENS,
    MAX_SHIFT,
    MAX_STEPS,
    MIN_SHIFT,
    MIN_STEPS,
    QUANTIZATION_CHOICES,
    RECIPE,
    TIMBRE_FIX_FRAMES,
    AceStepParameters,
    build_acestep_chat_template,
    max_conditioning_tokens,
)

# Classify AceStepConditionEncoder's baked VAE-encoded `silence_latent` buffer as a
# stored weight view so it serializes under `weights/` rather than `initial-state.safetensors`.
declare_module_buffers(
    "diffusers.models.condition_embedders.condition_embedder_ace_step.AceStepConditionEncoder",
    ("silence_latent",),
)

_ENCODE_INPUTS: tuple[str, ...] = (
    "request_state_rows",
    "row_slot_ids",
    "row_generations",
    "live_rows",
    "sampling_seed",
    "diffusion_step_count",
    "token_ids",
    "query_lengths",
)
_DENOISE_INPUTS: tuple[str, ...] = (
    "request_state_rows",
    "row_slot_ids",
    "row_generations",
    "live_rows",
    "sampling_seed",
    "diffusion_step_count",
    "diffusion_step_index",
    "shift",
)
_DECODE_INPUTS: tuple[str, ...] = (
    "request_state_rows",
    "row_slot_ids",
    "row_generations",
    "live_rows",
    "sampling_seed",
    "diffusion_step_count",
)

_ACESTEP_QUANTIZED_ATTN_PROJS: frozenset[str] = frozenset({"to_q", "to_k", "to_v", "to_out.0"})
_ACESTEP_QUANTIZED_MLP_PROJS: frozenset[str] = frozenset({"gate_proj", "up_proj", "down_proj"})


def is_acestep_quantized_linear_name(module_name: str) -> bool:
    """Return True when `module_name` names a DiT `AceStepTransformerBlock` attention or MLP linear."""
    parts = module_name.split(".")
    if len(parts) < 4 or parts[0] != "layers" or not parts[1].isdigit():
        return False
    branch = parts[2]
    proj = ".".join(parts[3:])
    if branch in ("self_attn", "cross_attn"):
        return proj in _ACESTEP_QUANTIZED_ATTN_PROJS
    if branch == "mlp":
        return proj in _ACESTEP_QUANTIZED_MLP_PROJS
    return False


def declare_acestep_weights(
    text_encoder: nn.Module,
    condition_encoder: nn.Module,
    transformer: nn.Module,
    vae: nn.Module,
) -> WeightDeclaration:
    """Declare semantic prepared-weight groups for Qwen3 text encoder, condition encoder, DiT, and Oobleck decoder."""
    roots: dict[str, object] = {
        "text_encoder": text_encoder,
        "condition_encoder": condition_encoder,
        "dit": transformer,
        "vae": vae,
    }
    components: dict[str, str] = {
        "text_encoder.embed_tokens": "text_encoder",
        "text_encoder.norm": "text_encoder",
        "condition_encoder": "condition_encoder",
        "dit.scale_shift_table": "transformer",
        "dit.proj_in_conv": "transformer",
        "dit.time_embed": "transformer",
        "dit.time_embed_r": "transformer",
        "dit.condition_embedder": "transformer",
        "dit.norm_out": "transformer",
        "dit.proj_out_conv": "transformer",
        "vae.decoder": "vae",
    }
    return declare_weights(roots, components=components, layers=("layers",))


def extract_acestep_tokenizer_metadata(
    tokenizer_dir: str | Path,
    *,
    vocab_size: int | None = None,
) -> tuple[int, tuple[int, ...], tuple[int, ...]]:
    """Extract `(sep_token_id, post_eos_token_ids, empty_lyric_token_ids)` from `tokenizer.json`."""
    tok_path = Path(tokenizer_dir)
    tokenizer = Tokenizer.from_file(str(tok_path / "tokenizer.json"))

    sep_ids = tokenizer.encode("<|im_end|>", add_special_tokens=False).ids
    if len(sep_ids) != 1:
        raise ValueError(f"tokenizer `<|im_end|>` must encode to one token ID in {tok_path}, got {sep_ids!r}")
    sep_token_id = int(sep_ids[0])
    if vocab_size is not None and not 0 <= sep_token_id < vocab_size:
        raise ValueError(f"`<|im_end|>` token ID {sep_token_id} outside vocab_size={vocab_size}")

    probe_raw = tokenizer.encode("a", add_special_tokens=False).ids
    probe_special = tokenizer.encode("a", add_special_tokens=True).ids
    if len(probe_special) >= len(probe_raw) and probe_special[: len(probe_raw)] == probe_raw:
        post_eos_ids = tuple(int(t) for t in probe_special[len(probe_raw) :])
    else:
        post_eos_ids = ()
    for tid in post_eos_ids:
        if vocab_size is not None and not 0 <= tid < vocab_size:
            raise ValueError(f"post_processor token ID {tid} outside vocab_size={vocab_size}")

    empty_lyric_raw = tokenizer.encode(
        "# Languages\nen\n\n# Lyric\n<|endoftext|>",
        add_special_tokens=False,
    ).ids
    empty_lyric_ids = tuple(int(t) for t in empty_lyric_raw) + post_eos_ids
    if not empty_lyric_ids:
        raise ValueError(f"ACE-Step empty-lyrics template encoded to empty sequence in {tok_path}")
    return sep_token_id, post_eos_ids, empty_lyric_ids


def _materialize_tensor(
    src: torch.Tensor,
    *,
    device: torch.device,
    dtype: torch.dtype,
    core_storage: Any,
) -> torch.Tensor:
    contiguous = src.detach().to(dtype=dtype).contiguous()
    if core_storage is not None and device.type == "cuda":
        dst = persistent_empty(contiguous.shape, dtype, device)
        dst.copy_(contiguous)
        return dst
    return contiguous.to(device=device)


def _move_module_persistent(
    module: nn.Module,
    *,
    device: torch.device,
    core_storage: Any,
    skip_resident: bool = False,
) -> None:
    """Materialize every parameter and buffer of `module` onto `device` (in persistent storage when exporting)."""
    for sub in module.modules():
        for name, param in list(sub._parameters.items()):
            if param is None:
                continue
            if skip_resident and param.device == device:
                continue
            dst = _materialize_tensor(param.data, device=device, dtype=param.dtype, core_storage=core_storage)
            sub._parameters[name] = nn.Parameter(dst, requires_grad=False)
        for name, buf in list(sub._buffers.items()):
            if buf is None:
                continue
            if skip_resident and buf.device == device:
                continue
            sub._buffers[name] = _materialize_tensor(
                buf.data, device=device, dtype=buf.dtype, core_storage=core_storage
            )


def _discover_safetensors_shards(component_dir: Path) -> list[Path]:
    index_path = component_dir / "diffusion_pytorch_model.safetensors.index.json"
    if index_path.is_file():
        index_data = json.loads(index_path.read_text(encoding="utf-8"))
        shard_names = sorted(set(index_data.get("weight_map", {}).values()))
        if not shard_names:
            raise FileNotFoundError(f"safetensors index {index_path} lists no weight shards")
        shards = [component_dir / name for name in shard_names]
        missing = [str(p) for p in shards if not p.is_file()]
        if missing:
            raise FileNotFoundError(f"missing transformer safetensors shard(s): {missing}")
        return shards
    single = component_dir / "diffusion_pytorch_model.safetensors"
    if single.is_file():
        return [single]
    discovered = sorted(component_dir.glob("*.safetensors"))
    if not discovered:
        raise FileNotFoundError(f"no .safetensors files found in {component_dir}")
    return discovered


def _workspace_initial_bytes(
    *,
    hidden_size: int,
    intermediate_size: int,
    num_attention_heads: int,
    head_dim: int,
    max_tokens: int,
) -> int:
    max_k = max(int(hidden_size), int(intermediate_size), int(num_attention_heads) * int(head_dim))
    return max(16 << 20, int(max_tokens) * max_k * 4)


def load_acestep_transformer_streaming(
    transformer_dir: str | Path,
    *,
    device: torch.device | str,
    dtype: torch.dtype = torch.bfloat16,
    quantization: str = DEFAULT_QUANTIZATION,
    workspace_pool: MXFP8WorkspacePool | None = None,
    core_storage: Any = None,
) -> AceStepTransformer1DModel:
    """Stream `AceStepTransformer1DModel` shards directly into single-GPU BF16 or MXFP8 storage.

    Builds the DiT on `meta` and streams safetensors tensors one at a time so
    online MXFP8 quantization never retains duplicate full-precision BF16 copies.
    """
    if quantization not in QUANTIZATION_CHOICES:
        raise ValueError(f"unsupported quantization {quantization!r}; expected one of {QUANTIZATION_CHOICES}")
    if quantization == "mxfp8" and workspace_pool is None:
        raise ValueError("load_acestep_transformer_streaming requires workspace_pool when quantization='mxfp8'")

    directory = Path(transformer_dir)
    config_path = directory / "config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"missing ACE-Step transformer config: {config_path}")
    raw_config = json.loads(config_path.read_text(encoding="utf-8"))

    torch_device = torch.device(device)
    with torch.device("meta"):
        transformer = AceStepTransformer1DModel.from_config(raw_config)

    shards = _discover_safetensors_shards(directory)
    pending_biases: dict[str, torch.Tensor] = {}

    for shard_path in shards:
        with safe_open(str(shard_path), framework="pt", device="cpu") as reader:
            for key in reader.keys():
                module_path, attr_name = key.rsplit(".", 1) if "." in key else ("", key)
                if quantization == "mxfp8" and is_acestep_quantized_linear_name(module_path):
                    parent_path, _, linear_attr = module_path.rpartition(".")
                    parent_mod = transformer.get_submodule(parent_path) if parent_path else transformer
                    target_mod = getattr(parent_mod, linear_attr)
                    if (
                        isinstance(target_mod, nn.Linear)
                        and target_mod.in_features % 128 == 0
                        and target_mod.out_features % 128 == 0
                    ):
                        cpu_tensor = reader.get_tensor(key)
                        if attr_name == "weight":
                            if tuple(cpu_tensor.shape) != tuple(target_mod.weight.shape):
                                raise RuntimeError(
                                    f"shape mismatch for {key!r}: checkpoint has {tuple(cpu_tensor.shape)}, "
                                    f"model expects {tuple(target_mod.weight.shape)}"
                                )
                            quantized = MXFP8Linear.from_bf16_tensor(
                                cpu_tensor,
                                bias=None,
                                workspace_pool=workspace_pool,
                                core_storage=core_storage,
                            )
                            del cpu_tensor
                            deferred_bias = pending_biases.pop(module_path, None)
                            if deferred_bias is not None:
                                quantized.bias = nn.Parameter(deferred_bias, requires_grad=False)
                            setattr(parent_mod, linear_attr, quantized)
                            continue
                        if attr_name == "bias":
                            bias_tensor = _materialize_tensor(
                                cpu_tensor,
                                device=torch_device,
                                dtype=torch.bfloat16,
                                core_storage=core_storage,
                            )
                            del cpu_tensor
                            pending_biases[module_path] = bias_tensor
                            continue
                    elif isinstance(target_mod, MXFP8Linear) and attr_name == "bias":
                        cpu_tensor = reader.get_tensor(key)
                        bias_tensor = _materialize_tensor(
                            cpu_tensor,
                            device=torch_device,
                            dtype=torch.bfloat16,
                            core_storage=core_storage,
                        )
                        del cpu_tensor
                        target_mod.bias = nn.Parameter(bias_tensor, requires_grad=False)
                        continue

                owner = transformer.get_submodule(module_path) if module_path else transformer
                existing = owner._parameters.get(attr_name)
                if existing is None:
                    raise KeyError(f"unexpected checkpoint parameter {key!r} not present on AceStepTransformer1DModel")
                cpu_tensor = reader.get_tensor(key)
                if tuple(cpu_tensor.shape) != tuple(existing.shape):
                    raise RuntimeError(
                        f"shape mismatch for {key!r}: checkpoint has {tuple(cpu_tensor.shape)}, "
                        f"model expects {tuple(existing.shape)}"
                    )
                materialized = _materialize_tensor(
                    cpu_tensor,
                    device=torch_device,
                    dtype=dtype,
                    core_storage=core_storage,
                )
                del cpu_tensor
                owner._parameters[attr_name] = nn.Parameter(materialized, requires_grad=False)

    if pending_biases:
        raise RuntimeError(f"quantized linear bias keys arrived without matching weights: {sorted(pending_biases)}")

    meta_params = [name for name, p in transformer.named_parameters() if p.is_meta]
    meta_buffers = [name for name, b in transformer.named_buffers() if b.is_meta]
    if meta_params or meta_buffers:
        raise RuntimeError(
            f"unmaterialized meta tensors remain on AceStepTransformer1DModel: "
            f"params={meta_params}, buffers={meta_buffers}"
        )
    transformer.eval()
    return transformer


@dataclass(frozen=True)
class AceStepDurationSpec:
    """Prepared audio output duration variant and its latent/PCM geometry."""

    duration_s: int
    latent_frames: int
    patch_tokens: int
    audio_samples: int
    sample_rate: int
    audio_channels: int

    @property
    def label(self) -> str:
        return f"{self.duration_s}s"

    @property
    def output_buffer_name(self) -> str:
        return f"audio_output_{self.duration_s}s"


@dataclass(frozen=True)
class AceStepExecutionBuffers:
    """Contiguous CUDA execution buffers bound into `PreparedModel` for ACE-Step v1.5."""

    frame_index: torch.Tensor
    submission_sequence: torch.Tensor
    completion_records: torch.Tensor
    request_state_rows: torch.Tensor
    row_slot_ids: torch.Tensor
    row_generations: torch.Tensor
    live_rows: torch.Tensor
    sampling_seed: torch.Tensor
    diffusion_step_count: torch.Tensor
    diffusion_step_index: torch.Tensor
    shift: torch.Tensor
    token_ids: torch.Tensor
    query_lengths: torch.Tensor
    arena: DiffusionStateArena
    audio_outputs: Mapping[str, torch.Tensor]

    @classmethod
    def allocate(
        cls,
        *,
        max_active: int,
        max_text_tokens: int,
        layout: DiffusionStateLayout,
        durations: Sequence[AceStepDurationSpec],
        device: torch.device,
        core_storage: Any = None,
    ) -> AceStepExecutionBuffers:
        slots = request_capacity(max_active)
        state_rows = 1 + slots
        arena = DiffusionStateArena.allocate(
            layout,
            state_rows,
            device,
            storage=core_storage,
            backed_slots=state_rows,
        )

        def zeros(shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
            return torch.zeros(shape, dtype=dtype, device=device)

        audio_outputs = {
            spec.output_buffer_name: zeros((1, spec.audio_channels, spec.audio_samples), torch.float32)
            for spec in durations
        }
        return cls(
            frame_index=zeros((1,), torch.int32),
            submission_sequence=zeros((1,), torch.int64),
            completion_records=zeros((COMPLETION_FRAMES, slots, COMPLETION_RECORD_FIELDS), torch.int64),
            request_state_rows=zeros((slots, 1), torch.int32),
            row_slot_ids=torch.full((slots,), -1, dtype=torch.int32, device=device),
            row_generations=zeros((slots,), torch.int64),
            live_rows=zeros((1,), torch.int32),
            sampling_seed=zeros((slots,), torch.int64),
            diffusion_step_count=zeros((slots,), torch.int32),
            diffusion_step_index=zeros((slots,), torch.int32),
            shift=torch.full((slots,), DEFAULT_SHIFT, dtype=torch.float32, device=device),
            token_ids=zeros((max_text_tokens,), torch.int32),
            query_lengths=zeros((slots,), torch.int32),
            arena=arena,
            audio_outputs=audio_outputs,
        )

    @property
    def slots(self) -> int:
        return int(self.completion_records.shape[1])

    def as_buffer_dict(self) -> dict[str, torch.Tensor]:
        result: dict[str, torch.Tensor] = {
            "frame_index": self.frame_index,
            "submission_sequence": self.submission_sequence,
            "completion_records": self.completion_records,
            "request_state_rows": self.request_state_rows,
            "row_slot_ids": self.row_slot_ids,
            "row_generations": self.row_generations,
            "live_rows": self.live_rows,
            "sampling_seed": self.sampling_seed,
            "diffusion_step_count": self.diffusion_step_count,
            "diffusion_step_index": self.diffusion_step_index,
            "shift": self.shift,
            "token_ids": self.token_ids,
            "query_lengths": self.query_lengths,
            "state_pool": self.arena.backing,
            "memory_capacity": self.arena.memory_capacity,
        }
        result.update(self.audio_outputs)
        return result

    def zero_ranges(self) -> tuple[tuple[int, int], ...]:
        zero_tensors = [
            self.frame_index,
            self.submission_sequence,
            self.completion_records,
            self.request_state_rows,
            self.row_slot_ids,
            self.row_generations,
            self.live_rows,
            self.sampling_seed,
            self.diffusion_step_count,
            self.diffusion_step_index,
            self.shift,
            self.token_ids,
            self.query_lengths,
            *self.audio_outputs.values(),
        ]
        return storage_ranges(zero_tensors)


def _resolve_active_rows(
    buffers: AceStepExecutionBuffers,
    *,
    row_indices: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return `(state_rows, safe_state_rows, active_bool, active_i32)` on device."""
    slots = buffers.slots
    slot_ids = buffers.row_slot_ids[:1].to(torch.long)
    safe_slots = slot_ids.clamp(0, slots - 1)
    state_rows = buffers.request_state_rows.index_select(0, safe_slots).squeeze(1).to(torch.long)
    live = buffers.live_rows[0].to(torch.long)
    limit = buffers.arena.memory_capacity[0].to(torch.long)
    active = (
        (row_indices < live)
        & (slot_ids >= 0)
        & (slot_ids < slots)
        & (state_rows > 0)
        & (state_rows < limit)
    )
    safe_state_rows = torch.where(active, state_rows, torch.zeros_like(state_rows))
    return state_rows, safe_state_rows, active, active.to(torch.int32)


class _AceStepEncodeForward(nn.Module):
    """CUDA-graph-capturable `DIFFUSION_ENCODE` callable for one prompt token bucket."""

    def __init__(
        self,
        encoder: AceStepEncodeStage,
        buffers: AceStepExecutionBuffers,
        *,
        token_capacity: int,
        prompt_dtype: torch.dtype,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.exec_buffers = buffers
        self.token_capacity = int(token_capacity)
        self.prompt_dtype = prompt_dtype

        device = buffers.frame_index.device
        self.register_buffer("row_indices", torch.arange(1, dtype=torch.int64, device=device), persistent=False)
        self.register_buffer(
            "slot_indices", torch.arange(buffers.slots, dtype=torch.int64, device=device), persistent=False
        )
        self.register_buffer("zero_generated", torch.zeros((1,), dtype=torch.int64, device=device), persistent=False)
        self.register_buffer(
            "token_positions", torch.arange(self.token_capacity, dtype=torch.int32, device=device), persistent=False
        )

    def forward(self) -> None:
        b = self.exec_buffers
        state_rows, _, _, active_i32 = _resolve_active_rows(b, row_indices=self.row_indices)
        query_len = b.query_lengths[:1].clamp(1, self.token_capacity).to(torch.int32)
        raw_ids = b.token_ids[: self.token_capacity].to(torch.int64)
        clean_ids = torch.where(self.token_positions < query_len, raw_ids, 0)

        cond_embeds, cond_len = self.encoder(clean_ids, query_len)
        cond_embeds = cond_embeds.to(dtype=self.prompt_dtype).contiguous()

        seed = b.sampling_seed[:1].reshape(1, 1).to(torch.int64)
        zero_step = torch.zeros((1, 1), dtype=torch.int32, device=cond_embeds.device)

        b.arena.scatter_region("prompt_embeds", cond_embeds, state_rows, active_i32, allow_zero=False)
        b.arena.scatter_region("text_length", cond_len, state_rows, active_i32, allow_zero=False)
        b.arena.scatter_region("step_index", zero_step, state_rows, active_i32, allow_zero=False)
        b.arena.scatter_region("seed", seed, state_rows, active_i32, allow_zero=False)

        write_diffusion_completion(
            completion_records=b.completion_records,
            frame_index=b.frame_index,
            submission_sequence=b.submission_sequence,
            row_slot_ids=b.row_slot_ids,
            row_generations=b.row_generations,
            live_rows=b.live_rows,
            consumed_tokens=b.query_lengths[:1],
            generated_tokens=self.zero_generated,
            status_value=STATUS_RUNNING,
            batch_capacity=1,
            row_indices=self.row_indices,
            slot_indices=self.slot_indices,
        )


class _AceStepDenoiseForward(nn.Module):
    """CUDA-graph-capturable `DIFFUSION_DENOISE` callable for one audio duration profile."""

    def __init__(
        self,
        denoiser: AceStepDenoiser,
        buffers: AceStepExecutionBuffers,
        *,
        latent_frames: int,
        acoustic_dim: int,
        prompt_dtype: torch.dtype,
    ) -> None:
        super().__init__()
        self.denoiser = denoiser
        self.exec_buffers = buffers
        self.latent_frames = int(latent_frames)
        self.acoustic_dim = int(acoustic_dim)
        self.prompt_shape = buffers.arena.layout.region("prompt_embeds").shape
        self.prompt_dtype = prompt_dtype

        device = buffers.frame_index.device
        self.noise = PhiloxGaussianNoise(
            (1, self.latent_frames, self.acoustic_dim), dtype=torch.float32
        ).to(device)
        self.register_buffer("row_indices", torch.arange(1, dtype=torch.int64, device=device), persistent=False)
        self.register_buffer(
            "slot_indices", torch.arange(buffers.slots, dtype=torch.int64, device=device), persistent=False
        )

    def forward(self) -> None:
        b = self.exec_buffers
        device = b.frame_index.device
        state_rows, safe_state_rows, _, active_i32 = _resolve_active_rows(b, row_indices=self.row_indices)

        prompt_embeds = torch.empty((1, *self.prompt_shape), dtype=self.prompt_dtype, device=device)
        cond_len = torch.empty((1, 1), dtype=torch.int32, device=device)
        stored_latents = torch.empty(
            (1, self.latent_frames, self.acoustic_dim), dtype=torch.float32, device=device
        )
        b.arena.gather_region("prompt_embeds", safe_state_rows, prompt_embeds)
        b.arena.gather_region("text_length", safe_state_rows, cond_len)
        b.arena.gather_region("latents", safe_state_rows, stored_latents)

        step_index = b.diffusion_step_index[:1]
        total_steps = b.diffusion_step_count[:1]
        shift = b.shift[:1]
        seed = b.sampling_seed[:1]

        initial_noise = self.noise(seed)
        current_latents = torch.where((step_index == 0).view(1, 1, 1), initial_noise, stored_latents)
        next_latents = self.denoiser(
            current_latents,
            prompt_embeds,
            cond_len.reshape(1),
            step_index,
            total_steps,
            shift,
        )

        next_step = (step_index + 1).reshape(1, 1).to(torch.int32)
        b.arena.scatter_region("latents", next_latents, state_rows, active_i32, allow_zero=False)
        b.arena.scatter_region("step_index", next_step, state_rows, active_i32, allow_zero=False)

        progress_steps = next_step.reshape(1).to(torch.int64)
        write_diffusion_completion(
            completion_records=b.completion_records,
            frame_index=b.frame_index,
            submission_sequence=b.submission_sequence,
            row_slot_ids=b.row_slot_ids,
            row_generations=b.row_generations,
            live_rows=b.live_rows,
            consumed_tokens=progress_steps,
            generated_tokens=progress_steps,
            status_value=STATUS_RUNNING,
            batch_capacity=1,
            row_indices=self.row_indices,
            slot_indices=self.slot_indices,
        )


class _AceStepDecodeForward(nn.Module):
    """CUDA-graph-capturable `DIFFUSION_DECODE` callable writing `float32[1, 2, duration_s * 48_000]`."""

    def __init__(
        self,
        decoder: AceStepDecoder,
        buffers: AceStepExecutionBuffers,
        *,
        spec: AceStepDurationSpec,
        acoustic_dim: int,
    ) -> None:
        super().__init__()
        self.decoder = decoder
        self.exec_buffers = buffers
        self.spec = spec
        self.acoustic_dim = int(acoustic_dim)
        self.audio_output = buffers.audio_outputs[spec.output_buffer_name]

        device = buffers.frame_index.device
        self.register_buffer("row_indices", torch.arange(1, dtype=torch.int64, device=device), persistent=False)
        self.register_buffer(
            "slot_indices", torch.arange(buffers.slots, dtype=torch.int64, device=device), persistent=False
        )

    def forward(self) -> None:
        b = self.exec_buffers
        device = b.frame_index.device
        _, safe_state_rows, active_bool, _ = _resolve_active_rows(b, row_indices=self.row_indices)

        latents = torch.empty(
            (1, self.spec.latent_frames, self.acoustic_dim), dtype=torch.float32, device=device
        )
        b.arena.gather_region("latents", safe_state_rows, latents)
        decoded = self.decoder(latents)
        self.audio_output.copy_(torch.where(active_bool.view(1, 1, 1), decoded, self.audio_output))

        step_count = b.diffusion_step_count[:1].to(torch.int64)
        write_diffusion_completion(
            completion_records=b.completion_records,
            frame_index=b.frame_index,
            submission_sequence=b.submission_sequence,
            row_slot_ids=b.row_slot_ids,
            row_generations=b.row_generations,
            live_rows=b.live_rows,
            consumed_tokens=step_count,
            generated_tokens=step_count,
            status_value=STATUS_FINISHED,
            batch_capacity=1,
            row_indices=self.row_indices,
            slot_indices=self.slot_indices,
        )


def _seed_buffers_for_capture(
    buffers: AceStepExecutionBuffers,
    *,
    token_capacity: int,
    steps: int,
    sep_token_id: int,
) -> None:
    """Populate valid slot 0 -> state row 1 inputs before warmup and CUDA graph capture."""
    buffers.frame_index.fill_(0)
    buffers.submission_sequence.fill_(1)
    buffers.live_rows.fill_(1)
    buffers.row_slot_ids.fill_(-1)
    buffers.row_slot_ids[0] = 0
    buffers.row_generations.fill_(0)
    buffers.row_generations[0] = 1
    buffers.request_state_rows.fill_(0)
    buffers.request_state_rows[0, 0] = 1
    buffers.sampling_seed.fill_(0)
    buffers.sampling_seed[0] = 42
    buffers.diffusion_step_count.fill_(steps)
    buffers.diffusion_step_index.fill_(0)
    buffers.shift.fill_(DEFAULT_SHIFT)
    buffers.token_ids.fill_(1)
    sample_len = min(16, token_capacity)
    if sample_len >= 4:
        buffers.token_ids[sample_len // 2] = int(sep_token_id)
    buffers.query_lengths.fill_(sample_len)


def _acestep_identity(
    *,
    model_id: str,
    durations: Sequence[AceStepDurationSpec],
    text_buckets: Sequence[int],
    default_steps: int,
    max_cond_tokens: int,
    quantization: str,
) -> str:
    payload = json.dumps(
        {
            "model_id": model_id,
            "durations": [[d.duration_s, d.patch_tokens, d.audio_samples, d.sample_rate] for d in durations],
            "text_buckets": [int(t) for t in text_buckets],
            "default_steps": int(default_steps),
            "max_cond_tokens": int(max_cond_tokens),
            "quantization": quantization,
            "contract": "acestep-v15-xl-turbo.v1",
        },
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class PreparationConfig(BasePreparationConfig):
    """Preparation settings for single-GPU ACE-Step v1.5 XL Turbo graph capture."""

    parameters: AceStepParameters = field(default_factory=lambda: RECIPE.parameters)
    device: int = 0
    dtype: torch.dtype = torch.bfloat16

    def __post_init__(self) -> None:
        if not isinstance(self.parameters, AceStepParameters):
            raise TypeError("ACE-Step v1.5 PreparationConfig requires AceStepParameters")


@torch.no_grad()
def prepare_from_modules(
    *,
    text_encoder: nn.Module,
    condition_encoder: AceStepConditionEncoder,
    transformer: AceStepTransformer1DModel,
    vae: AutoencoderOobleck,
    tokenizer_dir: str | Path,
    config: PreparationConfig,
    model_id: str = "ACE-Music/acestep-v15-xl-turbo-diffusers",
    served_model_name: str = RECIPE.served_model_name,
    core_storage: Any = None,
    text_buckets: Sequence[int] | None = None,
    workspace_pool: MXFP8WorkspacePool | None = None,
    chat_template_override: str | None = None,
    timbre_fix_frames: int = TIMBRE_FIX_FRAMES,
    max_sft_text_tokens: int = MAX_SFT_TEXT_TOKENS,
    max_lyric_tokens: int = MAX_LYRIC_TOKENS,
) -> PreparedModel:
    """Capture ACE-Step v1.5 `ENCODE`, `DENOISE`, and `DECODE` CUDA graphs from loaded modules."""
    params = config.parameters
    torch_device = torch.device("cuda", config.device)
    torch.cuda.set_device(torch_device)

    durations_sec = params.parsed_durations()
    sample_rate = int(vae.config.sampling_rate)
    audio_channels = int(vae.config.audio_channels)
    hop_length = int(math.prod(vae.config.downsampling_ratios))
    if sample_rate % hop_length != 0:
        raise ValueError(f"VAE sampling_rate ({sample_rate}) must be divisible by hop_length ({hop_length})")
    latents_per_second = sample_rate // hop_length
    patch_size = int(transformer.config.patch_size)
    acoustic_dim = int(transformer.config.audio_acoustic_hidden_dim)
    if int(vae.config.decoder_input_channels) != acoustic_dim:
        raise ValueError(
            f"VAE decoder_input_channels ({vae.config.decoder_input_channels}) must match "
            f"transformer audio_acoustic_hidden_dim ({acoustic_dim})"
        )

    duration_specs: list[AceStepDurationSpec] = []
    for sec in durations_sec:
        latent_frames = sec * latents_per_second
        if latent_frames % patch_size != 0:
            raise ValueError(
                f"duration {sec}s produces {latent_frames} latent frames, not divisible by patch_size={patch_size}"
            )
        duration_specs.append(
            AceStepDurationSpec(
                duration_s=sec,
                latent_frames=latent_frames,
                patch_tokens=latent_frames // patch_size,
                audio_samples=sec * sample_rate,
                sample_rate=sample_rate,
                audio_channels=audio_channels,
            )
        )

    max_text_tokens = params.max_text_tokens
    resolved_buckets = (
        diffusion_text_buckets(max_text_tokens)
        if text_buckets is None
        else tuple(sorted(set(int(b) for b in text_buckets)))
    )
    if not resolved_buckets or resolved_buckets[-1] > max_text_tokens:
        raise ValueError("text_buckets must be nonempty and bounded by max_text_tokens")

    input_vocabulary = int(text_encoder.config.vocab_size)
    sep_token_id, post_eos_ids, empty_lyric_ids = extract_acestep_tokenizer_metadata(
        tokenizer_dir, vocab_size=input_vocabulary
    )
    max_cond_tokens = max_conditioning_tokens(max_text_tokens)
    cond_hidden_size = int(condition_encoder.config.hidden_size)
    max_latent_frames = max(spec.latent_frames for spec in duration_specs)

    # Fold Oobleck weight_norm and drop unused VAE encoder before GPU materialization (Principle 8).
    fold_oobleck_decoder_and_drop_encoder(vae)

    text_encoder.eval()
    condition_encoder.eval()
    transformer.eval()
    vae.eval()

    _move_module_persistent(text_encoder, device=torch_device, core_storage=core_storage, skip_resident=True)
    _move_module_persistent(condition_encoder, device=torch_device, core_storage=core_storage, skip_resident=True)
    _move_module_persistent(vae, device=torch_device, core_storage=core_storage, skip_resident=True)

    extra_zero_tensors: list[torch.Tensor] = []
    extra_resources: list[Any] = [text_encoder, condition_encoder, transformer, vae]

    if params.quantization == "mxfp8":
        if workspace_pool is None:
            max_patch_tokens = max(spec.patch_tokens for spec in duration_specs)
            workspace_pool = MXFP8WorkspacePool(
                torch_device,
                initial_bytes=_workspace_initial_bytes(
                    hidden_size=int(transformer.config.hidden_size),
                    intermediate_size=int(transformer.config.intermediate_size),
                    num_attention_heads=int(transformer.config.num_attention_heads),
                    head_dim=int(transformer.config.head_dim),
                    max_tokens=max(max_patch_tokens, max_cond_tokens),
                ),
                core_storage=core_storage,
            )
        quantize_module_linears_to_mxfp8(
            transformer,
            workspace_pool=workspace_pool,
            predicate=lambda name, lin: (
                is_acestep_quantized_linear_name(name)
                and lin.in_features % 128 == 0
                and lin.out_features % 128 == 0
            ),
            core_storage=core_storage,
        )
        _move_module_persistent(transformer, device=torch_device, core_storage=core_storage, skip_resident=True)
        extra_resources.append(workspace_pool)
    else:
        _move_module_persistent(transformer, device=torch_device, core_storage=core_storage, skip_resident=True)

    layout = DiffusionStateLayout.from_diffusion_specs(
        prompt_shape=(max_cond_tokens, cond_hidden_size),
        latent_shape=(max_latent_frames, acoustic_dim),
        prompt_dtype=config.dtype,
        latent_dtype=torch.float32,
    )
    buffers = AceStepExecutionBuffers.allocate(
        max_active=config.max_active,
        max_text_tokens=max_text_tokens,
        layout=layout,
        durations=duration_specs,
        device=torch_device,
        core_storage=core_storage,
    )

    encode_stage = AceStepEncodeStage(
        text_encoder,
        condition_encoder,
        sep_token_id=sep_token_id,
        max_cond_tokens=max_cond_tokens,
        post_eos_token_ids=post_eos_ids,
        empty_lyric_token_ids=empty_lyric_ids,
        max_sft_text_tokens=max_sft_text_tokens,
        max_lyric_tokens=max_lyric_tokens,
        timbre_fix_frames=timbre_fix_frames,
    ).to(torch_device).eval()

    denoise_modules: dict[int, AceStepDenoiser] = {
        spec.patch_tokens: AceStepDenoiser(
            transformer,
            condition_encoder,
            latent_frames=spec.latent_frames,
            max_cond_tokens=max_cond_tokens,
        ).to(torch_device).eval()
        for spec in duration_specs
    }
    decode_modules: dict[str, AceStepDecoder] = {
        spec.label: AceStepDecoder(
            vae,
            duration_s=spec.duration_s,
        ).to(torch_device).eval()
        for spec in duration_specs
    }

    forwards: dict[str, nn.Module] = {}
    signatures: dict[str, GraphSignature] = {}
    graph_outputs: dict[str, list[dict[str, Any]]] = {}

    for bucket in resolved_buckets:
        name = f"encode_b1_t{bucket}"
        forwards[name] = _AceStepEncodeForward(
            encode_stage,
            buffers,
            token_capacity=bucket,
            prompt_dtype=config.dtype,
        )
        signatures[name] = GraphSignature(
            kind="diffusion_encode",
            batch_capacity=1,
            token_capacity=bucket,
            inputs=_ENCODE_INPUTS,
        )

    for spec in duration_specs:
        den_name = f"denoise_b1_p{spec.patch_tokens}"
        forwards[den_name] = _AceStepDenoiseForward(
            denoise_modules[spec.patch_tokens],
            buffers,
            latent_frames=spec.latent_frames,
            acoustic_dim=acoustic_dim,
            prompt_dtype=config.dtype,
        )
        signatures[den_name] = GraphSignature(
            kind="diffusion_denoise",
            batch_capacity=1,
            token_capacity=spec.patch_tokens,
            inputs=_DENOISE_INPUTS,
        )

    for index, spec in enumerate(duration_specs):
        dec_name = f"decode_b1_{spec.label}"
        forwards[dec_name] = _AceStepDecodeForward(
            decode_modules[spec.label],
            buffers,
            spec=spec,
            acoustic_dim=acoustic_dim,
        )
        signatures[dec_name] = GraphSignature(
            kind="diffusion_decode",
            batch_capacity=1,
            token_capacity=spec.patch_tokens,
            inputs=_DECODE_INPUTS,
            output_bindings=(OutputReadback(buffer_name=spec.output_buffer_name, rank_zero_only=True),),
        )
        graph_outputs[dec_name] = [
            contract_lib.output_binding(
                spec.output_buffer_name,
                pb.AUDIO_PCM_F32,
                rate_hz=spec.sample_rate,
                default_variant=(index == 0),
            )
        ]

    # Warm up all MXFP8 GEMM shapes before finalizing numeric buffer registration so any
    # workspace expansion happens prior to capture.
    stream = torch.cuda.Stream(device=torch_device)
    for name, forward_mod in forwards.items():
        sig = signatures[name]
        sample_tok = sig.token_capacity if sig.kind == "diffusion_encode" else resolved_buckets[0]
        _seed_buffers_for_capture(
            buffers,
            token_capacity=sample_tok,
            steps=params.steps,
            sep_token_id=sep_token_id,
        )
        with torch.cuda.stream(stream):
            forward_mod()
            forward_mod()
        stream.synchronize()

    if workspace_pool is not None:
        extra_zero_tensors.append(workspace_pool.buffer)

    buffer_dict = buffers.as_buffer_dict()
    register_numeric_buffers(
        [*buffer_dict.values(), buffers.arena.memory_capacity, *extra_zero_tensors],
        core_storage=core_storage,
    )
    register_module_numeric_buffers(
        [
            text_encoder,
            condition_encoder,
            transformer,
            vae,
            encode_stage,
            *denoise_modules.values(),
            *decode_modules.values(),
            *forwards.values(),
        ],
        core_storage=core_storage,
    )

    graph_pool = torch.cuda.graph_pool_handle() if core_storage is None else core_storage.graph_pool.id
    graphs: dict[str, torch.cuda.CUDAGraph] = {}

    for name, forward_mod in forwards.items():
        sig = signatures[name]
        sample_tok = sig.token_capacity if sig.kind == "diffusion_encode" else resolved_buckets[0]
        _seed_buffers_for_capture(
            buffers,
            token_capacity=sample_tok,
            steps=params.steps,
            sep_token_id=sep_token_id,
        )
        with torch.cuda.stream(stream):
            forward_mod()
        stream.synchronize()

        graph = capture_graph(retain_graphs=config.retain_graphs)
        with torch.cuda.graph(graph, pool=graph_pool, stream=stream):
            forward_mod()

        if core_storage is not None:
            has_metadata = getattr(graph, "_flare_graph_metadata", None) is not None
            inst_flags = (
                None
                if (has_metadata or not config.retain_graphs)
                else CUDA_GRAPH_INSTANTIATE_FLAG_USE_NODE_PRIORITY
            )
            graph = record_export_graph(
                graph,
                core_storage,
                owners=(forward_mod,),
                instantiation_flags=inst_flags,
            )
        elif config.retain_graphs:
            instantiate_graph(graph)
        graphs[name] = graph

    # Reset mutable execution buffers to clean startup state after warmup and capture.
    buffers.arena.backing.zero_()
    buffers.completion_records.zero_()
    buffers.shift.fill_(DEFAULT_SHIFT)
    for audio_buf in buffers.audio_outputs.values():
        audio_buf.zero_()
    if workspace_pool is not None:
        workspace_pool.buffer.zero_()
    torch.cuda.synchronize(torch_device)

    resolved_template = (
        build_acestep_chat_template(duration_specs[0].duration_s)
        if chat_template_override is None
        else chat_template_override
    )
    frontend, assets = prepare_diffusion_frontend_and_assets(
        tokenizer_dir,
        prompt_encoder=params.prompt_encoder,
        chat_template_override=resolved_template,
    )

    shift_param = contract_lib.core_parameter(
        "shift",
        DEFAULT_SHIFT,
        minimum=MIN_SHIFT,
        maximum=MAX_SHIFT,
    )
    diffusion_input_table = {
        "diffusion_encode": contract_lib.diffusion_inputs("diffusion_encode"),
        "diffusion_denoise": contract_lib.diffusion_inputs(
            "diffusion_denoise",
            core_parameters=(shift_param,),
        ),
        "diffusion_decode": contract_lib.diffusion_inputs("diffusion_decode"),
    }
    continuation = contract_lib.state_view("state_pool", layout.row_bytes)
    graph_contract_list = contract_lib.graph_contracts(
        signatures,
        diffusion_input_table,
        continuation=continuation,
        rows=1,
        outputs=graph_outputs,
    )
    iter_bounds = contract_lib.iteration_bounds(
        default_steps=params.steps,
        min_steps=MIN_STEPS,
        max_steps=MAX_STEPS,
    )
    model_contract = contract_lib.model_contract(
        vocabulary=0,
        input_vocabulary=input_vocabulary,
        page_tokens=0,
        page_tables=(),
        regions=(),
        graphs=graph_contract_list,
        frontend=contract_lib.diffusion_frontend(),
        core_parameters=(shift_param,),
        iteration_bounds=iter_bounds,
    )
    resolved_identity = _acestep_identity(
        model_id=model_id,
        durations=duration_specs,
        text_buckets=resolved_buckets,
        default_steps=params.steps,
        max_cond_tokens=max_cond_tokens,
        quantization=params.quantization,
    )
    server_config = zero_kv_media_server_config(
        model_id=model_id,
        identity=resolved_identity,
        model_contract=model_contract,
        max_sequence_tokens=max_text_tokens,
        state_rows=buffers.slots,
        frontend=frontend,
        assets=assets,
        max_active=config.max_active,
        served_names=(served_model_name,),
        reserve_bytes=0,
    )

    free_bytes, total_bytes = torch.cuda.mem_get_info(torch_device)
    memory_report = {
        "rank": 0,
        "world_size": 1,
        "device": config.device,
        "pages": 0,
        "page_tokens": 0,
        "page_bytes": 0,
        "kv_bytes": 0,
        "state_rows": buffers.slots,
        "state_row_bytes": layout.row_bytes,
        "continuation_bytes": buffers.arena.backing.nbytes,
        "audio_output_bytes": sum(t.nbytes for t in buffers.audio_outputs.values()),
        "completion_output_bytes": buffers.completion_records.nbytes,
        "graphs": len(graphs),
        "durations": [spec.label for spec in duration_specs],
        "text_buckets": list(resolved_buckets),
        "quantization": params.quantization,
        "free_device_bytes": free_bytes,
        "total_device_bytes": total_bytes,
        "headroom_bytes": config.headroom_bytes,
    }

    session = DiffusionSession()
    session.freeze()
    export_zero = buffers.zero_ranges()
    if extra_zero_tensors:
        export_zero = export_zero + storage_ranges(extra_zero_tensors)

    rebuild_weights = declare_acestep_weights(
        text_encoder,
        condition_encoder,
        transformer,
        vae,
    )
    return PreparedModel(
        device=config.device,
        graphs=graphs,
        buffers=buffer_dict,
        signatures=signatures,
        max_active=config.max_active,
        session=session,
        server_config=server_config,
        memory_report=memory_report,
        forwards=forwards,
        export_zero_ranges=export_zero,
        rebuild_weights=rebuild_weights,
        resources=(
            buffers,
            encode_stage,
            denoise_modules,
            decode_modules,
            forwards,
            stream,
            graph_pool,
            session,
            *extra_resources,
        ),
    )


def prepare(
    snapshot: str | Path,
    config: PreparationConfig,
    *,
    progress: Any = None,
    core_storage: Any = None,
    model_id: str = "ACE-Music/acestep-v15-xl-turbo-diffusers",
    served_model_name: str = RECIPE.served_model_name,
) -> PreparedModel:
    """Load ACE-Step v1.5 XL Turbo from `snapshot` and capture its `ENCODE`, `DENOISE`, and `DECODE` graphs."""
    del progress
    from transformers import Qwen3Model

    snapshot_path = Path(snapshot)
    params = config.parameters
    torch_device = torch.device("cuda", config.device)
    torch.cuda.set_device(torch_device)

    vae = AutoencoderOobleck.from_pretrained(
        snapshot_path, subfolder="vae", torch_dtype=config.dtype
    )
    fold_oobleck_decoder_and_drop_encoder(vae)
    gc.collect()
    _move_module_persistent(vae, device=torch_device, core_storage=core_storage)

    text_encoder = Qwen3Model.from_pretrained(
        snapshot_path, subfolder="text_encoder", dtype=config.dtype
    )
    _move_module_persistent(text_encoder, device=torch_device, core_storage=core_storage)

    condition_encoder = AceStepConditionEncoder.from_pretrained(
        snapshot_path, subfolder="condition_encoder", torch_dtype=config.dtype
    )
    _move_module_persistent(condition_encoder, device=torch_device, core_storage=core_storage)

    workspace_pool: MXFP8WorkspacePool | None = None
    if params.quantization == "mxfp8":
        dit_cfg = json.loads((snapshot_path / "transformer" / "config.json").read_text(encoding="utf-8"))
        max_dur = max(params.parsed_durations())
        sample_rate = int(vae.config.sampling_rate)
        hop_length = int(math.prod(vae.config.downsampling_ratios))
        max_patch_tokens = (max_dur * (sample_rate // hop_length)) // int(dit_cfg.get("patch_size", 2))
        workspace_pool = MXFP8WorkspacePool(
            torch_device,
            initial_bytes=_workspace_initial_bytes(
                hidden_size=int(dit_cfg["hidden_size"]),
                intermediate_size=int(dit_cfg["intermediate_size"]),
                num_attention_heads=int(dit_cfg["num_attention_heads"]),
                head_dim=int(dit_cfg["head_dim"]),
                max_tokens=max(max_patch_tokens, max_conditioning_tokens(params.max_text_tokens)),
            ),
            core_storage=core_storage,
        )
    transformer = load_acestep_transformer_streaming(
        snapshot_path / "transformer",
        device=torch_device,
        dtype=config.dtype,
        quantization=params.quantization,
        workspace_pool=workspace_pool,
        core_storage=core_storage,
    )

    tokenizer_dir = snapshot_path / "tokenizer"
    if not tokenizer_dir.is_dir():
        tokenizer_dir = snapshot_path

    return prepare_from_modules(
        text_encoder=text_encoder,
        condition_encoder=condition_encoder,
        transformer=transformer,
        vae=vae,
        tokenizer_dir=tokenizer_dir,
        config=config,
        model_id=model_id,
        served_model_name=served_model_name,
        core_storage=core_storage,
        workspace_pool=workspace_pool,
    )
