# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Preparation bootstrap for single-GPU Wan2.2-TI2V-5B (`text[+image] -> video`) cores.

Prepares one zero-KV pure-diffusion `PreparedModel` exposing Helios `/v1/videos`
(both text-to-video and `input_reference` image-to-video) backed by GPU-direct
`VIDEO_NV12_U8` output buffers and rank-0 hardware NVENC H.264 MP4 encoding.
"""

from __future__ import annotations

import gc
import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from diffusers.models.autoencoders.autoencoder_kl_wan import AutoencoderKLWan
from diffusers.models.transformers.transformer_wan import WanTransformer3DModel
from ignition.components.capacity import image_capacity, request_capacity
from ignition.components.completion import COMPLETION_FRAMES
from ignition.preparation import contract as contract_lib
from ignition.preparation import runtime_core_pb2 as pb
from ignition.preparation.bootstrap import BasePreparationConfig
from ignition.preparation.disposable import storage_ranges
from ignition.preparation.execution import GraphSignature, OutputReadback
from ignition.preparation.frontend import (
    ImageProcessorSpec,
    PromptEncoder,
    frontend_assets,
    image_settings,
    prepare_frontend,
    verified_text_asset,
)
from ignition.preparation.model import PreparedModel
from ignition.preparation.persistent import persistent_empty
from ignition.preparation.rebuild_manifest import WeightDeclaration, declare_weights
from ignition.preparation.runtime_core import (
    CUDA_GRAPH_INSTANTIATE_FLAG_USE_NODE_PRIORITY,
    capture_graph,
    instantiate_graph,
    record_export_graph,
)
from tokenizers import Tokenizer
from torch import nn
import torch.nn.functional as F
from transformers.models.umt5.modeling_umt5 import UMT5EncoderModel

from hyperflare_diffusion_recipes.components.mxfp8 import (
    MXFP8Linear,
    MXFP8WorkspacePool,
    quantize_module_linears_to_mxfp8,
)
from hyperflare_diffusion_recipes.components.nv12 import zero_kv_media_server_config
from hyperflare_diffusion_recipes.components.philox import PhiloxGaussianNoise
from hyperflare_diffusion_recipes.components.preparation import (
    COMPLETION_RECORD_FIELDS,
    STATUS_ERROR,
    STATUS_FINISHED,
    STATUS_RUNNING,
    DiffusionSession,
    register_module_numeric_buffers,
    register_numeric_buffers,
    write_diffusion_completion,
)
from hyperflare_diffusion_recipes.components.state_layout import (
    DiffusionStateArena,
    DiffusionStateLayout,
)
from hyperflare_diffusion_recipes.parameters import VideoVariant
from hyperflare_diffusion_recipes.recipes.wan22_ti2v.model import (
    PreparedWan22VisionGeneration,
    Wan22Denoiser,
    Wan22UMT5TextEncoder,
    Wan22VideoDecoder,
    Wan22VisionEncoder,
    Wan22VisionInputs,
    Wan22VisionState,
)
from hyperflare_diffusion_recipes.recipes.wan22_ti2v.recipe import (
    DEFAULT_FLOW_SHIFT,
    DEFAULT_GUIDANCE_SCALE,
    DEFAULT_WAN_NEGATIVE_PROMPT,
    INPUT_TEXT_BUCKETS,
    MAX_GUIDANCE_SCALE,
    MAX_STEPS,
    MAX_TEXT_SEQ_LEN,
    MIN_GUIDANCE_SCALE,
    MIN_STEPS,
    NVENC_RESERVE_BYTES,
    PACKED_LATENT_DIM,
    RECIPE,
    VIDEO_FPS,
    VISION_FEATURES_PER_REQUEST,
    VISION_MAX_IMAGE_SIZE,
    VISION_MAX_IMAGES,
    VISION_PATCH_CAPACITIES,
    VISION_PATCH_FEATURES,
    VISION_PATCH_SIZE,
    VISION_PATCHES_PER_FEATURE,
    VISION_SPATIAL_MERGE_SIZE,
    WAN22_TI2V_CHAT_TEMPLATE,
    WAN_IMAGE_BREAK_TOKEN,
    WAN_IMAGE_END_TOKEN,
    WAN_IMAGE_TOKEN,
    Wan22TI2VParameters,
    video_variant_patch_tokens,
    video_variant_spatial_patches,
)

_ENCODE_INPUTS_WITH_VISION: tuple[str, ...] = (
    "request_state_rows",
    "row_slot_ids",
    "row_generations",
    "live_rows",
    "sampling_seed",
    "image_width",
    "image_height",
    "video_frames",
    "diffusion_step_count",
    "token_ids",
    "query_lengths",
    "vision_token_indices",
    "vision_feature_slot",
)
_ENCODE_INPUTS_TEXT_ONLY: tuple[str, ...] = (
    "request_state_rows",
    "row_slot_ids",
    "row_generations",
    "live_rows",
    "sampling_seed",
    "image_width",
    "image_height",
    "video_frames",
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
    "image_width",
    "image_height",
    "video_frames",
    "diffusion_step_count",
    "diffusion_step_index",
    "guidance_scale",
)
_DECODE_INPUTS: tuple[str, ...] = (
    "request_state_rows",
    "row_slot_ids",
    "row_generations",
    "live_rows",
    "sampling_seed",
    "image_width",
    "image_height",
    "video_frames",
    "diffusion_step_count",
)


def _extract_wan22_image_payload(image: Mapping[str, Any], model: Mapping[str, Any]) -> dict[str, Any]:
    del image, model
    return {
        "patch_size": VISION_PATCH_SIZE,
        "spatial_merge_size": VISION_SPATIAL_MERGE_SIZE,
        "max_image_size": VISION_MAX_IMAGE_SIZE,
        "image_mean": [0.5, 0.5, 0.5],
        "image_std": [0.5, 0.5, 0.5],
        "image_token": WAN_IMAGE_TOKEN,
        "image_break_token": WAN_IMAGE_BREAK_TOKEN,
        "image_end_token": WAN_IMAGE_END_TOKEN,
    }


WAN22_TI2V_IMAGE_SPEC = ImageProcessorSpec(
    profile="max_side_patch_merge",
    label="Wan2.2-TI2V",
    requires_preprocessor=False,
    extract=_extract_wan22_image_payload,
)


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
) -> None:
    """Materialize every unquantized parameter and buffer of `module` onto `device`."""
    for sub in module.modules():
        if isinstance(sub, MXFP8Linear):
            continue
        for name, p_val in list(sub._parameters.items()):
            if p_val is None:
                continue
            dst = _materialize_tensor(p_val.data, device=device, dtype=p_val.dtype, core_storage=core_storage)
            sub._parameters[name] = nn.Parameter(dst, requires_grad=False)
        for name, b_val in list(sub._buffers.items()):
            if b_val is None:
                continue
            sub._buffers[name] = _materialize_tensor(
                b_val.data, device=device, dtype=b_val.dtype, core_storage=core_storage
            )


def _warmup_mxfp8_linears(module: nn.Module, row_counts: Sequence[int], device: torch.device) -> None:
    """Prepare and cache `b12x` blockscaled MXFP8 GEMM plans for every captured token count `M`."""
    unique_rows = tuple(sorted({int(r) for r in row_counts if int(r) > 0}))
    for sub in module.modules():
        if not isinstance(sub, MXFP8Linear):
            continue
        for rows in unique_rows:
            dummy = torch.zeros((rows, sub.in_features), dtype=torch.bfloat16, device=device)
            _ = sub(dummy)


def declare_wan22_ti2v_weights(
    text_encoder: nn.Module,
    transformer: nn.Module,
    vae: nn.Module,
    *,
    include_vae_encoder: bool = True,
) -> WeightDeclaration:
    """Declare semantic prepared-weight groups for Wan2.2-TI2V-5B UMT5, DiT, and 3-D VAE weights."""
    roots: dict[str, object] = {
        "text_encoder": text_encoder,
        "dit": transformer,
        "vae": vae,
    }
    components: dict[str, str] = {
        "text_encoder.embed_tokens": "text_encoder",
        "text_encoder.final_layer_norm": "text_encoder",
        "dit.patch_embedding": "transformer",
        "dit.condition_embedder": "transformer",
        "dit.norm_out": "transformer",
        "dit.proj_out": "transformer",
        "dit.scale_shift_table": "transformer",
        "vae.post_quant_conv": "vae",
        "vae.decoder": "vae",
    }
    if include_vae_encoder and hasattr(vae, "encoder") and vae.encoder is not None:
        components["vae.encoder"] = "vae"
    if include_vae_encoder and hasattr(vae, "quant_conv") and vae.quant_conv is not None:
        components["vae.quant_conv"] = "vae"
    return declare_weights(roots, components=components, layers=("block", "blocks"))


def extract_wan22_token_ids(
    tokenizer_dir: str | Path,
    *,
    vocab_size: int | None = None,
    negative_prompt: str = DEFAULT_WAN_NEGATIVE_PROMPT,
) -> tuple[int, int, int, int, tuple[int, ...]]:
    """Extract `(image_id, break_id, end_id, eos_id, negative_prompt_ids)` from `tokenizer.json`."""
    tok_path = Path(tokenizer_dir)
    tokenizer = Tokenizer.from_file(str(tok_path / "tokenizer.json"))

    def single_id(token: str) -> int:
        ids = tokenizer.encode(token, add_special_tokens=False).ids
        if len(ids) != 1:
            raise ValueError(f"token {token!r} must encode to one atomic ID in {tok_path}, got {ids!r}")
        tid = int(ids[0])
        if vocab_size is not None and not 0 <= tid < vocab_size:
            raise ValueError(f"token {token!r} ID {tid} outside vocab_size={vocab_size}")
        return tid

    image_id = single_id(WAN_IMAGE_TOKEN)
    break_id = single_id(WAN_IMAGE_BREAK_TOKEN)
    end_id = single_id(WAN_IMAGE_END_TOKEN)
    eos_id = single_id("</s>")

    neg_ids = [int(t) for t in tokenizer.encode(negative_prompt, add_special_tokens=False).ids]
    neg_ids = neg_ids[: MAX_TEXT_SEQ_LEN - 1] + [eos_id]
    return image_id, break_id, end_id, eos_id, tuple(neg_ids)


def prepare_wan22_frontend_and_assets(
    tokenizer_dir: str | Path,
    *,
    enable_vision: bool = True,
    prompt_encoder: PromptEncoder | str = PromptEncoder.PROMPT_JINJA,
    chat_template: str = WAN22_TI2V_CHAT_TEMPLATE,
) -> tuple[dict[str, Any], dict[str, dict[str, str]]]:
    """Build Helios frontend settings and verified tokenizer/chat-template assets for Wan2.2-TI2V."""
    tok_path = Path(tokenizer_dir)
    encoder = (
        prompt_encoder if isinstance(prompt_encoder, PromptEncoder) else PromptEncoder[prompt_encoder]
    )
    frontend = prepare_frontend(
        tok_path,
        eos_token_ids=(),
        prompt_encoder=encoder,
        encode_only=True,
    )
    if enable_vision:
        frontend["image"] = image_settings({}, {}, WAN22_TI2V_IMAGE_SPEC)
    assets = frontend_assets(
        tok_path,
        prompt_encoder=encoder,
        chat_template=verified_text_asset(chat_template),
    )
    return frontend, assets


def _wan22_frontend_contract(
    *,
    enable_vision: bool,
    image_id: int,
) -> dict[str, Any]:
    """Build pure-diffusion `FrontendContract` with optional row-broken I2V conditioning."""
    if not enable_vision:
        return dict(
            tools=None,
            reasoning=None,
            image_preparation=None,
            image_layout=None,
            position_dimensions=0,
            rejected_tokens=[],
            assistant_marker="",
            message_end_markers=[],
            prefix_boundary=None,
            image_tokens=None,
        )
    return dict(
        tools=None,
        reasoning=None,
        image_preparation=pb.MAX_SIDE_PATCH_MERGE_IMAGE_PREPARATION,
        image_layout=pb.ROW_BROKEN_IMAGE_LAYOUT,
        position_dimensions=0,
        rejected_tokens=[],
        assistant_marker="",
        message_end_markers=[],
        prefix_boundary=None,
        image_tokens=dict(
            feature_token=int(image_id),
            span=None,
        ),
    )


def _video_output_buffer_name(variant: VideoVariant) -> str:
    return f"nv12_output_{variant.label}"


@dataclass(frozen=True)
class _Wan22ExecutionBuffers:
    """Contiguous CUDA execution buffers registered in `PreparedModel.buffers`."""

    frame_index: torch.Tensor
    submission_sequence: torch.Tensor
    completion_records: torch.Tensor
    request_state_rows: torch.Tensor
    row_slot_ids: torch.Tensor
    row_generations: torch.Tensor
    live_rows: torch.Tensor
    sampling_seed: torch.Tensor
    image_width: torch.Tensor
    image_height: torch.Tensor
    video_frames: torch.Tensor
    diffusion_step_count: torch.Tensor
    diffusion_step_index: torch.Tensor
    guidance_scale: torch.Tensor
    token_ids: torch.Tensor
    query_lengths: torch.Tensor
    prefill_positions: torch.Tensor | None
    vision_token_indices: torch.Tensor | None
    vision_inputs: Wan22VisionInputs | None
    vision_state: Wan22VisionState | None
    arena: DiffusionStateArena
    nv12_outputs: Mapping[str, torch.Tensor]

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
            "image_width": self.image_width,
            "image_height": self.image_height,
            "video_frames": self.video_frames,
            "diffusion_step_count": self.diffusion_step_count,
            "diffusion_step_index": self.diffusion_step_index,
            "guidance_scale": self.guidance_scale,
            "token_ids": self.token_ids,
            "query_lengths": self.query_lengths,
            "state_pool": self.arena.backing,
            "memory_capacity": self.arena.memory_capacity,
        }
        if self.prefill_positions is not None:
            result["prefill_positions"] = self.prefill_positions
        if self.vision_token_indices is not None:
            result["vision_token_indices"] = self.vision_token_indices
        if self.vision_state is not None and self.vision_inputs is not None:
            result["vision_feature_slot"] = self.vision_state.feature_slot
            result.update(self.vision_inputs.buffers())
        result.update(self.nv12_outputs)
        return result

    def zero_ranges(self) -> tuple[tuple[int, int], ...]:
        zero_tensors: list[torch.Tensor] = [
            self.frame_index,
            self.submission_sequence,
            self.completion_records,
            self.request_state_rows,
            self.row_slot_ids,
            self.row_generations,
            self.live_rows,
            self.sampling_seed,
            self.image_width,
            self.image_height,
            self.video_frames,
            self.diffusion_step_count,
            self.diffusion_step_index,
            self.guidance_scale,
            self.token_ids,
            self.query_lengths,
            *self.nv12_outputs.values(),
        ]
        if self.prefill_positions is not None:
            zero_tensors.append(self.prefill_positions)
        if self.vision_token_indices is not None:
            zero_tensors.append(self.vision_token_indices)
        if self.vision_inputs is not None:
            zero_tensors.extend(
                [
                    self.vision_inputs.vision_pixel_values,
                    self.vision_inputs.vision_position_ids,
                    self.vision_inputs.vision_cu_seqlens,
                    self.vision_inputs.vision_num_patches,
                    self.vision_inputs.vision_num_features,
                    self.vision_inputs.vision_generation,
                    self.vision_inputs.vision_feature_offset,
                ]
            )
        if self.vision_state is not None:
            zero_tensors.extend(
                [
                    self.vision_state.generation,
                    self.vision_state.count,
                    self.vision_state.ref_latents,
                ]
            )
        return storage_ranges(zero_tensors)


def _resolve_active_rows(
    buffers: _Wan22ExecutionBuffers,
    *,
    row_indices: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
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
    return state_rows, safe_state_rows, active.to(torch.int32)


class _Wan22EncodeForward(nn.Module):
    """CUDA-graph-capturable `DIFFUSION_ENCODE` callable for one input-token bucket."""

    def __init__(
        self,
        encoder: Wan22UMT5TextEncoder,
        buffers: _Wan22ExecutionBuffers,
        *,
        token_capacity: int,
        features_per_request: int,
        canvases: Sequence[tuple[int, int]],
        max_spatial_patches: int,
        prompt_dtype: torch.dtype,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.exec_buffers = buffers
        self.token_capacity = int(token_capacity)
        self.features_per_request = int(features_per_request)
        self.canvases = tuple((int(w), int(h)) for w, h in canvases)
        self.max_spatial_patches = int(max_spatial_patches)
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
        self.register_buffer(
            "canvas_wh",
            torch.tensor([[w, h] for w, h in self.canvases], dtype=torch.int32, device=device),
            persistent=False,
        )
        self.register_buffer(
            "status_running", torch.tensor([STATUS_RUNNING], dtype=torch.int64, device=device), persistent=False
        )
        self.register_buffer(
            "status_error", torch.tensor([STATUS_ERROR], dtype=torch.int64, device=device), persistent=False
        )
        self.register_buffer("error_none", torch.tensor([0], dtype=torch.int64, device=device), persistent=False)
        self.register_buffer(
            "error_invalid_vision", torch.tensor([1], dtype=torch.int64, device=device), persistent=False
        )

    def numeric_tensors(self) -> tuple[torch.Tensor, ...]:
        return (self.canvas_wh,)

    def forward(self) -> None:
        b = self.exec_buffers
        device = b.frame_index.device
        state_rows, _, active_i32 = _resolve_active_rows(b, row_indices=self.row_indices)

        raw_len = b.query_lengths[:1].clamp(1, self.token_capacity).to(torch.int32)
        raw_ids = b.token_ids[: self.token_capacity].to(torch.long)

        if b.vision_state is not None and b.vision_token_indices is not None:
            vs = b.vision_state
            raw_vis = b.vision_token_indices[: self.token_capacity].to(torch.int32)
            fslot = vs.feature_slot.reshape(1).to(torch.long)
            has_vision_slot = fslot >= 0
            raw_slot = b.row_slot_ids[:1].to(torch.long)
            slot = raw_slot.clamp(0, b.slots - 1)
            row_gen = b.row_generations[:1].to(torch.int64)

            vision_owned = (
                (raw_slot >= 0)
                & (raw_slot < b.slots)
                & (fslot < vs.feature_slots)
                & (vs.generation[slot] == row_gen)
                & (vs.count[slot] > 0)
            )
            cond_live = self.token_positions < raw_len
            max_vis = vs.count[slot].clamp(0, self.features_per_request)
            vis_indices_valid = (
                ~cond_live
                | (raw_vis == -1)
                | (has_vision_slot & vision_owned & (raw_vis >= 0) & (raw_vis < max_vis))
            ).all()
            vision_valid = (~has_vision_slot | vision_owned) & vis_indices_valid
            has_ref_image = (has_vision_slot & vision_valid & (cond_live & (raw_vis >= 0)).any()).reshape(1)

            target_wh = torch.stack(
                (b.image_width[:1].reshape(1), b.image_height[:1].reshape(1)), dim=-1
            ).to(torch.int32)
            c_idx = (self.canvas_wh == target_wh).all(dim=-1).to(torch.int32).argmax(dim=0, keepdim=True)
            safe_fslot = fslot.clamp(0, vs.feature_slots - 1)
            per_canvas = vs.ref_latents.index_select(0, safe_fslot).squeeze(0)  # [C, P, 192]
            chosen_ref = per_canvas.index_select(0, c_idx.to(torch.int64))      # [1, P, 192]
            ref_first = torch.where(has_ref_image.view(1, 1, 1), chosen_ref, 0).to(self.prompt_dtype).contiguous()
            safe_vis = torch.where(has_ref_image, raw_vis, -1)
        else:
            vision_valid = torch.ones((1,), dtype=torch.bool, device=device)
            has_ref_image = torch.zeros((1,), dtype=torch.bool, device=device)
            ref_first = torch.zeros(
                (1, self.max_spatial_patches, PACKED_LATENT_DIM),
                dtype=self.prompt_dtype,
                device=device,
            )
            safe_vis = None

        prompt_embeds, text_len = self.encoder(raw_ids, raw_len, safe_vis)
        prompt_embeds = prompt_embeds.to(dtype=self.prompt_dtype).contiguous()

        seed = b.sampling_seed[:1].reshape(1, 1).to(torch.int64)
        zero_step = torch.zeros((1, 1), dtype=torch.int32, device=device)
        write_active = active_i32 * vision_valid.to(torch.int32)

        arena = b.arena
        arena.scatter_region("prompt_embeds", prompt_embeds, state_rows, write_active, allow_zero=False)
        arena.scatter_region("text_length", text_len, state_rows, write_active, allow_zero=False)
        arena.scatter_region("ref_first_frame", ref_first, state_rows, write_active, allow_zero=False)
        arena.scatter_region(
            "has_ref_image", has_ref_image.to(torch.int32).reshape(1, 1), state_rows, write_active, allow_zero=False
        )
        arena.scatter_region("step_index", zero_step, state_rows, write_active, allow_zero=False)
        arena.scatter_region("seed", seed, state_rows, write_active, allow_zero=False)

        write_diffusion_completion(
            completion_records=b.completion_records,
            frame_index=b.frame_index,
            submission_sequence=b.submission_sequence,
            row_slot_ids=b.row_slot_ids,
            row_generations=b.row_generations,
            live_rows=b.live_rows,
            consumed_tokens=b.query_lengths[:1],
            generated_tokens=self.zero_generated,
            status_value=torch.where(vision_valid, self.status_running, self.status_error),
            error_code=torch.where(vision_valid, self.error_none, self.error_invalid_vision),
            batch_capacity=1,
            row_indices=self.row_indices,
            slot_indices=self.slot_indices,
        )


class _Wan22DenoiseForward(nn.Module):
    """CUDA-graph-capturable `DIFFUSION_DENOISE` callable for one 3-D patch-token count."""

    def __init__(
        self,
        denoiser: Wan22Denoiser,
        buffers: _Wan22ExecutionBuffers,
        *,
        patch_tokens: int,
        patch_dim: int,
        max_patch_tokens: int,
        prompt_dtype: torch.dtype,
    ) -> None:
        super().__init__()
        self.denoiser = denoiser
        self.exec_buffers = buffers
        self.patch_tokens = int(patch_tokens)
        self.patch_dim = int(patch_dim)
        self.max_patch_tokens = int(max_patch_tokens)
        self.prompt_shape = buffers.arena.layout.region("prompt_embeds").shape
        self.ref_shape = buffers.arena.layout.region("ref_first_frame").shape
        self.prompt_dtype = prompt_dtype

        device = buffers.frame_index.device
        self.noise = PhiloxGaussianNoise((1, self.patch_tokens, self.patch_dim), dtype=torch.float32).to(device)
        self.register_buffer("row_indices", torch.arange(1, dtype=torch.int64, device=device), persistent=False)
        self.register_buffer(
            "slot_indices", torch.arange(buffers.slots, dtype=torch.int64, device=device), persistent=False
        )

    def _pad_to_arena(self, tensor: torch.Tensor) -> torch.Tensor:
        if self.patch_tokens < self.max_patch_tokens:
            return F.pad(tensor, (0, 0, 0, self.max_patch_tokens - self.patch_tokens)).contiguous()
        return tensor.contiguous()

    def forward(self) -> None:
        b = self.exec_buffers
        device = b.frame_index.device
        state_rows, safe_state_rows, active_i32 = _resolve_active_rows(b, row_indices=self.row_indices)

        arena = b.arena
        cond_embeds = torch.empty((1, *self.prompt_shape), dtype=self.prompt_dtype, device=device)
        ref_first = torch.empty((1, *self.ref_shape), dtype=self.prompt_dtype, device=device)
        has_ref = torch.empty((1, 1), dtype=torch.int32, device=device)
        full_latents = torch.empty((1, self.max_patch_tokens, self.patch_dim), dtype=torch.float32, device=device)
        full_last = torch.empty_like(full_latents)
        full_m0 = torch.empty_like(full_latents)
        full_m1 = torch.empty_like(full_latents)

        arena.gather_region("prompt_embeds", safe_state_rows, cond_embeds)
        arena.gather_region("ref_first_frame", safe_state_rows, ref_first)
        arena.gather_region("has_ref_image", safe_state_rows, has_ref)
        arena.gather_region("latents", safe_state_rows, full_latents)
        arena.gather_region("last_sample", safe_state_rows, full_last)
        arena.gather_region("model_output_0", safe_state_rows, full_m0)
        arena.gather_region("model_output_1", safe_state_rows, full_m1)

        step_index = b.diffusion_step_index[:1]
        total_steps = b.diffusion_step_count[:1]
        seed = b.sampling_seed[:1]
        is_first = (step_index == 0).view(1, 1, 1)

        initial_noise = self.noise(seed)
        cur_latents = torch.where(is_first, initial_noise, full_latents[:, : self.patch_tokens])
        cur_last = torch.where(is_first, torch.zeros_like(cur_latents), full_last[:, : self.patch_tokens])
        cur_m0 = torch.where(is_first, torch.zeros_like(cur_latents), full_m0[:, : self.patch_tokens])
        cur_m1 = torch.where(is_first, torch.zeros_like(cur_latents), full_m1[:, : self.patch_tokens])

        next_latents, next_last, next_m0, next_m1 = self.denoiser(
            cur_latents,
            ref_first,
            has_ref.reshape(1),
            cond_embeds,
            cur_last,
            cur_m0,
            cur_m1,
            step_index,
            total_steps,
            b.image_width[:1],
            b.image_height[:1],
            b.video_frames[:1],
            b.guidance_scale[:1],
        )

        next_step = (step_index + 1).reshape(1, 1).to(torch.int32)
        arena.scatter_region("latents", self._pad_to_arena(next_latents), state_rows, active_i32, allow_zero=False)
        arena.scatter_region("last_sample", self._pad_to_arena(next_last), state_rows, active_i32, allow_zero=False)
        arena.scatter_region("model_output_0", self._pad_to_arena(next_m0), state_rows, active_i32, allow_zero=False)
        arena.scatter_region("model_output_1", self._pad_to_arena(next_m1), state_rows, active_i32, allow_zero=False)
        arena.scatter_region("step_index", next_step, state_rows, active_i32, allow_zero=False)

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


class _Wan22DecodeForward(nn.Module):
    """CUDA-graph-capturable `DIFFUSION_DECODE` callable writing BT.709 limited-range NV12."""

    def __init__(
        self,
        decoder: Wan22VideoDecoder,
        buffers: _Wan22ExecutionBuffers,
        *,
        variant: VideoVariant,
        max_patch_tokens: int,
        patch_dim: int,
        prompt_dtype: torch.dtype,
    ) -> None:
        super().__init__()
        self.decoder = decoder
        self.exec_buffers = buffers
        self.variant = variant
        self.patch_tokens = video_variant_patch_tokens(variant)
        self.max_patch_tokens = int(max_patch_tokens)
        self.patch_dim = int(patch_dim)
        self.prompt_dtype = prompt_dtype
        self.ref_shape = buffers.arena.layout.region("ref_first_frame").shape
        self.nv12_output = buffers.nv12_outputs[_video_output_buffer_name(variant)]

        device = buffers.frame_index.device
        self.register_buffer("row_indices", torch.arange(1, dtype=torch.int64, device=device), persistent=False)
        self.register_buffer(
            "slot_indices", torch.arange(buffers.slots, dtype=torch.int64, device=device), persistent=False
        )

    def forward(self) -> None:
        b = self.exec_buffers
        device = b.frame_index.device
        _, safe_state_rows, _ = _resolve_active_rows(b, row_indices=self.row_indices)

        full_latents = torch.empty(
            (1, self.max_patch_tokens, self.patch_dim), dtype=torch.float32, device=device
        )
        ref_first = torch.empty((1, *self.ref_shape), dtype=self.prompt_dtype, device=device)
        has_ref = torch.empty((1, 1), dtype=torch.int32, device=device)
        b.arena.gather_region("latents", safe_state_rows, full_latents)
        b.arena.gather_region("ref_first_frame", safe_state_rows, ref_first)
        b.arena.gather_region("has_ref_image", safe_state_rows, has_ref)

        nv12 = self.decoder(full_latents[:, : self.patch_tokens], ref_first, has_ref)
        self.nv12_output.copy_(nv12)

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


def _wan22_identity(
    *,
    model_id: str,
    variants: Sequence[VideoVariant],
    quantization: str,
    vae_tiling: bool,
    enable_vision: bool,
    patch_capacities: Sequence[int],
    text_buckets: Sequence[int],
    default_steps: int,
) -> str:
    payload = json.dumps(
        {
            "model_id": model_id,
            "variants": [[v.width, v.height, v.frames, VIDEO_FPS] for v in variants],
            "quantization": quantization,
            "vae_tiling": bool(vae_tiling),
            "enable_vision": bool(enable_vision),
            "patch_capacities": [int(c) for c in patch_capacities],
            "text_buckets": [int(t) for t in text_buckets],
            "default_steps": int(default_steps),
            "contract": "wan2.2-ti2v-5b.v1",
        },
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class PreparationConfig(BasePreparationConfig):
    """Preparation settings for single-GPU Wan2.2-TI2V-5B graph capture."""

    parameters: Wan22TI2VParameters = field(default_factory=lambda: RECIPE.parameters)
    device: int = 0
    dtype: torch.dtype = torch.bfloat16

    def __post_init__(self) -> None:
        if not isinstance(self.parameters, Wan22TI2VParameters):
            raise TypeError("Wan2.2-TI2V PreparationConfig requires Wan22TI2VParameters")


@torch.no_grad()
def prepare_from_modules(
    *,
    text_encoder: UMT5EncoderModel,
    transformer: WanTransformer3DModel,
    vae: AutoencoderKLWan,
    tokenizer_dir: str | Path,
    config: PreparationConfig,
    model_id: str = "Wan-AI/Wan2.2-TI2V-5B-Diffusers",
    served_model_name: str = RECIPE.served_model_name,
    core_storage: Any = None,
    scheduler_config: Mapping[str, Any] | None = None,
    text_buckets: tuple[int, ...] = INPUT_TEXT_BUCKETS,
    patch_capacities: tuple[int, ...] = VISION_PATCH_CAPACITIES,
    features_per_request: int = VISION_FEATURES_PER_REQUEST,
    max_text_seq_len: int = MAX_TEXT_SEQ_LEN,
    negative_prompt: str = DEFAULT_WAN_NEGATIVE_PROMPT,
    progress: Any = None,
) -> PreparedModel:
    """Capture Wan2.2-TI2V `VISION` (optional), `ENCODE`, `DENOISE`, and `DECODE` CUDA graphs."""
    del progress
    params = config.parameters
    torch_device = torch.device("cuda", config.device)
    torch.cuda.set_device(torch_device)

    variants = params.video_variants.parsed()
    if not variants:
        raise ValueError("Wan2.2-TI2V requires at least one video variant")

    enable_vision = not params.vision.language_model_only
    if not enable_vision:
        # Drop unused 3-D VAE encoder weights on T2V-only cores (Principle 8).
        if hasattr(vae, "encoder"):
            vae.encoder = None
        if hasattr(vae, "quant_conv"):
            vae.quant_conv = None
        gc.collect()

    if params.vae_tiling:
        vae.enable_tiling()
    else:
        vae.disable_tiling()

    vocab_size = int(text_encoder.config.vocab_size)
    text_embed_dim = int(text_encoder.config.d_model)
    patch_dim = (
        int(transformer.config.in_channels)
        * int(transformer.config.patch_size[0])
        * int(transformer.config.patch_size[1])
        * int(transformer.config.patch_size[2])
    )

    resolved_text_buckets = tuple(sorted(set(int(b) for b in text_buckets)))
    max_input_tokens = resolved_text_buckets[-1]
    resolved_patch_caps = tuple(sorted(set(int(c) for c in patch_capacities))) if enable_vision else ()
    max_patch_tokens = max(video_variant_patch_tokens(v) for v in variants)
    max_spatial_patches = max(video_variant_spatial_patches(v) for v in variants)

    unique_canvases: list[tuple[int, int]] = []
    for v in variants:
        wh = (v.width, v.height)
        if wh not in unique_canvases:
            unique_canvases.append(wh)

    # Stream online MXFP8 quantization when requested before moving remaining weights to persistent storage.
    # Keep FP32 time/conditioning embeddings and the final 192-channel `proj_out` head unquantized.
    mxfp8_pool: MXFP8WorkspacePool | None = None
    if params.quantization == "mxfp8":
        mxfp8_pool = MXFP8WorkspacePool(torch_device, initial_bytes=32 << 20, core_storage=core_storage)
        quantize_module_linears_to_mxfp8(
            text_encoder.encoder,
            workspace_pool=mxfp8_pool,
            predicate=lambda _name, lin: lin.weight.dtype == torch.bfloat16 and lin.in_features % 128 == 0,
            core_storage=core_storage,
        )
        gc.collect()
        quantize_module_linears_to_mxfp8(
            transformer,
            workspace_pool=mxfp8_pool,
            predicate=lambda name, lin: (
                lin.weight.dtype == torch.bfloat16
                and lin.in_features % 128 == 0
                and not name.startswith("condition_embedder")
                and name != "proj_out"
            ),
            core_storage=core_storage,
        )
        gc.collect()
        torch.cuda.empty_cache()

    _move_module_persistent(text_encoder.encoder, device=torch_device, core_storage=core_storage)
    # Re-tie UMT5's top-level `shared` embedding so the original 2 GiB CPU table is released.
    if hasattr(text_encoder, "shared"):
        text_encoder.shared = text_encoder.encoder.embed_tokens
    _move_module_persistent(transformer, device=torch_device, core_storage=core_storage)
    _move_module_persistent(vae, device=torch_device, core_storage=core_storage)
    gc.collect()
    text_encoder.eval()
    transformer.eval()
    vae.eval()

    if mxfp8_pool is not None:
        t5_row_shapes = {min(b, max_text_seq_len) for b in resolved_text_buckets} | {max_text_seq_len}
        _warmup_mxfp8_linears(text_encoder.encoder, tuple(t5_row_shapes), torch_device)
        dit_row_shapes = (
            {1, max_text_seq_len}
            | {video_variant_patch_tokens(v) for v in variants}
        )
        _warmup_mxfp8_linears(transformer, tuple(dit_row_shapes), torch_device)

    image_id, break_id, end_id, _, neg_ids = extract_wan22_token_ids(
        tokenizer_dir, vocab_size=vocab_size, negative_prompt=negative_prompt
    )
    strip_ids = (image_id, break_id, end_id) if enable_vision else ()
    text_stage = Wan22UMT5TextEncoder(
        text_encoder,
        max_text_seq_len=max_text_seq_len,
        visual_strip_token_ids=strip_ids,
    ).to(torch_device).eval()

    # Precompute constant unconditional negative-prompt UMT5 conditioning once during preparation.
    neg_len = min(len(neg_ids), max_text_seq_len)
    neg_buf = torch.zeros((1, max_text_seq_len), dtype=torch.long, device=torch_device)
    if neg_len > 0:
        neg_buf[0, :neg_len] = torch.tensor(neg_ids[:neg_len], dtype=torch.long, device=torch_device)
    uncond_prompt_embeds = text_stage.encode_padded_ids(
        neg_buf, torch.tensor([max(1, neg_len)], dtype=torch.int32, device=torch_device)
    ).to(dtype=config.dtype)

    sched_cfg = dict(scheduler_config or {})
    flow_shift = float(sched_cfg.get("flow_shift", DEFAULT_FLOW_SHIFT))
    num_train_timesteps = int(sched_cfg.get("num_train_timesteps", 1000))

    slots = request_capacity(config.max_active)
    image_slots = image_capacity(config.max_active) if enable_vision else 0
    state_rows = 1 + slots

    prompt_shape = (max_text_seq_len, text_embed_dim)
    latent_shape = (max_patch_tokens, patch_dim)
    layout = DiffusionStateLayout.from_diffusion_specs(
        prompt_shape=prompt_shape,
        latent_shape=latent_shape,
        prompt_dtype=config.dtype,
        latent_dtype=torch.float32,
        extra_regions=(
            ("last_sample", latent_shape, torch.float32),
            ("model_output_0", latent_shape, torch.float32),
            ("model_output_1", latent_shape, torch.float32),
            ("ref_first_frame", (max_spatial_patches, patch_dim), config.dtype),
            ("has_ref_image", (1,), torch.int32),
        ),
    )
    arena = DiffusionStateArena.allocate(
        layout,
        state_rows,
        torch_device,
        storage=core_storage,
        backed_slots=state_rows,
    )

    vision_inputs: Wan22VisionInputs | None = None
    vision_state: Wan22VisionState | None = None
    if enable_vision:
        vision_inputs = Wan22VisionInputs.allocate(
            torch_device,
            max_patches=resolved_patch_caps[-1],
            patch_features=VISION_PATCH_FEATURES,
        )
        vision_state = Wan22VisionState.allocate(
            feature_slots=image_slots,
            request_slots=slots,
            canvases=unique_canvases,
            max_spatial_patches=max_spatial_patches,
            device=torch_device,
            dtype=config.dtype,
            packed_latent_dim=patch_dim,
        )

    def zeros(shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
        return torch.zeros(shape, dtype=dtype, device=torch_device)

    buffers = _Wan22ExecutionBuffers(
        frame_index=zeros((1,), torch.int32),
        submission_sequence=zeros((1,), torch.int64),
        completion_records=zeros((COMPLETION_FRAMES, slots, COMPLETION_RECORD_FIELDS), torch.int64),
        request_state_rows=zeros((slots, 1), torch.int32),
        row_slot_ids=torch.full((slots,), -1, dtype=torch.int32, device=torch_device),
        row_generations=zeros((slots,), torch.int64),
        live_rows=zeros((1,), torch.int32),
        sampling_seed=zeros((slots,), torch.int64),
        image_width=zeros((slots,), torch.int32),
        image_height=zeros((slots,), torch.int32),
        video_frames=zeros((slots,), torch.int32),
        diffusion_step_count=torch.full((slots,), params.steps, dtype=torch.int32, device=torch_device),
        diffusion_step_index=zeros((slots,), torch.int32),
        guidance_scale=torch.full((slots,), DEFAULT_GUIDANCE_SCALE, dtype=torch.float32, device=torch_device),
        token_ids=zeros((max_input_tokens,), torch.int32),
        query_lengths=zeros((slots,), torch.int32),
        prefill_positions=None,
        vision_token_indices=(
            torch.full((max_input_tokens,), -1, dtype=torch.int32, device=torch_device)
            if enable_vision
            else None
        ),
        vision_inputs=vision_inputs,
        vision_state=vision_state,
        arena=arena,
        nv12_outputs={
            _video_output_buffer_name(v): zeros((1, v.frames, v.height * 3 // 2, v.width), torch.uint8)
            for v in variants
        },
    )

    variants_by_patches: dict[int, list[VideoVariant]] = {}
    for v in variants:
        variants_by_patches.setdefault(video_variant_patch_tokens(v), []).append(v)

    vision_encoders: dict[int, Wan22VisionEncoder] = {}
    if enable_vision:
        vision_encoders = {
            cap: Wan22VisionEncoder(
                vae,
                patch_capacity=cap,
                canvases=unique_canvases,
                max_spatial_patches=max_spatial_patches,
            ).to(torch_device).eval()
            for cap in resolved_patch_caps
        }

    denoise_modules: dict[int, Wan22Denoiser] = {
        ptoks: Wan22Denoiser(
            transformer,
            variants=group,
            uncond_prompt_embeds=uncond_prompt_embeds,
            max_spatial_patches=max_spatial_patches,
            max_steps=MAX_STEPS,
            flow_shift=flow_shift,
            num_train_timesteps=num_train_timesteps,
        ).to(torch_device).eval()
        for ptoks, group in variants_by_patches.items()
    }
    decode_modules: dict[str, Wan22VideoDecoder] = {
        v.label: Wan22VideoDecoder(vae, variant=v).to(torch_device).eval()
        for v in variants
    }

    forwards: dict[str, nn.Module] = {}
    signatures: dict[str, GraphSignature] = {}
    vision_input_fields: tuple[str, ...] = ()
    if enable_vision and vision_inputs is not None and vision_state is not None:
        vision_input_fields = (*vision_inputs.buffers(), "vision_feature_slot")
        for cap in reversed(resolved_patch_caps):
            name = f"vision_p{cap}"
            forwards[name] = PreparedWan22VisionGeneration(
                vision_encoders[cap],
                vision_inputs,
                vision_state,
                completion_records=buffers.completion_records,
                frame_index=buffers.frame_index,
                submission_sequence=buffers.submission_sequence,
                slots=slots,
            )
            signatures[name] = GraphSignature(
                kind="vision",
                batch_capacity=1,
                token_capacity=cap,
                inputs=vision_input_fields,
                speculation_enabled=False,
            )

    encode_inputs = _ENCODE_INPUTS_WITH_VISION if enable_vision else _ENCODE_INPUTS_TEXT_ONLY
    for bucket in resolved_text_buckets:
        name = f"encode_b1_t{bucket}"
        forwards[name] = _Wan22EncodeForward(
            text_stage,
            buffers,
            token_capacity=bucket,
            features_per_request=features_per_request,
            canvases=unique_canvases,
            max_spatial_patches=max_spatial_patches,
            prompt_dtype=config.dtype,
        )
        signatures[name] = GraphSignature(
            kind="diffusion_encode",
            batch_capacity=1,
            token_capacity=bucket,
            inputs=encode_inputs,
        )

    for ptoks in variants_by_patches:
        name = f"denoise_b1_p{ptoks}"
        forwards[name] = _Wan22DenoiseForward(
            denoise_modules[ptoks],
            buffers,
            patch_tokens=ptoks,
            patch_dim=patch_dim,
            max_patch_tokens=max_patch_tokens,
            prompt_dtype=config.dtype,
        )
        signatures[name] = GraphSignature(
            kind="diffusion_denoise",
            batch_capacity=1,
            token_capacity=ptoks,
            inputs=_DENOISE_INPUTS,
        )

    decode_variants: dict[str, VideoVariant] = {}
    graph_outputs: dict[str, list[dict[str, Any]]] = {}
    for index, v in enumerate(variants):
        name = f"decode_b1_{v.label}"
        buf_name = _video_output_buffer_name(v)
        decode_variants[name] = v
        forwards[name] = _Wan22DecodeForward(
            decode_modules[v.label],
            buffers,
            variant=v,
            max_patch_tokens=max_patch_tokens,
            patch_dim=patch_dim,
            prompt_dtype=config.dtype,
        )
        signatures[name] = GraphSignature(
            kind="diffusion_decode",
            batch_capacity=1,
            token_capacity=video_variant_patch_tokens(v),
            inputs=_DECODE_INPUTS,
            output_bindings=(OutputReadback(buffer_name=buf_name, rank_zero_only=True),),
        )
        graph_outputs[name] = [
            contract_lib.output_binding(
                buf_name,
                pb.VIDEO_NV12_U8,
                rate_hz=VIDEO_FPS,
                default_variant=(index == 0),
            )
        ]

    buffer_dict = buffers.as_buffer_dict()
    numeric_list: list[torch.Tensor] = [*buffer_dict.values(), arena.memory_capacity]
    if vision_state is not None:
        numeric_list.extend(vision_state.numeric_tensors())
    if mxfp8_pool is not None:
        numeric_list.extend(mxfp8_pool.numeric_tensors())
    register_numeric_buffers(numeric_list, core_storage=core_storage)
    register_module_numeric_buffers(
        [
            text_encoder.encoder,
            transformer,
            vae,
            text_stage,
            *vision_encoders.values(),
            *denoise_modules.values(),
            *decode_modules.values(),
            *forwards.values(),
        ],
        core_storage=core_storage,
    )

    def _seed_for_graph(graph_name: str) -> None:
        sig = signatures[graph_name]
        buffers.frame_index.fill_(0)
        buffers.submission_sequence.fill_(1)
        if sig.kind == "vision" and vision_inputs is not None and vision_state is not None:
            vision_inputs.vision_slot.fill_(0)
            vision_inputs.vision_generation.fill_(1)
            n_p = min(16, sig.token_capacity)
            vision_inputs.vision_num_patches.fill_(n_p)
            vision_inputs.vision_num_features.fill_(max(1, n_p // VISION_PATCHES_PER_FEATURE))
            vision_inputs.vision_cu_seqlens[0] = 0
            vision_inputs.vision_cu_seqlens[1] = n_p
            vision_inputs.vision_feature_offset.fill_(0)
            vision_inputs.vision_pixel_values.zero_()
            vision_inputs.vision_position_ids.zero_()
            for idx in range(n_p):
                vision_inputs.vision_position_ids[idx, 0] = idx // 4
                vision_inputs.vision_position_ids[idx, 1] = idx % 4
            vision_state.feature_slot.fill_(0)
            return

        if sig.kind == "diffusion_decode":
            sample_var = decode_variants[graph_name]
            sample_tok = resolved_text_buckets[0]
        elif sig.kind == "diffusion_denoise":
            sample_var = variants_by_patches[sig.token_capacity][0]
            sample_tok = resolved_text_buckets[0]
        else:
            sample_var = variants[0]
            sample_tok = sig.token_capacity

        buffers.live_rows.fill_(1)
        buffers.row_slot_ids.fill_(-1)
        buffers.row_slot_ids[0] = 0
        buffers.row_generations.fill_(0)
        buffers.row_generations[0] = 1
        buffers.request_state_rows.fill_(0)
        buffers.request_state_rows[0, 0] = 1
        buffers.sampling_seed.fill_(0)
        buffers.sampling_seed[0] = 42
        buffers.image_width.fill_(sample_var.width)
        buffers.image_height.fill_(sample_var.height)
        buffers.video_frames.fill_(sample_var.frames)
        buffers.diffusion_step_count.fill_(params.steps)
        buffers.diffusion_step_index.fill_(0)
        buffers.guidance_scale.fill_(DEFAULT_GUIDANCE_SCALE)
        buffers.token_ids.fill_(1)
        buffers.query_lengths.fill_(min(8, sample_tok))
        if buffers.prefill_positions is not None:
            buffers.prefill_positions.zero_()
        if buffers.vision_token_indices is not None:
            buffers.vision_token_indices.fill_(-1)
        if vision_state is not None:
            vision_state.feature_slot.fill_(-1)
        arena.slot_view(1, "text_length").fill_(4)
        arena.slot_view(1, "has_ref_image").fill_(0)

    stream = torch.cuda.Stream(device=torch_device)
    graph_pool = torch.cuda.graph_pool_handle() if core_storage is None else core_storage.graph_pool.id
    graphs: dict[str, torch.cuda.CUDAGraph] = {}

    effective_retain = bool(config.retain_graphs or core_storage is not None)
    with torch.no_grad(), torch.cuda.device(torch_device):
        for name, forward_mod in forwards.items():
            _seed_for_graph(name)
            with torch.cuda.stream(stream):
                forward_mod()
                forward_mod()
            stream.synchronize()

            graph = capture_graph(retain_graphs=effective_retain)
            with torch.cuda.graph(graph, pool=graph_pool, stream=stream):
                forward_mod()

            if core_storage is not None:
                has_metadata = getattr(graph, "_flare_graph_metadata", None) is not None
                inst_flags = (
                    None
                    if (has_metadata or not effective_retain)
                    else CUDA_GRAPH_INSTANTIATE_FLAG_USE_NODE_PRIORITY
                )
                graph = record_export_graph(
                    graph,
                    core_storage,
                    owners=(forward_mod,),
                    instantiation_flags=inst_flags,
                )
            elif effective_retain:
                instantiate_graph(graph)
            graphs[name] = graph

        arena.backing.zero_()
        if vision_state is not None:
            vision_state.clear()
        buffers.completion_records.zero_()
        for nv12_buf in buffers.nv12_outputs.values():
            nv12_buf.zero_()
        torch.cuda.synchronize(torch_device)

    frontend, assets = prepare_wan22_frontend_and_assets(
        tokenizer_dir,
        enable_vision=enable_vision,
        prompt_encoder=params.prompt_encoder,
    )

    vision_sigs = {name: sig for name, sig in signatures.items() if sig.kind == "vision"}
    diff_sigs = {name: sig for name, sig in signatures.items() if sig.kind.startswith("diffusion_")}

    vision_contracts: list[dict[str, Any]] = []
    if enable_vision and vision_sigs:
        vision_input_map = {"vision": contract_lib.vision_inputs(vision_input_fields)}
        vision_contracts = contract_lib.graph_contracts(
            vision_sigs,
            vision_input_map,
            continuation=None,
            pending=None,
        )

    diff_input_map = {
        "diffusion_encode": contract_lib.diffusion_inputs("diffusion_encode"),
        "diffusion_denoise": contract_lib.diffusion_inputs(
            "diffusion_denoise", core_parameters=("guidance_scale",)
        ),
        "diffusion_decode": contract_lib.diffusion_inputs("diffusion_decode"),
    }
    continuation = contract_lib.state_view("state_pool", layout.row_bytes)
    diff_contracts = contract_lib.graph_contracts(
        diff_sigs,
        diff_input_map,
        continuation=continuation,
        rows=1,
        outputs=graph_outputs,
    )

    vision_cap = (
        dict(
            features_per_request=features_per_request,
            max_images=VISION_MAX_IMAGES,
            patches_per_feature=VISION_PATCHES_PER_FEATURE,
            patch_capacities=list(resolved_patch_caps),
            patch_features=VISION_PATCH_FEATURES,
            feature_slots=image_slots,
        )
        if enable_vision
        else contract_lib.disabled_vision()
    )
    model_contract = contract_lib.model_contract(
        vocabulary=0,
        input_vocabulary=vocab_size,
        vision=vision_cap,
        page_tokens=0,
        page_tables=(),
        regions=(),
        graphs=[*vision_contracts, *diff_contracts],
        frontend=_wan22_frontend_contract(
            enable_vision=enable_vision,
            image_id=image_id,
        ),
        core_parameters=[
            contract_lib.core_parameter(
                "guidance_scale",
                default=DEFAULT_GUIDANCE_SCALE,
                minimum=MIN_GUIDANCE_SCALE,
                maximum=MAX_GUIDANCE_SCALE,
            )
        ],
        iteration_bounds=contract_lib.iteration_bounds(
            default_steps=params.steps,
            min_steps=MIN_STEPS,
            max_steps=MAX_STEPS,
        ),
    )

    identity = _wan22_identity(
        model_id=model_id,
        variants=variants,
        quantization=params.quantization,
        vae_tiling=params.vae_tiling,
        enable_vision=enable_vision,
        patch_capacities=resolved_patch_caps,
        text_buckets=resolved_text_buckets,
        default_steps=params.steps,
    )
    server_config = zero_kv_media_server_config(
        model_id=model_id,
        identity=identity,
        model_contract=model_contract,
        max_sequence_tokens=max_input_tokens,
        state_rows=slots,
        frontend=frontend,
        assets=assets,
        max_active=config.max_active,
        served_names=(served_model_name,),
        reserve_bytes=NVENC_RESERVE_BYTES,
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
        "quantization": params.quantization,
        "vae_tiling": params.vae_tiling,
        "state_rows": slots,
        "state_row_bytes": layout.row_bytes,
        "continuation_bytes": arena.backing.nbytes,
        "vision_feature_slots": image_slots,
        "vision_ref_bytes": 0 if vision_state is None else vision_state.ref_latents.nbytes,
        "nv12_output_bytes": sum(t.nbytes for t in buffers.nv12_outputs.values()),
        "completion_output_bytes": buffers.completion_records.nbytes,
        "graphs": len(graphs),
        "video_variants": [v.label for v in variants],
        "text_buckets": list(resolved_text_buckets),
        "vision_patch_capacities": list(resolved_patch_caps),
        "free_device_bytes": free_bytes,
        "total_device_bytes": total_bytes,
        "headroom_bytes": max(config.headroom_bytes, NVENC_RESERVE_BYTES),
    }

    session = DiffusionSession()
    session.freeze()
    rebuild_weights = declare_wan22_ti2v_weights(
        text_encoder.encoder,
        transformer,
        vae,
        include_vae_encoder=enable_vision,
    )

    export_zero_ranges = buffers.zero_ranges()
    if mxfp8_pool is not None:
        export_zero_ranges = export_zero_ranges + storage_ranges((mxfp8_pool.buffer,))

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
        export_zero_ranges=export_zero_ranges,
        rebuild_weights=rebuild_weights,
        resources=(
            buffers,
            mxfp8_pool,
            text_encoder,
            transformer,
            vae,
            text_stage,
            vision_encoders,
            denoise_modules,
            decode_modules,
            forwards,
            stream,
            graph_pool,
            session,
        ),
    )


def prepare(
    snapshot: str | Path,
    config: PreparationConfig,
    *,
    progress: Any = None,
    core_storage: Any = None,
    model_id: str = "Wan-AI/Wan2.2-TI2V-5B-Diffusers",
    served_model_name: str = RECIPE.served_model_name,
) -> PreparedModel:
    """Load `Wan-AI/Wan2.2-TI2V-5B-Diffusers` from `snapshot` and capture its CUDA graphs."""
    snapshot_path = Path(snapshot)
    scheduler_config: dict[str, Any] | None = None
    sched_cfg_path = snapshot_path / "scheduler" / "scheduler_config.json"
    if sched_cfg_path.is_file():
        scheduler_config = json.loads(sched_cfg_path.read_text(encoding="utf-8"))

    text_encoder = UMT5EncoderModel.from_pretrained(
        snapshot_path,
        subfolder="text_encoder",
        dtype=config.dtype,
    )
    transformer = WanTransformer3DModel.from_pretrained(
        snapshot_path,
        subfolder="transformer",
        torch_dtype=config.dtype,
    )
    vae = AutoencoderKLWan.from_pretrained(
        snapshot_path,
        subfolder="vae",
        torch_dtype=config.dtype,
    )
    tokenizer_dir = snapshot_path / "tokenizer"

    return prepare_from_modules(
        text_encoder=text_encoder,
        transformer=transformer,
        vae=vae,
        tokenizer_dir=tokenizer_dir,
        config=config,
        model_id=model_id,
        served_model_name=served_model_name,
        core_storage=core_storage,
        scheduler_config=scheduler_config,
        progress=progress,
    )
