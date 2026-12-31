# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Wan2.2-TI2V-5B single-GPU text-to-video and image-to-video (`/v1/videos`) recipe declaration.

Imports no GPU, PyTorch, or Diffusers modules so CLI help, resolution, and
memory planning run offline without a CUDA runtime.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType

from ignition.declaration import Checkpoint, RankCosts, RankUsage, Recipe
from ignition.errors import UsageError
from ignition.parameters import (
    ParameterContext,
    ParameterScope,
    RecipeParameters,
    VisionParameters,
    param,
)
from ignition.preparation.bootstrap import common_preparation_kwargs

from hyperflare_diffusion_recipes.parameters import (
    PROMPT_ENCODER_JINJA,
    DiffusionVideoVariantsParameters,
    VideoVariant,
    estimate_diffusion_state_row_bytes,
)

# Native 32-aligned 24 fps video variants (49 frames = 2.04 s at 24 fps):
# - 832x480x49 and 480x832x49 share 13 * 15 * 26 = 5,070 3-D latent patch tokens.
# - 1280x704x49 and 704x1280x49 share 13 * 22 * 40 = 11,440 3-D latent patch tokens.
DEFAULT_VIDEO_VARIANTS = "832x480x49,480x832x49,1280x704x49,704x1280x49"
VIDEO_FPS = 24
DEFAULT_STEPS = 30
MIN_STEPS = 1
MAX_STEPS = 50
DEFAULT_FLOW_SHIFT = 5.0
DEFAULT_GUIDANCE_SCALE = 5.0
MIN_GUIDANCE_SCALE = 1.0
MAX_GUIDANCE_SCALE = 15.0

CANVAS_MULTIPLE = 32
VAE_SPATIAL_COMPRESSION = 16
VAE_TEMPORAL_COMPRESSION = 4
PATCH_SIZE: tuple[int, int, int] = (1, 2, 2)
SPATIAL_PATCH_STRIDE = VAE_SPATIAL_COMPRESSION * PATCH_SIZE[1]  # 32 px per DiT token.
LATENT_CHANNELS = 48
PACKED_LATENT_DIM = LATENT_CHANNELS * PATCH_SIZE[0] * PATCH_SIZE[1] * PATCH_SIZE[2]  # 192.
TEXT_EMBED_DIM = 4096
MAX_TEXT_SEQ_LEN = 512

DEFAULT_QUANTIZATION = "bf16"
QUANTIZATION_CHOICES: tuple[str, ...] = ("bf16", "mxfp8")

# Hardware NVENC transient VRAM headroom matching Helios runtime_core::memory.
NVENC_RESERVE_BYTES = 256 << 20

# Input token capacities accepted by `DIFFUSION_ENCODE`:
# On I2V requests (`MaxSidePatchMerge` 16x16 patches with 2x2 merge up to max_image_size = 1280),
# an image expands to at most 40 * (40 + 1) = 1,640 row-broken tokens plus <= 512 text tokens.
INPUT_TEXT_BUCKETS: tuple[int, ...] = (128, 512, 2304)
MAX_INPUT_TOKENS = 2304

# Vision preprocessing geometry (`MaxSidePatchMerge` + `RowBroken`, 16x16 CHW patches in [-1, 1]).
VISION_PATCH_SIZE = 16
VISION_SPATIAL_MERGE_SIZE = 2
VISION_PATCHES_PER_FEATURE = VISION_SPATIAL_MERGE_SIZE * VISION_SPATIAL_MERGE_SIZE  # 4.
VISION_MAX_IMAGE_SIZE = 1280
VISION_PATCH_FEATURES = 3 * VISION_PATCH_SIZE * VISION_PATCH_SIZE  # 768.
VISION_PATCH_CAPACITIES: tuple[int, ...] = (1024, 3584, 6400)
VISION_FEATURES_PER_REQUEST = 1600
VISION_MAX_IMAGES = 1

# Atomic UMT5 sentinel tokens used for row-broken I2V image spans (never appear in natural prompts).
WAN_IMAGE_TOKEN = "<extra_id_0>"
WAN_IMAGE_BREAK_TOKEN = "<extra_id_1>"
WAN_IMAGE_END_TOKEN = "<extra_id_2>"

# Jinja template rendering T2V user prompts as `<prompt></s>` (matching `T5TokenizerFast(...,
# add_special_tokens=True)`) and I2V edit prompts as `<extra_id_0><prompt></s>` for row-broken
# vision expansion followed by on-device visual-token stripping inside `DIFFUSION_ENCODE`.
WAN22_TI2V_CHAT_TEMPLATE = (
    "{%- for message in messages -%}"
    "{%- if message.content is string -%}"
    "{{- message.content ~ '</s>' -}}"
    "{%- else -%}"
    "{%- for item in message.content -%}"
    "{%- if item.type == 'image_url' or item.type == 'image' or 'image' in item or 'image_url' in item -%}"
    "{{- '" + WAN_IMAGE_TOKEN + "' -}}"
    "{%- elif 'text' in item -%}"
    "{{- item.text ~ '</s>' -}}"
    "{%- endif -%}"
    "{%- endfor -%}"
    "{%- endif -%}"
    "{%- endfor -%}"
)

# Canonical Wan2.2 negative prompt from the Wan-AI/Wan2.2-TI2V-5B-Diffusers model card.
DEFAULT_WAN_NEGATIVE_PROMPT = (
    "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，"
    "低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，"
    "毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走"
)


def video_variant_patch_tokens(variant: VideoVariant) -> int:
    """Return the 3-D DiT patch-token count `T_lat * (H // 32) * (W // 32)` for `variant`."""
    t_lat = (variant.frames - 1) // VAE_TEMPORAL_COMPRESSION + 1
    pph = variant.height // SPATIAL_PATCH_STRIDE
    ppw = variant.width // SPATIAL_PATCH_STRIDE
    return t_lat * pph * ppw


def video_variant_spatial_patches(variant: VideoVariant) -> int:
    """Return the single-frame spatial patch count `(H // 32) * (W // 32)` for `variant`."""
    return (variant.height // SPATIAL_PATCH_STRIDE) * (variant.width // SPATIAL_PATCH_STRIDE)


# Default catalog maximums (`1280x704x49` -> 11,440 3-D patch tokens, 880 single-frame tokens).
_DEFAULT_MAX_PATCH_TOKENS = 11_440
_DEFAULT_MAX_SPATIAL_PATCHES = 880

# Stored safetensors bytes in Wan-AI/Wan2.2-TI2V-5B-Diffusers (`b8fff7315c768468a5333511427288870b2e9635`):
# FP32 transformer (20,011,466,816 B) + BF16 text_encoder (11,364,264,576 B) + FP32 vae (2,818,801,200 B).
_WAN22_TI2V_STORED_BYTES = 34_194_532_592
# Resident BF16 device weights after converting FP32 transformer and 3-D VAE shards to BF16:
# UMT5-XXL (~10.58 GiB) + 5B DiT (~9.33 GiB) + 3-D causal VAE (~1.31 GiB) = ~21.22 GiB (~22.85 GB).
_WAN22_TI2V_BF16_DEVICE_BYTES = 22_850_000_000

_DEFAULT_STATE_ROW_BYTES = estimate_diffusion_state_row_bytes(
    prompt_shape=(MAX_TEXT_SEQ_LEN, TEXT_EMBED_DIM),
    latent_shape=(_DEFAULT_MAX_PATCH_TOKENS, PACKED_LATENT_DIM),
    prompt_dtype="bfloat16",
    latent_dtype="float32",
    extra_regions=(
        ("last_sample", (_DEFAULT_MAX_PATCH_TOKENS, PACKED_LATENT_DIM), "float32"),
        ("model_output_0", (_DEFAULT_MAX_PATCH_TOKENS, PACKED_LATENT_DIM), "float32"),
        ("model_output_1", (_DEFAULT_MAX_PATCH_TOKENS, PACKED_LATENT_DIM), "float32"),
        ("ref_first_frame", (_DEFAULT_MAX_SPATIAL_PATCHES, PACKED_LATENT_DIM), "bfloat16"),
        ("has_ref_image", (1,), "int32"),
    ),
)


@dataclass(frozen=True)
class Wan22TI2VParameters(RecipeParameters):
    """Preparation parameters for single-GPU Wan2.2-TI2V-5B `/v1/videos` serving."""

    video_variants: DiffusionVideoVariantsParameters = DiffusionVideoVariantsParameters(
        catalog=DEFAULT_VIDEO_VARIANTS,
        spatial_multiple=CANVAS_MULTIPLE,
        min_side=128,
        max_side=1920,
        temporal_stride=VAE_TEMPORAL_COMPRESSION,
        min_frames=5,
        max_frames=121,
    )
    steps: int = param(
        DEFAULT_STEPS,
        flag="--steps",
        group="diffusion options",
        metavar="N",
        value_type=int,
        min_value=MIN_STEPS,
        max_value=MAX_STEPS,
        manifest_key="diffusion_steps",
        dict_key="diffusion_steps",
        scope=ParameterScope.COMBINE,
        repro_always=True,
        help="default UniPC-BH2 denoising steps for video generation (default: 30; runtime range 1..=50)",
        status_label=lambda v: f"steps {v}",
    )
    quantization: str = param(
        DEFAULT_QUANTIZATION,
        flag="--quantization",
        group="diffusion options",
        metavar="MODE",
        choices=QUANTIZATION_CHOICES,
        manifest_key="quantization",
        dict_key="quantization",
        scope=ParameterScope.COMBINE,
        repro_always=True,
        help="UMT5 and DiT linear weight format: bf16 (default, 96 GB GPUs) or mxfp8 (32 GB RTX 5090)",
        status_label=lambda v: f"quantization {v}",
    )
    vae_tiling: bool = param(
        False,
        flag="--vae-tiling",
        group="diffusion options",
        manifest_key="vae_tiling",
        dict_key="vae_tiling",
        scope=ParameterScope.COMBINE,
        repro_always=False,
        help="enable spatial tiling in AutoencoderKLWan 3-D decode to bound peak scratch VRAM",
    )
    vision: VisionParameters = VisionParameters()
    prompt_encoder: str = param(
        PROMPT_ENCODER_JINJA,
        cli=False,
        manifest_key="prompt_encoder",
        dict_key="prompt_encoder",
        scope=ParameterScope.COMBINE,
    )

    def validate(self, context: ParameterContext) -> None:
        super().validate(context)
        if not MIN_STEPS <= self.steps <= MAX_STEPS:
            raise UsageError(f"wan2.2-ti2v-5b steps must lie in [{MIN_STEPS}, {MAX_STEPS}], got {self.steps}")
        if self.quantization not in QUANTIZATION_CHOICES:
            raise UsageError(
                f"wan2.2-ti2v-5b quantization must be one of {QUANTIZATION_CHOICES}, got {self.quantization!r}"
            )
        if self.prompt_encoder != PROMPT_ENCODER_JINJA:
            raise UsageError(
                f"wan2.2-ti2v-5b requires prompt_encoder={PROMPT_ENCODER_JINJA!r}, got {self.prompt_encoder!r}"
            )


def prepare(
    snapshot,
    plan,
    *,
    compile_forwards,
    kernel_cache,
    progress,
    retain_graphs=False,
    core_storage=None,
    ranks=None,
):
    """Prepare captured VISION, ENCODE, DENOISE, and DECODE graphs for Wan2.2-TI2V-5B."""
    from .bootstrap import PreparationConfig
    from .bootstrap import prepare as prepare_model

    if plan.world_size != 1 or ranks is not None:
        raise ValueError("Wan2.2-TI2V-5B preparation supports one local GPU")
    kwargs = common_preparation_kwargs(
        plan, compile_forwards=compile_forwards, kernel_cache=kernel_cache, retain_graphs=retain_graphs
    )
    config = PreparationConfig(**kwargs)
    return prepare_model(
        snapshot,
        config,
        progress=progress,
        core_storage=core_storage,
        model_id=plan.checkpoint.repository,
        served_model_name=plan.checkpoint.served_model_name or RECIPE.served_model_name,
    )


def usage(prepared):
    """Report single-rank device memory usage after preparation."""
    return (RankUsage(prepared.memory_report["pages"], prepared.memory_report["free_device_bytes"]),)


RECIPE = Recipe(
    name="wan22_ti2v",
    served_model_name="Wan2.2-TI2V-5B",
    prepare=prepare,
    usage=usage,
    sampling_defaults=None,
    checkpoints=(
        Checkpoint(
            alias="wan2.2-ti2v-5b",
            repository="Wan-AI/Wan2.2-TI2V-5B-Diffusers",
            revision="b8fff7315c768468a5333511427288870b2e9635",
            architecture="WanTransformer3DModel",
            stored_bytes=_WAN22_TI2V_STORED_BYTES,
            device_bytes=_WAN22_TI2V_BF16_DEVICE_BYTES,
            served_model_name="Wan2.2-TI2V-5B",
        ),
    ),
    context=MAX_INPUT_TOKENS,
    page_tokens=0,
    parameters=Wan22TI2VParameters(
        max_concurrency=2,
        max_concurrency_limit=8,
        prefill_chunk=MAX_INPUT_TOKENS,
        vision=VisionParameters(),
    ),
    ranks=MappingProxyType(
        {
            1: RankCosts(
                state_row_bytes=_DEFAULT_STATE_ROW_BYTES,
                page_bytes=0,
                graph_bytes=5 << 30,
                vision_bytes=24 << 20,
                vision_slot_bytes=2 << 20,
            ),
        }
    ),
    max_images=VISION_MAX_IMAGES,
    image_bytes=32 << 20,
)
