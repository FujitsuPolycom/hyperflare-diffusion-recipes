# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Z-Image-Turbo single-GPU text-to-image recipe declaration.

Imports no GPU, PyTorch, or Diffusers modules so CLI help, resolution, and
memory planning run offline without a CUDA runtime.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from types import MappingProxyType

from ignition.declaration import Checkpoint, RankCosts, RankUsage, Recipe
from ignition.errors import UsageError
from ignition.parameters import ParameterContext, ParameterScope, RecipeParameters, param
from ignition.preparation.bootstrap import common_preparation_kwargs

from hyperflare_diffusion_recipes.parameters import (
    PROMPT_ENCODER_JINJA,
    DiffusionResolutionsParameters,
    align_up,
    estimate_diffusion_state_row_bytes,
)

DEFAULT_RESOLUTIONS = "1024x1024,1280x720,720x1280,1536x1024,1024x1536"
DEFAULT_STEPS = 8
DEFAULT_SHIFT = 3.0
CANVAS_MULTIPLE = 16
VAE_SPATIAL_COMPRESSION = 8
PATCH_SIZE = 2
SEQ_MULTI_OF = 32
LATENT_CHANNELS = 16
TEXT_EMBED_DIM = 2560
DEFAULT_MAX_TEXT_TOKENS = 512
MAX_TEXT_TOKENS = 1024
DEFAULT_WEIGHT_QUANT = "bf16"
WEIGHT_QUANT_CHOICES: tuple[str, ...] = ("bf16", "q4_0", "q4_g128")
DEFAULT_VAE_DTYPE = "bfloat16"
VAE_DTYPE_CHOICES: tuple[str, ...] = ("bfloat16", "float32")
DEFAULT_ATTENTION_BACKEND = "sdpa"
ATTENTION_BACKEND_CHOICES: tuple[str, ...] = ("sdpa", "sage")

# Exact safetensors bytes in Tongyi-MAI/Z-Image-Turbo:
# text_encoder (8,044,982,000) + transformer (24,619,690,888) + vae (167,666,902).
_Z_IMAGE_TURBO_STORED_BYTES = 32_832_339_790
# Single-GPU BF16 resident weights after dropping Qwen3 final layer/norm and VAE encoder.
_Z_IMAGE_TURBO_DEVICE_BYTES = 32_600_000_000

# Exact SM87 Q4_0 / Q4_G128 resident weight breakdown for Tongyi-MAI/Z-Image-Turbo:
# - ZImageTransformer2DModel (30 main + 2 noise_refiner + 2 context_refiner blocks quantized;
#   all_x_embedder, all_final_layer, t_embedder, cap_embedder, norms, biases in BF16):
#   3,480,643,712 B in Q4_0; 3,192,735,872 B in Q4_G128.
# - Qwen3-4B layers 0..34 (quantized attention/MLP linears + BF16 norms; layer 35 and final norm dropped):
#   1,987,345,920 B in Q4_0; 1,821,765,120 B in Q4_G128.
# - Qwen3-4B embed_tokens (151,936 x 2,560) in Q4_0: 218,787,840 B.
# - AutoencoderKL decoder (encoder dropped): 99,090,950 B in BF16 (198,181,900 B in FP32).
_Z_IMAGE_TURBO_DIT_Q4_BYTES = 3_480_643_712
_Z_IMAGE_TURBO_TEXT_LAYERS_Q4_BYTES = 1_987_345_920
_Z_IMAGE_TURBO_DIT_Q4G128_BYTES = 3_192_735_872
_Z_IMAGE_TURBO_TEXT_LAYERS_Q4G128_BYTES = 1_821_765_120
_Z_IMAGE_TURBO_EMBED_Q4_BYTES = 218_787_840
_Z_IMAGE_TURBO_VAE_DECODER_BF16_BYTES = 99_090_950
_Z_IMAGE_TURBO_VAE_DECODER_FP32_BYTES = 198_181_900
_Z_IMAGE_TURBO_Q4_GRAPH_OVERHEAD_BYTES = 160 << 20

# Worst-case default slot row size at 1536x1024 (6,144 packed 2x2 patches of 16 channels = 64 FP32 values)
# plus 512 BF16 prompt embedding vectors of width 2,560.
_DEFAULT_MAX_PATCH_TOKENS = (1536 // CANVAS_MULTIPLE) * (1024 // CANVAS_MULTIPLE)
_PATCH_DIM = PATCH_SIZE * PATCH_SIZE * LATENT_CHANNELS
_DEFAULT_STATE_ROW_BYTES = estimate_diffusion_state_row_bytes(
    prompt_shape=(DEFAULT_MAX_TEXT_TOKENS, TEXT_EMBED_DIM),
    latent_shape=(_DEFAULT_MAX_PATCH_TOKENS, _PATCH_DIM),
    prompt_dtype="bfloat16",
    latent_dtype="float32",
)


@dataclass(frozen=True)
class ZImageTurboParameters(RecipeParameters):
    """Preparation parameters for single-GPU Z-Image-Turbo text-to-image serving."""

    resolutions: DiffusionResolutionsParameters = DiffusionResolutionsParameters(
        catalog=DEFAULT_RESOLUTIONS,
        spatial_multiple=CANVAS_MULTIPLE,
        min_side=256,
        max_side=2048,
    )
    steps: int = param(
        DEFAULT_STEPS,
        flag="--steps",
        group="diffusion options",
        metavar="N",
        value_type=int,
        min_value=1,
        max_value=50,
        manifest_key="diffusion_steps",
        dict_key="diffusion_steps",
        scope=ParameterScope.COMBINE,
        repro_always=True,
        help="number of rectified-flow Euler denoising steps (default: 8 for Z-Image-Turbo)",
        status_label=lambda v: f"steps {v}",
    )
    max_text_tokens: int = param(
        DEFAULT_MAX_TEXT_TOKENS,
        flag="--max-text-tokens",
        group="diffusion options",
        metavar="N",
        value_type=int,
        min_value=SEQ_MULTI_OF,
        max_value=MAX_TEXT_TOKENS,
        multiple_of=SEQ_MULTI_OF,
        manifest_key="max_text_tokens",
        dict_key="max_text_tokens",
        scope=ParameterScope.COMBINE,
        repro_always=True,
        help="maximum chat-templated prompt tokens encoded by Qwen3 penultimate layer",
        status_label=lambda v: f"max text tokens {v}",
    )
    weight_quant: str = param(
        DEFAULT_WEIGHT_QUANT,
        flag="--weight-quant",
        group="diffusion options",
        metavar="MODE",
        choices=WEIGHT_QUANT_CHOICES,
        manifest_key="weight_quant",
        dict_key="weight_quant",
        scope=ParameterScope.COMBINE,
        repro_always=True,
        help="transformer and text-encoder linear weight format: bf16 (default), q4_0 (SM87 4-bit g32), or q4_g128 (SM87 4-bit g128 INT8 TC)",
        status_label=lambda v: f"weight quant {v}",
    )
    vae_dtype: str = param(
        DEFAULT_VAE_DTYPE,
        flag="--vae-dtype",
        group="diffusion options",
        metavar="DTYPE",
        choices=VAE_DTYPE_CHOICES,
        manifest_key="vae_dtype",
        dict_key="vae_dtype",
        scope=ParameterScope.COMBINE,
        repro_always=True,
        help="AutoencoderKL VAE decoder weight and activation dtype: bfloat16 (default) or float32",
        status_label=lambda v: f"vae {v}",
    )
    attention_backend: str = param(
        DEFAULT_ATTENTION_BACKEND,
        flag="--attention-backend",
        group="diffusion options",
        metavar="BACKEND",
        choices=ATTENTION_BACKEND_CHOICES,
        manifest_key="attention_backend",
        dict_key="attention_backend",
        scope=ParameterScope.COMBINE,
        repro_always=True,
        help="DiT attention backend: sdpa (default) or sage (SM87 SageAttention v1 for S>=4096 with SDPA fallback)",
        status_label=lambda v: f"attn {v}" if v != DEFAULT_ATTENTION_BACKEND else "",
    )
    shift: float = param(
        DEFAULT_SHIFT,
        cli=False,
        value_type=float,
        manifest_key="flow_shift",
        dict_key="flow_shift",
        scope=ParameterScope.COMBINE,
    )
    # ZImagePipeline formats prompts with Qwen3's chat template (add_generation_prompt=True, enable_thinking=True).
    prompt_encoder: str = param(
        PROMPT_ENCODER_JINJA,
        cli=False,
        manifest_key="prompt_encoder",
        dict_key="prompt_encoder",
        scope=ParameterScope.COMBINE,
    )

    def validate(self, context: ParameterContext) -> None:
        super().validate(context)
        if self.weight_quant not in WEIGHT_QUANT_CHOICES:
            raise UsageError(
                f"z-image-turbo weight_quant must be one of {WEIGHT_QUANT_CHOICES}, got {self.weight_quant!r}"
            )
        if self.vae_dtype not in VAE_DTYPE_CHOICES:
            raise UsageError(
                f"z-image-turbo vae_dtype must be one of {VAE_DTYPE_CHOICES}, got {self.vae_dtype!r}"
            )
        if self.attention_backend not in ATTENTION_BACKEND_CHOICES:
            raise UsageError(
                f"z-image-turbo attention_backend must be one of {ATTENTION_BACKEND_CHOICES}, "
                f"got {self.attention_backend!r}"
            )

    def adjust_weights_bytes(self, weights_bytes: int, context: ParameterContext) -> int:
        """Adjust planned resident weight bytes for quantized linears and VAE dtype."""
        del context
        if self.weight_quant in ("q4_0", "q4_g128"):
            vae_bytes = (
                _Z_IMAGE_TURBO_VAE_DECODER_BF16_BYTES
                if self.vae_dtype == "bfloat16"
                else _Z_IMAGE_TURBO_VAE_DECODER_FP32_BYTES
            )
            dit_bytes = (
                _Z_IMAGE_TURBO_DIT_Q4G128_BYTES
                if self.weight_quant == "q4_g128"
                else _Z_IMAGE_TURBO_DIT_Q4_BYTES
            )
            text_bytes = (
                _Z_IMAGE_TURBO_TEXT_LAYERS_Q4G128_BYTES
                if self.weight_quant == "q4_g128"
                else _Z_IMAGE_TURBO_TEXT_LAYERS_Q4_BYTES
            )
            return dit_bytes + text_bytes + _Z_IMAGE_TURBO_EMBED_Q4_BYTES + vae_bytes

        adjusted = weights_bytes
        if self.vae_dtype == "float32":
            adjusted += _Z_IMAGE_TURBO_VAE_DECODER_FP32_BYTES - _Z_IMAGE_TURBO_VAE_DECODER_BF16_BYTES
        return adjusted

    def adjust_rank_costs(self, costs: RankCosts, context: ParameterContext) -> RankCosts:
        """Adjust per-slot state row bytes and shared graph pool bytes for configured canvases."""
        del context
        parsed = self.resolutions.parsed()
        max_patches = max(
            (res.width // CANVAS_MULTIPLE) * (res.height // CANVAS_MULTIPLE)
            for res in parsed
        )
        state_row_bytes = estimate_diffusion_state_row_bytes(
            prompt_shape=(self.max_text_tokens, TEXT_EMBED_DIM),
            latent_shape=(max_patches, _PATCH_DIM),
            prompt_dtype="bfloat16",
            latent_dtype="float32",
        )
        if self.weight_quant not in ("q4_0", "q4_g128"):
            return replace(costs, state_row_bytes=state_row_bytes)

        max_pixels = max(res.width * res.height for res in parsed)
        vae_elem_bytes = 2 if self.vae_dtype == "bfloat16" else 4
        # Feathered tiled VAE decoder (32-latent = 256px tiles) caps peak feature maps.
        tile_pixels = min(max_pixels, 256 * 256)
        vae_peak_bytes = tile_pixels * 128 * vae_elem_bytes * 4 + max_pixels * 16
        denoise_peak_bytes = (max_patches + self.max_text_tokens) * 96 * 1024
        rgb_outputs_bytes = sum(res.width * res.height * 3 for res in parsed)
        graph_bytes = align_up(
            max(vae_peak_bytes, denoise_peak_bytes) + rgb_outputs_bytes + _Z_IMAGE_TURBO_Q4_GRAPH_OVERHEAD_BYTES,
            1 << 20,
        )
        return replace(costs, state_row_bytes=state_row_bytes, graph_bytes=graph_bytes)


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
    """Prepare captured ENCODE, DENOISE, and DECODE graphs for Z-Image-Turbo."""
    from .bootstrap import PreparationConfig, prepare as prepare_model

    if plan.world_size != 1 or ranks is not None:
        raise ValueError("Z-Image-Turbo preparation supports one local GPU")
    kwargs = common_preparation_kwargs(
        plan, compile_forwards=compile_forwards, kernel_cache=kernel_cache, retain_graphs=retain_graphs
    )
    config = PreparationConfig(**kwargs)
    return prepare_model(snapshot, config, progress=progress, core_storage=core_storage)


def usage(prepared):
    """Report single-rank device memory usage after preparation."""
    return (RankUsage(prepared.memory_report["pages"], prepared.memory_report["free_device_bytes"]),)


RECIPE = Recipe(
    name="z_image_turbo",
    served_model_name="Z-Image-Turbo",
    prepare=prepare,
    usage=usage,
    sampling_defaults=None,
    checkpoints=(
        Checkpoint(
            alias="z-image-turbo",
            repository="Tongyi-MAI/Z-Image-Turbo",
            revision="f332072aa78be7aecdf3ee76d5c247082da564a6",
            architecture="ZImagePipeline",
            stored_bytes=_Z_IMAGE_TURBO_STORED_BYTES,
            device_bytes=_Z_IMAGE_TURBO_DEVICE_BYTES,
        ),
    ),
    context=MAX_TEXT_TOKENS,
    page_tokens=0,
    parameters=ZImageTurboParameters(
        max_concurrency=4,
        max_concurrency_limit=16,
        prefill_chunk=DEFAULT_MAX_TEXT_TOKENS,
    ),
    ranks=MappingProxyType(
        {
            1: RankCosts(state_row_bytes=_DEFAULT_STATE_ROW_BYTES, page_bytes=0, graph_bytes=4 << 30),
        }
    ),
)
