# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""ACE-Step v1.5 XL Turbo single-GPU 48 kHz stereo text-to-music recipe declaration.

Imports no GPU, PyTorch, Diffusers, Transformers, Triton, or `b12x` modules so
CLI help, checkpoint resolution, and memory planning run offline without a CUDA
runtime.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Any

from ignition.declaration import Checkpoint, RankCosts, RankUsage, Recipe
from ignition.errors import UsageError
from ignition.parameters import ParameterContext, ParameterScope, RecipeParameters, param
from ignition.preparation.bootstrap import common_preparation_kwargs

from hyperflare_diffusion_recipes.parameters import (
    PROMPT_ENCODER_JINJA,
    estimate_diffusion_state_row_bytes,
)

SAMPLE_RATE = 48_000
AUDIO_CHANNELS = 2
VAE_HOP_LENGTH = 1920  # math.prod([2, 4, 4, 6, 10]) -> 48,000 / 1,920 = 25 Hz latent rate.
LATENTS_PER_SECOND = SAMPLE_RATE // VAE_HOP_LENGTH  # 25 frames/s.
ACOUSTIC_HIDDEN_DIM = 64
PATCH_SIZE = 2
CONDITION_HIDDEN_SIZE = 2048
TIMBRE_FIX_FRAMES = 30 * LATENTS_PER_SECOND  # 750 frames (30 s reference silence window).

MAX_SFT_TEXT_TOKENS = 256
MAX_LYRIC_TOKENS = 2048

DEFAULT_DURATION_SECONDS = 30
DEFAULT_DURATIONS = "30"
MIN_DURATION_SECONDS = 2
MAX_DURATION_SECONDS = 120
DURATION_MULTIPLE = 2

DEFAULT_STEPS = 8
MIN_STEPS = 1
MAX_STEPS = 32

DEFAULT_SHIFT = 3.0
MIN_SHIFT = 1.0
MAX_SHIFT = 10.0

TEXT_BUCKET_MULTIPLE = 64
DEFAULT_MAX_TEXT_TOKENS = 1024
MAX_TEXT_TOKENS = 2304  # 256 SFT text tokens + 2,048 lyric tokens (64-aligned).
COND_TOKEN_SLACK = 32

DEFAULT_QUANTIZATION = "bf16"
QUANTIZATION_CHOICES: tuple[str, ...] = ("bf16", "mxfp8")

DEFAULT_DIT_INSTRUCTION = "Fill the audio semantic mask based on the given conditions:"


def parse_durations(
    spec: str,
    *,
    multiple: int = DURATION_MULTIPLE,
    min_seconds: int = MIN_DURATION_SECONDS,
    max_seconds: int = MAX_DURATION_SECONDS,
) -> tuple[int, ...]:
    """Parse and validate a comma-separated catalog of unique even integer durations in seconds.

    Even integer seconds ensure `latent_frames = duration_s * 25` is divisible by
    `AceStepTransformer1DModel`'s temporal `patch_size = 2`.
    """
    if not isinstance(spec, str) or not spec.strip():
        raise UsageError("durations must be a non-empty comma-separated list of even integer seconds")
    seen: set[int] = set()
    parsed: list[int] = []
    for raw in spec.split(","):
        token = raw.strip()
        if not token:
            raise UsageError(f"empty entry in duration list {spec!r}")
        if token.endswith("s") and token[:-1].isdigit():
            token = token[:-1]
        if not token.isdigit():
            raise UsageError(
                f"invalid duration {raw!r} in {spec!r}; expected an even integer number of seconds in "
                f"[{min_seconds}, {max_seconds}]"
            )
        seconds = int(token)
        if seconds < min_seconds or seconds > max_seconds:
            raise UsageError(
                f"duration {seconds}s is outside supported bounds [{min_seconds}, {max_seconds}]"
            )
        if seconds % multiple != 0:
            raise UsageError(
                f"duration {seconds}s must be divisible by {multiple} so 25 Hz latent frames divide by patch_size=2"
            )
        if seconds not in seen:
            seen.add(seconds)
            parsed.append(seconds)
    return tuple(parsed)


def format_durations(durations: tuple[int, ...]) -> str:
    """Format validated integer second durations into a canonical comma-separated string."""
    return ",".join(str(d) for d in durations)


def max_conditioning_tokens(max_text_tokens: int) -> int:
    """Return the static packed conditioning capacity (`lyric + timbre + text`) for `max_text_tokens`."""
    if type(max_text_tokens) is not int or max_text_tokens <= 0:
        raise ValueError(f"max_text_tokens must be a positive integer, got {max_text_tokens!r}")
    return max_text_tokens + COND_TOKEN_SLACK


def estimate_acestep_state_row_bytes(
    *,
    max_duration_s: int = DEFAULT_DURATION_SECONDS,
    max_text_tokens: int = DEFAULT_MAX_TEXT_TOKENS,
    cond_hidden_size: int = CONDITION_HIDDEN_SIZE,
    acoustic_dim: int = ACOUSTIC_HIDDEN_DIM,
    latents_per_second: int = LATENTS_PER_SECOND,
) -> int:
    """Compute the 256-byte-aligned `STATE_ROWS` stride for one ACE-Step v1.5 request slot."""
    max_cond = max_conditioning_tokens(max_text_tokens)
    max_latent_frames = max_duration_s * latents_per_second
    return estimate_diffusion_state_row_bytes(
        prompt_shape=(max_cond, cond_hidden_size),
        latent_shape=(max_latent_frames, acoustic_dim),
        prompt_dtype="bfloat16",
        latent_dtype="float32",
    )


def build_acestep_chat_template(duration_s: int = DEFAULT_DURATION_SECONDS) -> str:
    """Build the Jinja prompt template matching `AceStepPipeline._format_prompt`.

    Formats the user prompt into ACE-Step 1.5's SFT text segment followed by the
    `<|im_end|>` separator (`151645` on Qwen3) and the dedicated lyrics segment
    (`# Languages\\nen\\n\\n# Lyric\\n{lyrics}<|endoftext|>`). Plain inputs treat
    the entire string as the musical style caption with empty lyrics; inputs
    containing `\\n[Lyrics]\\n`, `\\n# Lyric\\n`, or `\\nLyrics:\\n` (or starting
    with the corresponding header) split into style caption and lyrics.
    """
    if type(duration_s) is not int or duration_s <= 0:
        raise ValueError(f"duration_s must be a positive integer, got {duration_s!r}")
    return (
        "{%- for message in messages -%}"
        "{%- if loop.last -%}"
        '{%- set raw = message.content if message.content is string else "" -%}'
        '{%- if "\\n[Lyrics]\\n" in raw -%}'
        '{%- set parts = raw.split("\\n[Lyrics]\\n", 1) -%}'
        "{%- set caption = parts[0] -%}"
        "{%- set lyrics = parts[1] -%}"
        '{%- elif raw.startswith("[Lyrics]\\n") -%}'
        '{%- set caption = "" -%}'
        '{%- set lyrics = raw.split("[Lyrics]\\n", 1)[1] -%}'
        '{%- elif "\\n# Lyric\\n" in raw -%}'
        '{%- set parts = raw.split("\\n# Lyric\\n", 1) -%}'
        "{%- set caption = parts[0] -%}"
        "{%- set lyrics = parts[1] -%}"
        '{%- elif raw.startswith("# Lyric\\n") -%}'
        '{%- set caption = "" -%}'
        '{%- set lyrics = raw.split("# Lyric\\n", 1)[1] -%}'
        '{%- elif "\\nLyrics:\\n" in raw -%}'
        '{%- set parts = raw.split("\\nLyrics:\\n", 1) -%}'
        "{%- set caption = parts[0] -%}"
        "{%- set lyrics = parts[1] -%}"
        '{%- elif raw.startswith("Lyrics:\\n") -%}'
        '{%- set caption = "" -%}'
        '{%- set lyrics = raw.split("Lyrics:\\n", 1)[1] -%}'
        "{%- else -%}"
        "{%- set caption = raw -%}"
        '{%- set lyrics = "" -%}'
        "{%- endif -%}"
        '{{- "# Instruction\\n'
        + DEFAULT_DIT_INSTRUCTION
        + '\\n\\n# Caption\\n" -}}'
        "{{- caption -}}"
        '{{- "\\n\\n# Metas\\n- bpm: N/A\\n- timesignature: N/A\\n- keyscale: N/A\\n- duration: '
        + str(duration_s)
        + ' seconds\\n<|endoftext|>\\n<|im_end|># Languages\\nen\\n\\n# Lyric\\n" -}}'
        "{{- lyrics -}}"
        '{{- "<|endoftext|>" -}}'
        "{%- endif -%}"
        "{%- endfor -%}"
    )


ACESTEP_CHAT_TEMPLATE = build_acestep_chat_template(DEFAULT_DURATION_SECONDS)

# Exact safetensors bytes in ACE-Music/acestep-v15-xl-turbo-diffusers
# (revision 200ba991ae448051e14b0183157e35c2d27c9fb0):
# condition_encoder (1,218,676,312) + text_encoder (1,191,586,416)
# + transformer (8,337,861,576) + vae (337,431,388).
_ACESTEP_STORED_BYTES = 11_085_555_692

# Resident single-GPU BF16 weights after dropping unused AutoencoderOobleck.encoder
# (168,562,688 B) and folding weight_norm across AutoencoderOobleck.decoder
# (10,916,798,080 tensor bytes + persistent slab alignment headroom).
_ACESTEP_BF16_DEVICE_BYTES = 10_950_000_000

# Resident single-GPU device footprint when quantizing the 32 AceStepTransformerBlock
# attention and SwiGLU MLP projections to blockscaled MXFP8 while keeping Qwen3Model,
# AceStepConditionEncoder, DiT boundary/timestep projections, and OobleckDecoder in BF16.
_ACESTEP_MXFP8_DEVICE_BYTES = 7_020_000_000

_DEFAULT_STATE_ROW_BYTES = estimate_acestep_state_row_bytes()


@dataclass(frozen=True)
class AceStepParameters(RecipeParameters):
    """Preparation parameters for single-GPU ACE-Step v1.5 XL Turbo text-to-music serving."""

    durations: str = param(
        DEFAULT_DURATIONS,
        flag="--durations",
        group="diffusion options",
        metavar="SEC[,SEC...]",
        manifest_key="durations",
        dict_key="durations",
        scope=ParameterScope.COMBINE,
        repro_always=True,
        help="comma-separated even integer output audio durations in seconds (2..120, default: 30)",
        status_label=lambda v: f"durations {v}s",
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
        help="default rectified-flow Euler denoising steps (1..32, default: 8)",
        status_label=lambda v: f"steps {v}",
    )
    max_text_tokens: int = param(
        DEFAULT_MAX_TEXT_TOKENS,
        flag="--max-text-tokens",
        group="diffusion options",
        metavar="N",
        value_type=int,
        min_value=TEXT_BUCKET_MULTIPLE,
        max_value=MAX_TEXT_TOKENS,
        multiple_of=TEXT_BUCKET_MULTIPLE,
        manifest_key="max_text_tokens",
        dict_key="max_text_tokens",
        scope=ParameterScope.COMBINE,
        repro_always=True,
        help="maximum templated style-prompt and lyrics tokens per request",
        status_label=lambda v: f"max text tokens {v}",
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
        help="DiT transformer block linear weight format: bf16 (default) or mxfp8",
        status_label=lambda v: f"quantization {v}",
    )
    prompt_encoder: str = param(
        PROMPT_ENCODER_JINJA,
        cli=False,
        manifest_key="prompt_encoder",
        dict_key="prompt_encoder",
        scope=ParameterScope.COMBINE,
    )

    def parsed_durations(self) -> tuple[int, ...]:
        """Parse and validate configured even integer audio durations in seconds."""
        return parse_durations(self.durations)

    def validate(self, context: ParameterContext) -> None:
        super().validate(context)
        self.parsed_durations()
        if not MIN_STEPS <= self.steps <= MAX_STEPS:
            raise UsageError(
                f"acestep-v15-xl-turbo steps must be in [{MIN_STEPS}, {MAX_STEPS}], got {self.steps}"
            )
        if self.quantization not in QUANTIZATION_CHOICES:
            raise UsageError(
                f"acestep-v15-xl-turbo quantization must be one of {QUANTIZATION_CHOICES}, got {self.quantization!r}"
            )
        if self.prompt_encoder != PROMPT_ENCODER_JINJA:
            raise UsageError(
                f"acestep-v15-xl-turbo requires prompt_encoder={PROMPT_ENCODER_JINJA!r}, got {self.prompt_encoder!r}"
            )

    def adjust_weights_bytes(self, weights_bytes: int, context: ParameterContext) -> int:
        weights_bytes = super().adjust_weights_bytes(weights_bytes, context)
        checkpoint = context.checkpoint
        if (
            self.quantization == "mxfp8"
            and checkpoint is not None
            and "mxfp8" in checkpoint.online_quantized_device_bytes
        ):
            return context.recipe.base_weights_bytes(
                checkpoint,
                context.world_size,
                self.speculation,
                device_bytes=checkpoint.online_quantized_device_bytes["mxfp8"],
            )
        return weights_bytes

    def adjust_rank_costs(self, costs: Any, context: ParameterContext) -> Any:
        costs = super().adjust_rank_costs(costs, context)
        durations = self.parsed_durations()
        row_bytes = estimate_acestep_state_row_bytes(
            max_duration_s=max(durations),
            max_text_tokens=self.max_text_tokens,
        )
        return replace(costs, state_row_bytes=row_bytes)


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
    """Prepare captured `DIFFUSION_ENCODE`, `DIFFUSION_DENOISE`, and `DIFFUSION_DECODE` graphs for ACE-Step v1.5."""
    from .bootstrap import PreparationConfig, prepare as prepare_model

    if plan.world_size != 1 or ranks is not None:
        raise ValueError("ACE-Step v1.5 XL Turbo preparation supports one local GPU")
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
    name="acestep_v15",
    served_model_name="ACE-Step-v1.5-XL-Turbo",
    prepare=prepare,
    usage=usage,
    sampling_defaults=None,
    checkpoints=(
        Checkpoint(
            alias="acestep-v15-xl-turbo",
            repository="ACE-Music/acestep-v15-xl-turbo-diffusers",
            revision="200ba991ae448051e14b0183157e35c2d27c9fb0",
            architecture="AceStepTransformer1DModel",
            stored_bytes=_ACESTEP_STORED_BYTES,
            device_bytes=_ACESTEP_BF16_DEVICE_BYTES,
            online_quantized_device_bytes=MappingProxyType({"mxfp8": _ACESTEP_MXFP8_DEVICE_BYTES}),
        ),
    ),
    context=MAX_TEXT_TOKENS,
    page_tokens=0,
    parameters=AceStepParameters(
        max_concurrency=4,
        max_concurrency_limit=16,
        prefill_chunk=DEFAULT_MAX_TEXT_TOKENS,
    ),
    ranks=MappingProxyType(
        {
            1: RankCosts(state_row_bytes=_DEFAULT_STATE_ROW_BYTES, page_bytes=0, graph_bytes=2 << 30),
        }
    ),
)
