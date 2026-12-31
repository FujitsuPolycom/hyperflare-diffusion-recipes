# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CUDA-graph-safe ENCODE, DENOISE, and DECODE modules for ACE-Step v1.5 XL Turbo.

Wraps upstream `transformers.Qwen3Model` and `diffusers` (`AceStepConditionEncoder`,
`AceStepTransformer1DModel`, `AutoencoderOobleck`) for static-shape, zero-host-sync
48 kHz stereo text-to-music execution:

- `AceStepEncodeStage` (`DIFFUSION_ENCODE`): splits templated token IDs on device at
  the `<|im_end|>` boundary into SFT text tokens (`<= 256`) and lyric tokens
  (`<= 2048`), appends any tokenizer post-processor terminal tokens, runs causal
  `Qwen3Model` layers + RMSNorm on text, runs `AceStepLyricEncoder` on lyrics,
  runs zero-sync `AceStepTimbreEncoder` layers over `silence_latent[:, :750, :]`
  without `unpack_timbre_embeddings`'s `.item()` calls, and left-packs valid
  `(lyric, timbre, text)` conditioning embeddings into static `max_cond_tokens`.
- `AceStepDenoiser` (`DIFFUSION_DENOISE`): computes shifted rectified-flow
  `(sigma_curr, sigma_next)` on device from `step_index`, `total_steps`, and
  runtime `shift` (`core_parameter`), feeds an explicit 4-D `cross_attn_mask`
  (`0.0` on `< cond_len`, `finfo.min` on `>= cond_len`) to every
  `AceStepTransformerBlock` so `condition_embedder.bias` on padded slots never
  leaks into cross-attention, and applies the FP32 Euler velocity update.
- `AceStepDecoder` (`DIFFUSION_DECODE`): folds `remove_weight_norm` across
  `AutoencoderOobleck.decoder`, drops unused `vae.encoder`, decodes 25 Hz latents
  into 48 kHz stereo waveforms, and applies zero-sync anti-clip
  `audio / peak.clamp(min=1.0)` plus `-1.0 dBFS` (`10 ** (-1 / 20)`) loudness
  normalization.
"""

from __future__ import annotations

from collections.abc import Sequence
import math

from diffusers.models.autoencoders.autoencoder_oobleck import AutoencoderOobleck
from diffusers.models.condition_embedders.condition_embedder_ace_step import AceStepConditionEncoder
from diffusers.models.transformers.ace_step_transformer import (
    AceStepTransformer1DModel,
    _ace_step_rotary_freqs,
)
import torch
import torch.nn as nn
import torch.nn.functional as F

from hyperflare_diffusion_recipes.recipes.acestep_v15.recipe import (
    DEFAULT_SHIFT,
    MAX_LYRIC_TOKENS,
    MAX_SFT_TEXT_TOKENS,
    MAX_SHIFT,
    MIN_SHIFT,
    TIMBRE_FIX_FRAMES,
)

TARGET_DBFS = -1.0
TARGET_AMPLITUDE = 10.0 ** (TARGET_DBFS / 20.0)


def fold_oobleck_decoder_and_drop_encoder(vae: AutoencoderOobleck) -> int:
    """Drop unused `vae.encoder` and fold `weight_norm` across `vae.decoder` in place.

    Eliminates per-replay `WeightNorm` pre-hooks and prevents derived non-parameter
    `weight` attributes from leaking out of `declared_views` into
    `initial-state.safetensors`. Returns the number of folded convolution modules.
    """
    vae.encoder = None
    folded = 0
    if getattr(vae, "decoder", None) is not None:
        for submodule in vae.decoder.modules():
            params = getattr(submodule, "_parameters", None)
            if params is not None and "weight_g" in params:
                torch.nn.utils.remove_weight_norm(submodule)
                folded += 1
    return folded


def acestep_shifted_timesteps(
    num_inference_steps: int,
    *,
    shift: float = DEFAULT_SHIFT,
    device: torch.device | str | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return `(sigmas, timesteps)` in float32 matching `AceStepPipeline._get_timestep_schedule`.

    `timesteps` has shape `(num_inference_steps,)` in `(0, 1]` and `sigmas` has
    shape `(num_inference_steps + 1,)` ending at `0.0`.
    """
    if type(num_inference_steps) is not int or num_inference_steps < 1:
        raise ValueError(f"num_inference_steps must be a positive integer, got {num_inference_steps!r}")
    if shift <= 0.0:
        raise ValueError(f"shift must be positive, got {shift!r}")
    t = torch.linspace(1.0, 0.0, num_inference_steps + 1, device=device, dtype=torch.float32)
    if shift != 1.0:
        s = float(shift)
        t = s * t / (1.0 + (s - 1.0) * t)
    timesteps = t[:-1].contiguous()
    sigmas = torch.cat((timesteps, torch.zeros((1,), device=timesteps.device, dtype=torch.float32)))
    return sigmas, timesteps


def acestep_shifted_sigma_pair_on_device(
    step_index: torch.Tensor,
    total_steps: torch.Tensor,
    shift: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute `(sigma_curr, sigma_next)` on device with zero host synchronization.

    Clamps `total_steps >= 1`, `0 <= step_index <= total_steps - 1`, and
    `shift in [MIN_SHIFT, MAX_SHIFT]` so inactive-row zeroed inputs never produce `NaN`.
    """
    n_f = total_steps.to(torch.float32).reshape(-1).clamp(min=1.0)
    k_f = torch.minimum(step_index.to(torch.float32).reshape(-1).clamp(min=0.0), n_f - 1.0)
    s_f = shift.to(torch.float32).reshape(-1).clamp(min=MIN_SHIFT, max=MAX_SHIFT)

    raw_curr = (1.0 - k_f / n_f).clamp(0.0, 1.0)
    raw_next = (1.0 - (k_f + 1.0) / n_f).clamp(0.0, 1.0)

    sigma_curr = s_f * raw_curr / (1.0 + (s_f - 1.0) * raw_curr)
    sigma_next = s_f * raw_next / (1.0 + (s_f - 1.0) * raw_next)
    return sigma_curr, sigma_next


def _build_4d_self_attn_mask(
    seq_len: int,
    *,
    dtype: torch.dtype,
    device: torch.device,
    padding_mask: torch.Tensor | None = None,
    sliding_window: int | None = None,
) -> torch.Tensor:
    """Build an additive `[B, 1, seq_len, seq_len]` mask (`0.0` kept, `finfo.min` masked) without host sync."""
    idx = torch.arange(seq_len, device=device, dtype=torch.int32)
    if sliding_window is not None:
        valid_2d = (idx.unsqueeze(1) - idx.unsqueeze(0)).abs() <= int(sliding_window)
    else:
        valid_2d = torch.ones((seq_len, seq_len), device=device, dtype=torch.bool)
    valid = valid_2d.view(1, 1, seq_len, seq_len)
    if padding_mask is not None:
        valid = valid & padding_mask.to(torch.bool).view(padding_mask.shape[0], 1, 1, seq_len)
    zero = torch.zeros((1,), dtype=dtype, device=device)
    neg = torch.full((1,), torch.finfo(dtype).min, dtype=dtype, device=device)
    return torch.where(valid, zero, neg)


def _pack_sequences_zero_sync(
    hidden1: torch.Tensor,
    hidden2: torch.Tensor,
    mask1: torch.Tensor,
    mask2: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack two masked sequences left-contiguously using integer stable `argsort` on device."""
    hidden_cat = torch.cat((hidden1, hidden2), dim=1)
    mask_cat = torch.cat((mask1.to(torch.int64), mask2.to(torch.int64)), dim=1)
    batch_size, total_len, hidden_dim = hidden_cat.shape
    sort_idx = mask_cat.argsort(dim=1, descending=True, stable=True)
    packed = torch.gather(hidden_cat, 1, sort_idx.unsqueeze(-1).expand(batch_size, total_len, hidden_dim))
    lengths = mask_cat.sum(dim=1, keepdim=True)
    positions = torch.arange(total_len, dtype=torch.int64, device=hidden_cat.device).unsqueeze(0)
    new_mask = (positions < lengths).to(torch.int64)
    return packed, new_mask


class AceStepEncodeStage(nn.Module):
    """Zero-sync `DIFFUSION_ENCODE` wrapper combining `Qwen3Model` and `AceStepConditionEncoder`.

    Splits a single rendered prompt token stream at `sep_token_id` (`<|im_end|>`)
    into SFT text tokens and lyric tokens on device, appends any tokenizer
    post-processor suffix tokens (`post_eos_token_ids`), runs causal Qwen3 text
    encoding plus bidirectional lyric and silence-timbre condition encoding, and
    returns `(cond_embeds[1, max_cond_tokens, cond_hidden_size], cond_len[1, 1])`.
    """

    def __init__(
        self,
        text_encoder: nn.Module,
        condition_encoder: AceStepConditionEncoder,
        *,
        sep_token_id: int,
        max_cond_tokens: int,
        post_eos_token_ids: Sequence[int] = (),
        empty_lyric_token_ids: Sequence[int] = (),
        max_sft_text_tokens: int = MAX_SFT_TEXT_TOKENS,
        max_lyric_tokens: int = MAX_LYRIC_TOKENS,
        timbre_fix_frames: int = TIMBRE_FIX_FRAMES,
    ) -> None:
        super().__init__()
        if not hasattr(text_encoder, "embed_tokens") or not hasattr(text_encoder, "layers") or not hasattr(text_encoder, "norm"):
            raise TypeError("AceStepEncodeStage requires a Qwen3Model with embed_tokens, layers, and norm")
        if max_cond_tokens <= 0:
            raise ValueError(f"max_cond_tokens must be positive, got {max_cond_tokens}")

        self.text_encoder = text_encoder
        self.condition_encoder = condition_encoder
        self.sep_token_id = int(sep_token_id)
        self.max_cond_tokens = int(max_cond_tokens)
        self.max_sft_text_tokens = int(max_sft_text_tokens)
        self.max_lyric_tokens = int(max_lyric_tokens)
        self.cond_hidden_size = int(condition_encoder.config.hidden_size)
        self.text_hidden_dim = int(text_encoder.config.hidden_size)

        silence_total = int(condition_encoder.silence_latent.shape[1])
        if silence_total <= 0:
            raise ValueError("condition_encoder.silence_latent must have positive frame length")
        self.timbre_frames = min(int(timbre_fix_frames), silence_total)

        suffix = [int(t) for t in post_eos_token_ids]
        if len(suffix) >= self.max_sft_text_tokens or len(suffix) >= self.max_lyric_tokens:
            raise ValueError("post_eos_token_ids exceeds SFT text or lyric token capacity")
        self.suffix_len = len(suffix)

        fallback_lyrics = [int(t) for t in empty_lyric_token_ids]
        if not fallback_lyrics:
            fallback_lyrics = list(suffix) if suffix else [0]
        self.empty_lyric_len = len(fallback_lyrics)

        self.register_buffer(
            "sep_token_scalar",
            torch.tensor(self.sep_token_id, dtype=torch.int64),
            persistent=False,
        )
        self.register_buffer(
            "post_eos_tokens",
            torch.tensor(suffix if suffix else [0], dtype=torch.int64),
            persistent=False,
        )
        self.register_buffer(
            "empty_lyric_tokens",
            torch.tensor(fallback_lyrics, dtype=torch.int64),
            persistent=False,
        )
        self.register_buffer(
            "cond_positions",
            torch.arange(self.max_cond_tokens, dtype=torch.int32),
            persistent=False,
        )

    def _run_qwen3_text(self, text_input_ids: torch.Tensor) -> torch.Tensor:
        """Run causal `Qwen3Model` decoder layers + final RMSNorm without host-synchronized mask helpers."""
        batch_size, seq_len = text_input_ids.shape
        hidden_states = self.text_encoder.embed_tokens(text_input_ids)
        position_ids = (
            torch.arange(seq_len, device=text_input_ids.device, dtype=torch.long)
            .unsqueeze(0)
            .expand(batch_size, seq_len)
        )
        position_embeddings = self.text_encoder.rotary_emb(hidden_states, position_ids)
        for decoder_layer in self.text_encoder.layers:
            hidden_states = decoder_layer(
                hidden_states,
                attention_mask=None,
                position_ids=position_ids,
                past_key_values=None,
                position_embeddings=position_embeddings,
            )
        return self.text_encoder.norm(hidden_states)

    def _run_lyric_encoder(
        self,
        lyric_embeds: torch.Tensor,
        lyric_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Run `AceStepLyricEncoder` with explicit 4-D full and sliding-window padding masks."""
        lyric_enc = self.condition_encoder.lyric_encoder
        hidden_states = lyric_enc.embed_tokens(lyric_embeds)
        seq_len = hidden_states.shape[1]
        dtype = hidden_states.dtype
        device = hidden_states.device

        cos, sin = _ace_step_rotary_freqs(seq_len, lyric_enc.head_dim, lyric_enc.rope_theta, device, dtype)
        pos_emb = (cos, sin)
        full_mask = _build_4d_self_attn_mask(
            seq_len,
            dtype=dtype,
            device=device,
            padding_mask=lyric_mask,
            sliding_window=None,
        )
        sliding_mask = _build_4d_self_attn_mask(
            seq_len,
            dtype=dtype,
            device=device,
            padding_mask=lyric_mask,
            sliding_window=lyric_enc.sliding_window,
        )

        for idx, layer_module in enumerate(lyric_enc.layers):
            mask = sliding_mask if lyric_enc._layer_types[idx] == "sliding_attention" else full_mask
            hidden_states = layer_module(
                hidden_states=hidden_states,
                position_embeddings=pos_emb,
                attention_mask=mask,
            )
        return lyric_enc.norm(hidden_states)

    def _run_silence_timbre_encoder(self, *, dtype: torch.dtype, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        """Run `AceStepTimbreEncoder` over `silence_latent[:, :timbre_frames, :]` without `.item()` unpacking."""
        timbre_enc = self.condition_encoder.timbre_encoder
        silence_slice = self.condition_encoder.silence_latent[:, : self.timbre_frames, :].to(
            device=device, dtype=dtype
        )
        hidden_states = timbre_enc.embed_tokens(silence_slice)
        seq_len = hidden_states.shape[1]

        cos, sin = _ace_step_rotary_freqs(seq_len, timbre_enc.head_dim, timbre_enc.rope_theta, device, dtype)
        pos_emb = (cos, sin)
        sliding_mask = _build_4d_self_attn_mask(
            seq_len,
            dtype=dtype,
            device=device,
            padding_mask=None,
            sliding_window=timbre_enc.sliding_window,
        )

        for idx, layer_module in enumerate(timbre_enc.layers):
            mask = sliding_mask if timbre_enc._layer_types[idx] == "sliding_attention" else None
            hidden_states = layer_module(
                hidden_states=hidden_states,
                position_embeddings=pos_emb,
                attention_mask=mask,
            )
        hidden_states = timbre_enc.norm(hidden_states)
        # Single-request silence conditioning has 1 reference clip -> CLS first-token embedding [1, 1, D].
        timbre_emb = hidden_states[:, 0:1, :]
        timbre_mask = torch.ones((1, 1), dtype=torch.int64, device=device)
        return timbre_emb, timbre_mask

    def split_prompt_and_lyric_tokens(
        self,
        raw_token_ids: torch.Tensor,
        query_length: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Split a 1-D `(token_capacity,)` token buffer at `<|im_end|>` on device without host sync."""
        if raw_token_ids.ndim == 2:
            if raw_token_ids.shape[0] != 1:
                raise ValueError(f"AceStepEncodeStage expects batch_size=1, got {tuple(raw_token_ids.shape)}")
            raw_ids = raw_token_ids.squeeze(0).to(torch.int64)
        elif raw_token_ids.ndim == 1:
            raw_ids = raw_token_ids.to(torch.int64)
        else:
            raise ValueError(f"expected 1-D or (1, T) token IDs, got {tuple(raw_token_ids.shape)}")

        device = raw_ids.device
        token_capacity = int(raw_ids.shape[0])
        q_len = query_length.to(device=device, dtype=torch.int32).reshape(1).clamp(1, token_capacity)
        pos = torch.arange(token_capacity, dtype=torch.int32, device=device)

        is_sep = (pos < q_len) & (raw_ids == self.sep_token_scalar)
        has_sep = is_sep.any().reshape(1)
        first_sep = torch.where(is_sep, pos, token_capacity).amin().reshape(1)
        sep_pos = torch.where(has_sep, first_sep, q_len)

        # 1. Build fixed-capacity SFT text token vector (max 256 tokens including post-processor suffix).
        text_cap = min(self.max_sft_text_tokens, token_capacity + self.suffix_len)
        max_text_raw = text_cap - self.suffix_len
        kept_text_raw = sep_pos.clamp(0, max_text_raw)
        text_len = kept_text_raw + self.suffix_len

        t_pos = torch.arange(text_cap, dtype=torch.int32, device=device)
        t_src_idx = t_pos.clamp(0, token_capacity - 1).to(torch.int64)
        text_ids = torch.where(t_pos < kept_text_raw, raw_ids.index_select(0, t_src_idx), 0)
        if self.suffix_len > 0:
            t_suf_mask = (t_pos >= kept_text_raw) & (t_pos < text_len)
            t_suf_idx = (t_pos - kept_text_raw).clamp(0, self.suffix_len - 1).to(torch.int64)
            text_ids = torch.where(t_suf_mask, self.post_eos_tokens.index_select(0, t_suf_idx), text_ids)
        text_mask = t_pos < text_len

        # 2. Build fixed-capacity lyric token vector (max 2048 tokens including post-processor suffix).
        lyric_cap = min(
            self.max_lyric_tokens,
            max(token_capacity + self.suffix_len, self.empty_lyric_len),
        )
        max_lyric_raw = lyric_cap - self.suffix_len
        lyric_start = (sep_pos + 1).clamp(max=q_len)
        raw_lyric_len = (q_len - lyric_start).clamp(min=0)
        kept_lyric_raw = raw_lyric_len.clamp(0, max_lyric_raw)
        sep_lyric_len = kept_lyric_raw + self.suffix_len

        l_pos = torch.arange(lyric_cap, dtype=torch.int32, device=device)
        l_src_idx = (lyric_start + l_pos).clamp(0, token_capacity - 1).to(torch.int64)
        sep_lyric_ids = torch.where(l_pos < kept_lyric_raw, raw_ids.index_select(0, l_src_idx), 0)
        if self.suffix_len > 0:
            l_suf_mask = (l_pos >= kept_lyric_raw) & (l_pos < sep_lyric_len)
            l_suf_idx = (l_pos - kept_lyric_raw).clamp(0, self.suffix_len - 1).to(torch.int64)
            sep_lyric_ids = torch.where(
                l_suf_mask, self.post_eos_tokens.index_select(0, l_suf_idx), sep_lyric_ids
            )

        fb_len = min(self.empty_lyric_len, lyric_cap)
        fb_idx = l_pos.clamp(0, self.empty_lyric_len - 1).to(torch.int64)
        fb_lyric_ids = torch.where(l_pos < fb_len, self.empty_lyric_tokens.index_select(0, fb_idx), 0)

        lyric_ids = torch.where(has_sep, sep_lyric_ids, fb_lyric_ids)
        lyric_len = torch.where(
            has_sep,
            sep_lyric_len,
            torch.full_like(sep_lyric_len, fb_len),
        )
        lyric_mask = l_pos < lyric_len

        return (
            text_ids.unsqueeze(0),
            text_mask.unsqueeze(0),
            lyric_ids.unsqueeze(0),
            lyric_mask.unsqueeze(0),
        )

    def forward(
        self,
        raw_token_ids: torch.Tensor,
        query_length: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode tokenized prompt + lyrics into `(cond_embeds[1, max_cond_tokens, D], cond_len[1, 1])`."""
        text_ids, text_mask, lyric_ids, lyric_mask = self.split_prompt_and_lyric_tokens(
            raw_token_ids, query_length
        )
        text_hidden = self._run_qwen3_text(text_ids)
        cond_dtype = self.condition_encoder.text_projector.weight.dtype
        text_projected = self.condition_encoder.text_projector(text_hidden.to(dtype=cond_dtype))

        lyric_embeds = self.text_encoder.embed_tokens(lyric_ids).to(dtype=cond_dtype)
        lyric_encoded = self._run_lyric_encoder(lyric_embeds, lyric_mask)
        timbre_emb, timbre_mask = self._run_silence_timbre_encoder(
            dtype=cond_dtype, device=text_projected.device
        )

        packed_lt, mask_lt = _pack_sequences_zero_sync(
            lyric_encoded, timbre_emb, lyric_mask, timbre_mask
        )
        packed_all, mask_all = _pack_sequences_zero_sync(
            packed_lt, text_projected, mask_lt, text_mask
        )
        cond_len = mask_all.sum(dim=1).clamp(1, self.max_cond_tokens).to(torch.int32)

        if packed_all.shape[1] < self.max_cond_tokens:
            pad = torch.zeros(
                (1, self.max_cond_tokens - packed_all.shape[1], self.cond_hidden_size),
                dtype=cond_dtype,
                device=packed_all.device,
            )
            cond_embeds = torch.cat((packed_all, pad), dim=1)
        else:
            cond_embeds = packed_all[:, : self.max_cond_tokens, :]

        valid_cond = (self.cond_positions.unsqueeze(0) < cond_len.unsqueeze(1)).unsqueeze(-1)
        cond_embeds = torch.where(valid_cond, cond_embeds, torch.zeros_like(cond_embeds)).contiguous()
        return cond_embeds, cond_len.reshape(1, 1)


class AceStepDenoiser(nn.Module):
    """Single-step CUDA-graph-safe `AceStepTransformer1DModel` flow-matching denoiser.

    Passes an explicit 4-D `cross_attn_mask` (`0.0` on `< cond_len`, `finfo.min` on
    `>= cond_len`) to every `AceStepTransformerBlock` so static `max_cond_tokens`
    right-padding never leaks non-zero `condition_embedder.bias` into cross-attention.
    """

    def __init__(
        self,
        transformer: AceStepTransformer1DModel,
        condition_encoder: AceStepConditionEncoder,
        *,
        latent_frames: int,
        max_cond_tokens: int,
    ) -> None:
        super().__init__()
        patch_size = int(transformer.config.patch_size)
        if latent_frames <= 0 or latent_frames % patch_size != 0:
            raise ValueError(
                f"latent_frames ({latent_frames}) must be a positive multiple of patch_size ({patch_size})"
            )
        if max_cond_tokens <= 0:
            raise ValueError(f"max_cond_tokens must be positive, got {max_cond_tokens}")

        self.transformer = transformer
        self.condition_encoder = condition_encoder
        self.latent_frames = int(latent_frames)
        self.patch_size = patch_size
        self.patch_tokens = self.latent_frames // patch_size
        self.acoustic_dim = int(transformer.config.audio_acoustic_hidden_dim)
        self.max_cond_tokens = int(max_cond_tokens)

        silence_total = int(condition_encoder.silence_latent.shape[1])
        if silence_total <= 0:
            raise ValueError("condition_encoder.silence_latent must have positive frame length")
        self.silence_repeats = (
            1
            if silence_total >= self.latent_frames
            else (self.latent_frames + silence_total - 1) // silence_total
        )

        self.register_buffer(
            "cond_positions",
            torch.arange(self.max_cond_tokens, dtype=torch.int32),
            persistent=False,
        )

    def _model_dtype(self) -> torch.dtype:
        return self.transformer.proj_in_conv.weight.dtype

    def _source_silence_latents(self, batch_size: int, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
        silence = self.condition_encoder.silence_latent
        if self.silence_repeats > 1:
            silence = silence.repeat(1, self.silence_repeats, 1)
        return silence[:, : self.latent_frames, :].to(device=device, dtype=dtype).expand(batch_size, -1, -1)

    def predict_velocity(
        self,
        latents: torch.Tensor,
        prompt_embeds: torch.Tensor,
        cond_len: torch.Tensor,
        t_curr: torch.Tensor,
    ) -> torch.Tensor:
        """Run `AceStepTransformer1DModel` with 4-D cross-attention padding mask and zero host sync."""
        if latents.ndim != 3 or tuple(latents.shape[1:]) != (self.latent_frames, self.acoustic_dim):
            raise ValueError(
                f"expected latents (B, {self.latent_frames}, {self.acoustic_dim}), got {tuple(latents.shape)}"
            )
        if prompt_embeds.ndim != 3 or prompt_embeds.shape[1] != self.max_cond_tokens:
            raise ValueError(
                f"expected prompt_embeds (B, {self.max_cond_tokens}, D), got {tuple(prompt_embeds.shape)}"
            )

        batch_size = latents.shape[0]
        model_dtype = self._model_dtype()
        device = latents.device

        xt = latents.to(dtype=model_dtype)
        t_model = t_curr.to(device=device, dtype=model_dtype).reshape(-1)
        if t_model.numel() == 1 and batch_size > 1:
            t_model = t_model.expand(batch_size)
        t_zero = torch.zeros_like(t_model)

        temb_t, timestep_proj_t = self.transformer.time_embed(t_model)
        temb_r, timestep_proj_r = self.transformer.time_embed_r(t_zero)
        temb = temb_t + temb_r
        timestep_proj = timestep_proj_t + timestep_proj_r

        src_latents = self._source_silence_latents(batch_size, model_dtype, device)
        chunk_mask = torch.ones_like(xt)
        hidden_states = torch.cat((src_latents, chunk_mask, xt), dim=-1)
        hidden_states = self.transformer.proj_in_conv(hidden_states.transpose(1, 2)).transpose(1, 2)

        encoder_hidden_states = self.transformer.condition_embedder(prompt_embeds.to(dtype=model_dtype))

        live_cond = cond_len.to(device=device, dtype=torch.int32).reshape(-1).clamp(1, self.max_cond_tokens)
        if live_cond.numel() == 1 and batch_size > 1:
            live_cond = live_cond.expand(batch_size)
        valid_cond = (self.cond_positions.unsqueeze(0) < live_cond.unsqueeze(1)).view(
            batch_size, 1, 1, self.max_cond_tokens
        )
        zero_mask = torch.zeros((1,), dtype=model_dtype, device=device)
        neg_mask = torch.full((1,), torch.finfo(model_dtype).min, dtype=model_dtype, device=device)
        cross_attn_mask = torch.where(valid_cond, zero_mask, neg_mask)

        seq_len = hidden_states.shape[1]
        cos, sin = _ace_step_rotary_freqs(
            seq_len,
            self.transformer.head_dim,
            self.transformer.rope_theta,
            device,
            model_dtype,
        )
        pos_emb = (cos, sin)
        sliding_attn_mask = _build_4d_self_attn_mask(
            seq_len,
            dtype=model_dtype,
            device=device,
            padding_mask=None,
            sliding_window=int(self.transformer.config.sliding_window),
        )

        for idx, layer_module in enumerate(self.transformer.layers):
            layer_mask = sliding_attn_mask if self.transformer.layer_types[idx] == "sliding_attention" else None
            hidden_states = layer_module(
                hidden_states=hidden_states,
                position_embeddings=pos_emb,
                temb=timestep_proj,
                attention_mask=layer_mask,
                encoder_hidden_states=encoder_hidden_states,
                encoder_attention_mask=cross_attn_mask,
            )

        shift_out, scale_out = (self.transformer.scale_shift_table + temb.unsqueeze(1)).chunk(2, dim=1)
        hidden_states = (self.transformer.norm_out(hidden_states) * (1.0 + scale_out) + shift_out).type_as(
            hidden_states
        )
        velocity = self.transformer.proj_out_conv(hidden_states.transpose(1, 2)).transpose(1, 2)
        return velocity[:, : self.latent_frames, :]

    def forward(
        self,
        latents: torch.Tensor,
        prompt_embeds: torch.Tensor,
        cond_len: torch.Tensor,
        step_index: torch.Tensor,
        total_steps: torch.Tensor,
        shift: torch.Tensor,
    ) -> torch.Tensor:
        """Predict velocity at `(step_index, total_steps, shift)` and return Euler-updated FP32 latents."""
        model_dtype = self._model_dtype()
        latents_model = latents.to(dtype=model_dtype)
        sigma_curr, sigma_next = acestep_shifted_sigma_pair_on_device(step_index, total_steps, shift)
        velocity = self.predict_velocity(latents_model, prompt_embeds, cond_len, sigma_curr)
        dt = (sigma_next - sigma_curr).view(-1, 1, 1)
        prev_sample = latents_model.to(torch.float32) + dt * velocity.to(torch.float32)
        # Match FlowMatchEulerDiscreteScheduler.step's inter-step cast to model_output.dtype.
        return prev_sample.to(dtype=model_dtype).to(dtype=torch.float32)


class AceStepDecoder(nn.Module):
    """Zero-sync `AutoencoderOobleck` 48 kHz stereo audio decoder with `-1.0 dBFS` normalization.

    Folds `remove_weight_norm` across `vae.decoder` and drops `vae.encoder` on
    construction, decodes `(B, latent_frames, acoustic_dim)` latents into
    `(B, 2, audio_samples)`, and applies branch-free anti-clip plus `-1.0 dBFS`
    peak normalization matching `AceStepPipeline.__call__`.
    """

    def __init__(
        self,
        vae: AutoencoderOobleck,
        *,
        duration_s: int,
    ) -> None:
        super().__init__()
        if duration_s <= 0:
            raise ValueError(f"duration_s must be positive, got {duration_s}")
        fold_oobleck_decoder_and_drop_encoder(vae)
        self.decoder = vae.decoder
        self.sample_rate = int(vae.config.sampling_rate)
        self.audio_channels = int(vae.config.audio_channels)
        self.acoustic_dim = int(vae.config.decoder_input_channels)
        self.hop_length = int(math.prod(vae.config.downsampling_ratios))
        if self.sample_rate % self.hop_length != 0:
            raise ValueError(
                f"sampling_rate ({self.sample_rate}) must be divisible by hop_length ({self.hop_length})"
            )
        self.latents_per_second = self.sample_rate // self.hop_length
        self.duration_s = int(duration_s)
        self.latent_frames = self.duration_s * self.latents_per_second
        self.audio_samples = self.duration_s * self.sample_rate

    def forward(self, latents: torch.Tensor) -> torch.Tensor:
        """Decode `(B, latent_frames, acoustic_dim)` latents to contiguous `float32[B, 2, audio_samples]`."""
        if latents.ndim != 3 or tuple(latents.shape[1:]) != (self.latent_frames, self.acoustic_dim):
            raise ValueError(
                f"expected latents (B, {self.latent_frames}, {self.acoustic_dim}), got {tuple(latents.shape)}"
            )
        vae_dtype = next(self.decoder.parameters()).dtype
        audio_latents = latents.to(dtype=vae_dtype).transpose(1, 2).contiguous()
        audio = self.decoder(audio_latents)
        if audio.shape[-1] > self.audio_samples:
            audio = audio[..., : self.audio_samples]
        elif audio.shape[-1] < self.audio_samples:
            audio = F.pad(audio, (0, self.audio_samples - audio.shape[-1]))

        audio_f32 = audio.to(torch.float32)
        peak = audio_f32.abs().amax(dim=(1, 2), keepdim=True)
        audio_f32 = audio_f32 / peak.clamp(min=1.0)
        peak = audio_f32.abs().amax(dim=(1, 2), keepdim=True).clamp(min=1e-6)
        audio_f32 = audio_f32 * (TARGET_AMPLITUDE / peak)
        return audio_f32.contiguous()
