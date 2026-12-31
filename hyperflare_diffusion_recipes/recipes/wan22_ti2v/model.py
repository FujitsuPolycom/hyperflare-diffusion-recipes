# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CUDA-graph-safe VISION, ENCODE, DENOISE, and DECODE modules for Wan2.2-TI2V-5B (`/v1/videos`).

Wraps upstream `transformers` (`UMT5EncoderModel`) and `diffusers`
(`WanTransformer3DModel`, `AutoencoderKLWan`, `UniPCMultistepScheduler`) with
static shapes and zero host-device synchronization:

- `Wan22VisionEncoder` + `PreparedWan22VisionGeneration` (`VISION`): reconstructs
  Helios `MaxSidePatchMerge` `16x16` CHW `[-1, 1]` patches on device, resamples to
  each unique `(width, height)` video canvas via `F.grid_sample`, encodes the
  first-frame latent `z_0` through `AutoencoderKLWan.encode`, normalizes by
  `(z_0 - latents_mean) / latents_std`, patchifies to `(1, (H//32)*(W//32), 192)`,
  and publishes into `Wan22VisionState`.
- `Wan22UMT5TextEncoder` (`DIFFUSION_ENCODE`): strips any row-broken `<extra_id_*>`
  visual placeholder spans on device, builds a 4-D additive float bidirectional
  mask without calling `transformers.masking_utils.create_bidirectional_mask`
  (which otherwise synchronizes via `padding_mask.all()`), runs the 24-layer
  `UMT5EncoderModel` stack, zeros positions beyond `text_length`, and pads to
  `(1, max_text_seq_len, text_embed_dim)`.
- `Wan22Denoiser` (`DIFFUSION_DENOISE`): consolidates video variants sharing the
  same 3-D patch-token count onto one graph, selects precomputed 3-D
  `WanRotaryPosEmbed` frequencies on device from `(image_width, image_height,
  video_frames)`, substitutes `z_0` onto frame 0 and expands per-token timesteps
  (`0` on frame-0 tokens when `has_ref_image == 1`, shifted flow timestep `t`
  elsewhere), runs 2-pass classifier-free guidance (`guidance_scale`
  `CORE_PARAMETER`), and applies one FP32 `UniPC-BH2` flow-prediction update.
- `Wan22VideoDecoder` (`DIFFUSION_DECODE`): unpatchifies 3-D latents, pins frame 0
  to `z_0` when `has_ref_image == 1`, denormalizes `z * latents_std + latents_mean`,
  runs causal 3-D `AutoencoderKLWan._decode`, and converts `[-1, 1]` RGB frames on
  device to BT.709 limited-range NV12 `uint8[1, T, H * 3 // 2, W]`.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from diffusers.models.autoencoders.autoencoder_kl_wan import AutoencoderKLWan
from diffusers.models.transformers.transformer_wan import WanTransformer3DModel
from torch import nn
from transformers.models.umt5.modeling_umt5 import UMT5EncoderModel

from hyperflare_diffusion_recipes.components.flow_matching import UniPCBH2Tables
from hyperflare_diffusion_recipes.components.nv12 import (
    unit_range_rgb_to_nv12_bt709_limited,
)
from hyperflare_diffusion_recipes.components.preparation import (
    STATUS_ERROR,
    STATUS_RUNNING,
    write_diffusion_completion,
)
from hyperflare_diffusion_recipes.parameters import VideoVariant
from hyperflare_diffusion_recipes.recipes.wan22_ti2v.recipe import (
    DEFAULT_FLOW_SHIFT,
    DEFAULT_GUIDANCE_SCALE,
    LATENT_CHANNELS,
    MAX_STEPS,
    MAX_TEXT_SEQ_LEN,
    PACKED_LATENT_DIM,
    PATCH_SIZE,
    SPATIAL_PATCH_STRIDE,
    VAE_SPATIAL_COMPRESSION,
    VAE_TEMPORAL_COMPRESSION,
    VISION_PATCH_FEATURES,
    VISION_PATCH_SIZE,
    video_variant_patch_tokens,
    video_variant_spatial_patches,
)

# Max patch grid side for 16x16 patches at max_image_size <= 1280 (`84 * 16 = 1344 px`).
_UNPATCH_MAX_GRID_SIDE = 84
_UNPATCH_MAX_PIXELS_SIDE = _UNPATCH_MAX_GRID_SIDE * VISION_PATCH_SIZE  # 1344 px.


def _normalize_step_index(step_index: int | torch.Tensor, device: torch.device) -> torch.Tensor:
    if isinstance(step_index, int):
        return torch.full((1,), step_index, dtype=torch.int64, device=device)
    if not isinstance(step_index, torch.Tensor):
        raise TypeError(f"step_index must be int or torch.Tensor, got {type(step_index).__name__}")
    return step_index.to(device=device, dtype=torch.int64).reshape(-1)


def pack_wan_latents(
    latents: torch.Tensor,
    patch_size: tuple[int, int, int] = PATCH_SIZE,
) -> torch.Tensor:
    """Pack `(B, C, T_lat, H_lat, W_lat)` into `(B, ppf * pph * ppw, p_t * p_h * p_w * C)`.

    Uses `(p_t, p_h, p_w, C)` (`thwpqc`) ordering within each patch so packed tokens
    match `WanTransformer3DModel.proj_out` directly without intermediate 5-D reshapes.
    """
    if latents.ndim != 5:
        raise ValueError(f"expected 5-D Wan latents (B, C, T, H, W), got {tuple(latents.shape)}")
    b, c, f, h, w = latents.shape
    pt, ph, pw = patch_size
    if f % pt or h % ph or w % pw:
        raise ValueError(
            f"latent shape ({f}, {h}, {w}) must be divisible by patch_size={patch_size}"
        )
    ppf, pph, ppw = f // pt, h // ph, w // pw
    return (
        latents.reshape(b, c, ppf, pt, pph, ph, ppw, pw)
        .permute(0, 2, 4, 6, 3, 5, 7, 1)
        .reshape(b, ppf * pph * ppw, pt * ph * pw * c)
        .contiguous()
    )


def unpack_wan_latents(
    packed: torch.Tensor,
    *,
    channels: int = LATENT_CHANNELS,
    ppf: int,
    pph: int,
    ppw: int,
    patch_size: tuple[int, int, int] = PATCH_SIZE,
) -> torch.Tensor:
    """Unpack `(B, ppf * pph * ppw, p_t * p_h * p_w * C)` back into `(B, C, T_lat, H_lat, W_lat)`."""
    pt, ph, pw = patch_size
    expected_tokens = ppf * pph * ppw
    expected_dim = pt * ph * pw * channels
    if packed.ndim != 3 or tuple(packed.shape[1:]) != (expected_tokens, expected_dim):
        raise ValueError(
            f"expected packed Wan latents (B, {expected_tokens}, {expected_dim}), got {tuple(packed.shape)}"
        )
    b = packed.shape[0]
    return (
        packed.reshape(b, ppf, pph, ppw, pt, ph, pw, channels)
        .permute(0, 7, 1, 4, 2, 5, 3, 6)
        .reshape(b, channels, ppf * pt, pph * ph, ppw * pw)
        .contiguous()
    )


def build_wan_unipc_bh2_tables(
    *,
    max_steps: int = MAX_STEPS,
    flow_shift: float = DEFAULT_FLOW_SHIFT,
    num_train_timesteps: int = 1000,
    lower_order_final: bool = True,
) -> UniPCBH2Tables:
    """Precompute exact FP32 UniPC-BH2 order-2 flow-sigma tables matching Wan2.2 `scheduler_config.json`.

    Reproduces `UniPCMultistepScheduler` with `prediction_type="flow_prediction"`,
    `use_flow_sigmas=True`, `use_karras_sigmas=False`, `flow_shift=5.0`,
    `final_sigmas_type="zero"`, `solver_order=2`, `solver_type="bh2"`,
    `predict_x0=True`, and `lower_order_final=True`.
    """
    if max_steps < 1:
        raise ValueError(f"max_steps must be positive, got {max_steps}")
    if flow_shift <= 0.0:
        raise ValueError(f"flow_shift must be positive, got {flow_shift}")

    shape = (max_steps + 1, max_steps)
    model_timesteps = torch.zeros(shape, dtype=torch.float32)
    sigmas_tbl = torch.zeros(shape, dtype=torch.float32)
    use_corrector = torch.zeros(shape, dtype=torch.bool)
    corr_x = torch.zeros(shape, dtype=torch.float32)
    corr_m2 = torch.zeros(shape, dtype=torch.float32)
    corr_m1 = torch.zeros(shape, dtype=torch.float32)
    corr_m0 = torch.zeros(shape, dtype=torch.float32)
    pred_x = torch.zeros(shape, dtype=torch.float32)
    pred_m1 = torch.zeros(shape, dtype=torch.float32)
    pred_m0 = torch.zeros(shape, dtype=torch.float32)

    eps = 1e-6
    for n in range(1, max_steps + 1):
        raw = np.linspace(1.0, 1.0 / float(num_train_timesteps), n + 1)[:-1]
        shifted = float(flow_shift) * raw / (1.0 + (float(flow_shift) - 1.0) * raw)
        if np.fabs(shifted[0] - 1.0) < eps:
            shifted[0] -= eps
        timesteps_i64 = (shifted * float(num_train_timesteps)).astype(np.int64)
        sigs = torch.from_numpy(np.concatenate([shifted, [0.0]]).astype(np.float32))
        ts_model = torch.from_numpy(timesteps_i64.astype(np.float32))

        prev_order = 0
        lower_order_nums = 0
        for i in range(n):
            model_timesteps[n, i] = ts_model[i]
            sigmas_tbl[n, i] = sigs[i]

            if i > 0:
                use_corrector[n, i] = True
                sigma_t = sigs[i]
                sigma_s0 = sigs[i - 1]
                alpha_t = 1.0 - sigma_t
                alpha_s0 = 1.0 - sigma_s0
                lam_t = torch.log(alpha_t) - torch.log(sigma_t)
                lam_s0 = torch.log(alpha_s0) - torch.log(sigma_s0)
                h = lam_t - lam_s0
                hh = -h
                h_phi_1 = torch.expm1(hh)
                b_h = torch.expm1(hh)

                if prev_order == 1:
                    rho_last = 0.5
                    corr_x[n, i] = sigma_t / sigma_s0
                    corr_m2[n, i] = 0.0
                    corr_m1[n, i] = -alpha_t * h_phi_1 + alpha_t * b_h * rho_last
                    corr_m0[n, i] = -alpha_t * b_h * rho_last
                else:
                    sigma_s1 = sigs[i - 2]
                    alpha_s1 = 1.0 - sigma_s1
                    lam_s1 = torch.log(alpha_s1) - torch.log(sigma_s1)
                    r1 = (lam_s1 - lam_s0) / h
                    rks = torch.stack((r1, torch.ones(())))
                    r_rows = []
                    b_vals = []
                    h_phi_k = h_phi_1 / hh - 1.0
                    fact = 1
                    for k in range(1, prev_order + 1):
                        r_rows.append(torch.pow(rks, k - 1))
                        b_vals.append(h_phi_k * fact / b_h)
                        fact *= k + 1
                        h_phi_k = h_phi_k / hh - 1.0 / fact
                    rhos_c = torch.linalg.solve(torch.stack(r_rows), torch.stack(b_vals))
                    rho0, rho1 = rhos_c[0], rhos_c[1]
                    c_m2_val = -alpha_t * b_h * (rho0 / r1)
                    c_m0_val = -alpha_t * b_h * rho1
                    c_m1_val = -alpha_t * h_phi_1 - c_m2_val - c_m0_val
                    corr_x[n, i] = sigma_t / sigma_s0
                    corr_m2[n, i] = c_m2_val
                    corr_m1[n, i] = c_m1_val
                    corr_m0[n, i] = c_m0_val

            this_order = min(2, n - i) if lower_order_final else 2
            this_order = min(this_order, lower_order_nums + 1)
            prev_order = this_order

            sigma_next = sigs[i + 1]
            sigma_cur = sigs[i]
            alpha_next = 1.0 - sigma_next
            alpha_cur = 1.0 - sigma_cur
            if float(sigma_next.item()) == 0.0:
                pred_x[n, i] = 0.0
                pred_m1[n, i] = 1.0
                pred_m0[n, i] = 0.0
            else:
                lam_next = torch.log(alpha_next) - torch.log(sigma_next)
                lam_cur = torch.log(alpha_cur) - torch.log(sigma_cur)
                h = lam_next - lam_cur
                hh = -h
                h_phi_1 = torch.expm1(hh)
                b_h = torch.expm1(hh)
                if this_order == 1:
                    pred_x[n, i] = sigma_next / sigma_cur
                    pred_m1[n, i] = -alpha_next * h_phi_1
                    pred_m0[n, i] = 0.0
                else:
                    sigma_prev = sigs[i - 1]
                    alpha_prev = 1.0 - sigma_prev
                    lam_prev = torch.log(alpha_prev) - torch.log(sigma_prev)
                    r1 = (lam_prev - lam_cur) / h
                    p_m0_val = -alpha_next * b_h * (0.5 / r1)
                    p_m1_val = -alpha_next * h_phi_1 - p_m0_val
                    pred_x[n, i] = sigma_next / sigma_cur
                    pred_m1[n, i] = p_m1_val
                    pred_m0[n, i] = p_m0_val

            if lower_order_nums < 2:
                lower_order_nums += 1

    return UniPCBH2Tables(
        model_timesteps=model_timesteps.contiguous(),
        sigmas=sigmas_tbl.contiguous(),
        use_corrector=use_corrector.contiguous(),
        corr_x=corr_x.contiguous(),
        corr_m2=corr_m2.contiguous(),
        corr_m1=corr_m1.contiguous(),
        corr_m0=corr_m0.contiguous(),
        pred_x=pred_x.contiguous(),
        pred_m1=pred_m1.contiguous(),
        pred_m0=pred_m0.contiguous(),
    )


@dataclass
class Wan22VisionState:
    """Recipe-private device storage for per-slot normalized Wan first-frame `z_0` latents."""

    feature_slots: int
    request_slots: int
    canvases: tuple[tuple[int, int], ...]
    generation: torch.Tensor     # int64[request_slots]
    count: torch.Tensor          # int32[request_slots]
    feature_slot: torch.Tensor   # int32[1] (bound to ValueSource::ImageFeatureSlot)
    # Pre-encoded normalized first-frame latents per prepared spatial (width, height) canvas:
    # bf16[feature_slots, num_canvases, max_spatial_patches, PACKED_LATENT_DIM].
    ref_latents: torch.Tensor

    @classmethod
    def allocate(
        cls,
        *,
        feature_slots: int,
        request_slots: int,
        canvases: Sequence[tuple[int, int]],
        max_spatial_patches: int,
        device: torch.device | str,
        dtype: torch.dtype = torch.bfloat16,
        packed_latent_dim: int = PACKED_LATENT_DIM,
    ) -> Wan22VisionState:
        canvas_tuple = tuple((int(w), int(h)) for w, h in canvases)
        if not canvas_tuple:
            raise ValueError("Wan22VisionState requires at least one spatial canvas")
        return cls(
            feature_slots=int(feature_slots),
            request_slots=int(request_slots),
            canvases=canvas_tuple,
            generation=torch.zeros((request_slots,), dtype=torch.int64, device=device),
            count=torch.zeros((request_slots,), dtype=torch.int32, device=device),
            feature_slot=torch.full((1,), -1, dtype=torch.int32, device=device),
            ref_latents=torch.zeros(
                (feature_slots, len(canvas_tuple), max_spatial_patches, packed_latent_dim),
                dtype=dtype,
                device=device,
            ),
        )

    def clear(self) -> None:
        self.generation.zero_()
        self.count.zero_()
        self.feature_slot.fill_(-1)
        self.ref_latents.zero_()

    def zero_tensors(self) -> tuple[torch.Tensor, ...]:
        return (self.generation, self.count, self.feature_slot, self.ref_latents)

    def numeric_tensors(self) -> tuple[torch.Tensor, ...]:
        return (self.generation, self.count, self.feature_slot)


@dataclass(frozen=True)
class Wan22VisionInputs:
    """Device upload buffers matching Helios `ImageLayoutKind::RowBroken` (`MaxSidePatchMerge`)."""

    vision_pixel_values: torch.Tensor
    vision_position_ids: torch.Tensor
    vision_cu_seqlens: torch.Tensor
    vision_num_patches: torch.Tensor
    vision_num_features: torch.Tensor
    vision_slot: torch.Tensor
    vision_generation: torch.Tensor
    vision_feature_offset: torch.Tensor

    @classmethod
    def allocate(
        cls,
        device: torch.device | str,
        *,
        max_patches: int = 6400,
        patch_features: int = VISION_PATCH_FEATURES,
    ) -> Wan22VisionInputs:
        def zeros(shape: tuple[int, ...] | int, dtype: torch.dtype) -> torch.Tensor:
            return torch.zeros(shape, dtype=dtype, device=device)

        return cls(
            vision_pixel_values=zeros((max_patches, patch_features), torch.float32),
            vision_position_ids=zeros((max_patches, 2), torch.int64),
            vision_cu_seqlens=zeros(2, torch.int32),
            vision_num_patches=zeros(1, torch.int32),
            vision_num_features=zeros(1, torch.int32),
            vision_slot=torch.full((1,), -1, dtype=torch.int32, device=device),
            vision_generation=zeros(1, torch.int64),
            vision_feature_offset=zeros(1, torch.int32),
        )

    def buffers(self) -> dict[str, torch.Tensor]:
        return {name: getattr(self, name) for name in self.__dataclass_fields__}


class Wan22VisionEncoder(nn.Module):
    """CUDA-graph-safe `AutoencoderKLWan` first-frame encoder over row-broken `16x16` CHW patches."""

    def __init__(
        self,
        vae: AutoencoderKLWan,
        *,
        patch_capacity: int,
        canvases: Sequence[tuple[int, int]],
        max_spatial_patches: int,
    ) -> None:
        super().__init__()
        self.vae = vae
        self.patch_capacity = int(patch_capacity)
        self.canvases = tuple((int(w), int(h)) for w, h in canvases)
        self.max_spatial_patches = int(max_spatial_patches)

        cfg = vae.config
        self.latent_channels = int(cfg.z_dim)
        vae_dtype = next(vae.encoder.parameters()).dtype
        device = next(vae.encoder.parameters()).device

        mean = torch.tensor(cfg.latents_mean, dtype=vae_dtype, device=device).view(
            1, self.latent_channels, 1, 1, 1
        )
        inv_std = (1.0 / torch.tensor(cfg.latents_std, dtype=vae_dtype, device=device)).view(
            1, self.latent_channels, 1, 1, 1
        )
        self.register_buffer("latents_mean", mean.contiguous(), persistent=False)
        self.register_buffer("latents_inv_std", inv_std.contiguous(), persistent=False)
        self.register_buffer(
            "patch_arange",
            torch.arange(self.patch_capacity, dtype=torch.int64, device=device),
            persistent=False,
        )
        for idx, (w, h) in enumerate(self.canvases):
            gy = (torch.arange(h, dtype=torch.float32, device=device) + 0.5) / float(h)
            gx = (torch.arange(w, dtype=torch.float32, device=device) + 0.5) / float(w)
            self.register_buffer(f"canvas_gy_{idx}", gy.view(1, h, 1), persistent=False)
            self.register_buffer(f"canvas_gx_{idx}", gx.view(1, 1, w), persistent=False)

    def _unpatch_to_canvas(
        self,
        pixels: torch.Tensor,
        position_ids: torch.Tensor,
        num_patches: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Scatter `[P, 768]` CHW `16x16` `[-1, 1]` patches into `[1, 3, 1344, 1344]`."""
        device = pixels.device
        valid = self.patch_arange < num_patches.reshape(1).to(torch.int64)
        rows = torch.where(valid, position_ids[:, 0].clamp(0, _UNPATCH_MAX_GRID_SIDE - 1), 0)
        cols = torch.where(valid, position_ids[:, 1].clamp(0, _UNPATCH_MAX_GRID_SIDE - 1), 0)
        grid_h = (torch.where(valid, rows, 0).amax() + 1).clamp(1, _UNPATCH_MAX_GRID_SIDE)
        grid_w = (torch.where(valid, cols, 0).amax() + 1).clamp(1, _UNPATCH_MAX_GRID_SIDE)

        patches = pixels.view(self.patch_capacity, 3, VISION_PATCH_SIZE, VISION_PATCH_SIZE)
        patches = torch.where(valid.view(self.patch_capacity, 1, 1, 1), patches, 0.0)
        sink_cell = _UNPATCH_MAX_GRID_SIDE * _UNPATCH_MAX_GRID_SIDE
        grid_buf = torch.zeros(
            (sink_cell + 1, 3, VISION_PATCH_SIZE, VISION_PATCH_SIZE),
            dtype=torch.float32,
            device=device,
        )
        cell_idx = torch.where(valid, rows * _UNPATCH_MAX_GRID_SIDE + cols, sink_cell)
        grid_buf.index_copy_(0, cell_idx, patches)

        canvas = (
            grid_buf[:sink_cell]
            .view(_UNPATCH_MAX_GRID_SIDE, _UNPATCH_MAX_GRID_SIDE, 3, VISION_PATCH_SIZE, VISION_PATCH_SIZE)
            .permute(2, 0, 3, 1, 4)
            .reshape(1, 3, _UNPATCH_MAX_PIXELS_SIDE, _UNPATCH_MAX_PIXELS_SIDE)
            .contiguous()
        )
        act_h = (grid_h * VISION_PATCH_SIZE).to(torch.float32)
        act_w = (grid_w * VISION_PATCH_SIZE).to(torch.float32)
        return canvas, act_h, act_w

    def _sample_active_region(
        self,
        canvas: torch.Tensor,
        act_h: torch.Tensor,
        act_w: torch.Tensor,
        gy: torch.Tensor,
        gx: torch.Tensor,
    ) -> torch.Tensor:
        """Zero-sync bilinear resample of `canvas[:, :, :act_h, :act_w]` onto `(gy, gx)`."""
        h_scale = act_h / float(_UNPATCH_MAX_PIXELS_SIDE)
        w_scale = act_w / float(_UNPATCH_MAX_PIXELS_SIDE)
        norm_y = (gy * h_scale) * 2.0 - 1.0
        norm_x = (gx * w_scale) * 2.0 - 1.0
        h_out = gy.shape[1]
        w_out = gx.shape[2]
        grid = torch.stack(
            (norm_x.expand(1, h_out, w_out), norm_y.expand(1, h_out, w_out)),
            dim=-1,
        )
        return F.grid_sample(canvas, grid, mode="bilinear", padding_mode="border", align_corners=False)

    def encode_single_frame_canvas(self, rgb_m11: torch.Tensor) -> torch.Tensor:
        """Encode `[1, 3, H, W]` in `[-1, 1]` into padded `[max_spatial_patches, 192]` normalized latents."""
        vae_dtype = next(self.vae.encoder.parameters()).dtype
        video_1f = rgb_m11.unsqueeze(2).to(dtype=vae_dtype)  # [1, 3, 1, H, W]
        z_mean = self.vae.encode(video_1f).latent_dist.mean
        mean = self.latents_mean.to(device=z_mean.device, dtype=z_mean.dtype)
        inv_std = self.latents_inv_std.to(device=z_mean.device, dtype=z_mean.dtype)
        z_norm = (z_mean - mean) * inv_std
        packed = pack_wan_latents(z_norm).squeeze(0)  # [(H//32)*(W//32), 192]
        if packed.shape[0] < self.max_spatial_patches:
            pad = packed.new_zeros((self.max_spatial_patches - packed.shape[0], packed.shape[1]))
            packed = torch.cat((packed, pad), dim=0)
        return packed[: self.max_spatial_patches].contiguous()

    def forward(
        self,
        pixels: torch.Tensor,
        position_ids: torch.Tensor,
        num_patches: torch.Tensor,
    ) -> torch.Tensor:
        """Return `[num_canvases, max_spatial_patches, 192]` normalized first-frame latents."""
        canvas, act_h, act_w = self._unpatch_to_canvas(pixels, position_ids, num_patches)
        encoded_per_canvas: list[torch.Tensor] = []
        for idx in range(len(self.canvases)):
            gy = getattr(self, f"canvas_gy_{idx}")
            gx = getattr(self, f"canvas_gx_{idx}")
            sampled = self._sample_active_region(canvas, act_h, act_w, gy, gx)
            encoded_per_canvas.append(self.encode_single_frame_canvas(sampled))
        return torch.stack(encoded_per_canvas, dim=0)


class PreparedWan22VisionGeneration(nn.Module):
    """CUDA-graph-capturable `VISION` forward writing `Wan22VisionState` and completion records."""

    def __init__(
        self,
        encoder: Wan22VisionEncoder,
        inputs: Wan22VisionInputs,
        state: Wan22VisionState,
        *,
        completion_records: torch.Tensor,
        frame_index: torch.Tensor,
        submission_sequence: torch.Tensor,
        slots: int,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.inputs = inputs
        self.state = state
        self.completion_records = completion_records
        self.frame_index = frame_index
        self.submission_sequence = submission_sequence
        self.slots = int(slots)

        device = frame_index.device
        self.register_buffer("row_indices", torch.arange(1, dtype=torch.int64, device=device), persistent=False)
        self.register_buffer("slot_indices", torch.arange(self.slots, dtype=torch.int64, device=device), persistent=False)
        self.register_buffer("live_one", torch.ones((1,), dtype=torch.int32, device=device), persistent=False)
        self.register_buffer("zero_i64", torch.zeros((1,), dtype=torch.int64, device=device), persistent=False)
        self.register_buffer(
            "status_running", torch.tensor([STATUS_RUNNING], dtype=torch.int64, device=device), persistent=False
        )
        self.register_buffer(
            "status_error", torch.tensor([STATUS_ERROR], dtype=torch.int64, device=device), persistent=False
        )
        self.register_buffer("err_none", torch.tensor([0], dtype=torch.int64, device=device), persistent=False)
        self.register_buffer("err_bad", torch.tensor([1], dtype=torch.int64, device=device), persistent=False)

    def forward(self) -> None:
        inp = self.inputs
        st = self.state
        cap = self.encoder.patch_capacity

        raw_slot = inp.vision_slot.reshape(1).to(torch.long)
        raw_fslot = st.feature_slot.reshape(1).to(torch.long)
        gen = inp.vision_generation.reshape(1).to(torch.int64)
        num_p = inp.vision_num_patches.reshape(1).to(torch.int32)
        num_f = inp.vision_num_features.reshape(1).to(torch.int32)
        f_off = inp.vision_feature_offset.reshape(1).to(torch.int32)

        valid = (
            (raw_slot >= 0)
            & (raw_slot < self.slots)
            & (raw_fslot >= 0)
            & (raw_fslot < st.feature_slots)
            & (gen > 0)
            & (num_p > 0)
            & (num_p <= cap)
            & (num_f > 0)
            & (f_off == 0)
        )
        safe_slot = raw_slot.clamp(0, self.slots - 1)
        safe_fslot = raw_fslot.clamp(0, st.feature_slots - 1)

        encoded = self.encoder(
            inp.vision_pixel_values[:cap],
            inp.vision_position_ids[:cap],
            num_p.clamp(1, cap),
        ).to(dtype=st.ref_latents.dtype)

        cur_lat = st.ref_latents.index_select(0, safe_fslot)
        st.ref_latents.index_copy_(0, safe_fslot, torch.where(valid.view(1, 1, 1, 1), encoded.unsqueeze(0), cur_lat))

        cur_gen = st.generation.index_select(0, safe_slot)
        cur_cnt = st.count.index_select(0, safe_slot)
        st.generation.index_copy_(0, safe_slot, torch.where(valid, gen, cur_gen))
        st.count.index_copy_(0, safe_slot, torch.where(valid, num_f, cur_cnt))

        write_diffusion_completion(
            completion_records=self.completion_records,
            frame_index=self.frame_index,
            submission_sequence=self.submission_sequence,
            row_slot_ids=inp.vision_slot.reshape(1),
            row_generations=torch.where(gen > 0, gen, self.live_one.to(torch.int64)),
            live_rows=self.live_one,
            consumed_tokens=torch.where(valid, num_f.to(torch.int64), self.zero_i64),
            generated_tokens=self.zero_i64,
            status_value=torch.where(valid, self.status_running, self.status_error),
            error_code=torch.where(valid, self.err_none, self.err_bad),
            batch_capacity=1,
            row_indices=self.row_indices,
            slot_indices=self.slot_indices,
        )


class Wan22UMT5TextEncoder(nn.Module):
    """Zero-sync CUDA-graph-safe wrapper around `UMT5EncoderModel` matching `WanPipeline._get_t5_prompt_embeds`."""

    def __init__(
        self,
        text_encoder: UMT5EncoderModel,
        *,
        max_text_seq_len: int = MAX_TEXT_SEQ_LEN,
        visual_strip_token_ids: Sequence[int] = (),
    ) -> None:
        super().__init__()
        self.encoder = text_encoder.encoder
        self.max_text_seq_len = int(max_text_seq_len)
        self.embed_dim = int(text_encoder.config.d_model)
        self.pad_token_id = int(text_encoder.config.pad_token_id or 0)

        device = self.encoder.embed_tokens.weight.device
        strip_ids = [int(t) for t in visual_strip_token_ids]
        self.register_buffer(
            "strip_ids",
            torch.tensor(strip_ids, dtype=torch.int64, device=device),
            persistent=False,
        )
        self.register_buffer(
            "out_positions",
            torch.arange(self.max_text_seq_len, dtype=torch.int32, device=device),
            persistent=False,
        )

    def numeric_tensors(self) -> tuple[torch.Tensor, ...]:
        return (self.strip_ids,) if self.strip_ids.numel() > 0 else ()

    def encode_padded_ids(
        self,
        input_ids: torch.Tensor,
        seq_len: torch.Tensor,
    ) -> torch.Tensor:
        """Encode `[B, S]` token IDs with valid prefix lengths `seq_len` (`[B]`) into `[B, max_text_seq_len, D]`."""
        batch, s_cap = input_ids.shape
        device = input_ids.device
        target_dtype = self.encoder.embed_tokens.weight.dtype
        pos = torch.arange(s_cap, dtype=torch.int32, device=device).unsqueeze(0)
        clamped_len = seq_len.to(device=device, dtype=torch.int32).reshape(batch, 1).clamp(1, s_cap)
        valid = pos < clamped_len
        safe_ids = torch.where(valid, input_ids.to(torch.long), self.pad_token_id)

        # 4-D additive float bidirectional mask `[B, 1, S, S]` avoids Hugging Face
        # `create_bidirectional_mask`'s synchronizing `padding_mask.all()` check.
        key_mask = valid.unsqueeze(1).unsqueeze(2).expand(batch, 1, s_cap, s_cap)
        min_val = torch.finfo(target_dtype).min
        attn_mask = torch.where(
            key_mask,
            torch.zeros((), dtype=target_dtype, device=device),
            torch.full((), min_val, dtype=target_dtype, device=device),
        )

        hidden = self.encoder.embed_tokens(safe_ids)
        for layer_module in self.encoder.block:
            hidden = layer_module(hidden, attn_mask)
        hidden = self.encoder.final_layer_norm(hidden)

        # Match `WanPipeline._get_t5_prompt_embeds`: zero positions `>= seq_len` and pad/truncate to `max_text_seq_len`.
        hidden = torch.where(valid.unsqueeze(-1), hidden, 0)
        if s_cap < self.max_text_seq_len:
            pad = hidden.new_zeros((batch, self.max_text_seq_len - s_cap, hidden.shape[-1]))
            return torch.cat((hidden, pad), dim=1).contiguous()
        return hidden[:, : self.max_text_seq_len].contiguous()

    def forward(
        self,
        raw_ids: torch.Tensor,
        raw_len: torch.Tensor,
        vision_token_indices: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Strip visual placeholder tokens from `raw_ids` (`[T_in]`), encode up to `max_text_seq_len`, and return `(embeds, text_len)`."""
        t_in = int(raw_ids.shape[0])
        device = raw_ids.device
        pos = torch.arange(t_in, dtype=torch.int32, device=device)
        live = pos < raw_len.reshape(1).to(torch.int32).clamp(1, t_in)
        is_vis = torch.zeros_like(live)
        if vision_token_indices is not None:
            is_vis = is_vis | (vision_token_indices[:t_in] >= 0)
        if self.strip_ids.numel() > 0:
            is_vis = is_vis | (raw_ids[:t_in].unsqueeze(-1) == self.strip_ids.unsqueeze(0)).any(dim=-1)

        keep = live & (~is_vis)
        order = torch.argsort((~keep).to(torch.int32), dim=0, stable=True)
        compacted = raw_ids.index_select(0, order)
        s_cap = min(t_in, self.max_text_seq_len)
        text_len = keep.sum(dtype=torch.int32).clamp(1, s_cap).reshape(1)
        s_pos = torch.arange(s_cap, dtype=torch.int32, device=device)
        clean_ids = torch.where(s_pos < text_len, compacted[:s_cap], self.pad_token_id).unsqueeze(0)
        embeds = self.encode_padded_ids(clean_ids, text_len)
        return embeds, text_len.reshape(1, 1)


class Wan22Denoiser(nn.Module):
    """CUDA-graph-safe 30-layer `WanTransformer3DModel` CFG denoiser + UniPC-BH2 solver."""

    def __init__(
        self,
        transformer: WanTransformer3DModel,
        *,
        variants: Sequence[VideoVariant],
        uncond_prompt_embeds: torch.Tensor,
        max_spatial_patches: int,
        max_steps: int = MAX_STEPS,
        flow_shift: float = DEFAULT_FLOW_SHIFT,
        num_train_timesteps: int = 1000,
    ) -> None:
        super().__init__()
        if not variants:
            raise ValueError("Wan22Denoiser requires at least one VideoVariant")
        patch_counts = {video_variant_patch_tokens(v) for v in variants}
        if len(patch_counts) != 1:
            raise ValueError(f"all variants in one Wan22Denoiser must share patch_tokens, got {patch_counts}")

        self.transformer = transformer
        self.variants = tuple(variants)
        self.patch_tokens = next(iter(patch_counts))
        self.max_spatial_patches = int(max_spatial_patches)
        self.max_steps = int(max_steps)

        cfg = transformer.config
        self.in_channels = int(cfg.in_channels)
        self.out_channels = int(cfg.out_channels)
        self.patch_size = tuple(int(p) for p in cfg.patch_size)
        self.packed_dim = self.in_channels * self.patch_size[0] * self.patch_size[1] * self.patch_size[2]

        device = transformer.patch_embedding.weight.device
        dtype = transformer.patch_embedding.weight.dtype

        self.register_buffer(
            "uncond_prompt_embeds",
            uncond_prompt_embeds.detach().to(device=device, dtype=dtype).contiguous(),
            persistent=False,
        )

        # Precompute 3-D WanRotaryPosEmbed `(freqs_cos, freqs_sin)` and frame-0 token count for each variant.
        cos_list: list[torch.Tensor] = []
        sin_list: list[torch.Tensor] = []
        geom_rows: list[list[int]] = []
        f0_counts: list[int] = []
        for v in self.variants:
            t_lat = (v.frames - 1) // VAE_TEMPORAL_COMPRESSION + 1
            h_lat = v.height // VAE_SPATIAL_COMPRESSION
            w_lat = v.width // VAE_SPATIAL_COMPRESSION
            dummy = torch.empty((1, self.in_channels, t_lat, h_lat, w_lat), device=device, dtype=dtype)
            f_cos, f_sin = transformer.rope(dummy)
            cos_list.append(f_cos.squeeze(0).contiguous())  # [patch_tokens, 1, head_dim]
            sin_list.append(f_sin.squeeze(0).contiguous())
            geom_rows.append([v.width, v.height, v.frames])
            f0_counts.append(video_variant_spatial_patches(v))

        self.register_buffer("rope_cos_table", torch.stack(cos_list, dim=0), persistent=False)
        self.register_buffer("rope_sin_table", torch.stack(sin_list, dim=0), persistent=False)
        self.register_buffer(
            "variant_geom",
            torch.tensor(geom_rows, dtype=torch.int32, device=device),
            persistent=False,
        )
        self.register_buffer(
            "variant_f0_tokens",
            torch.tensor(f0_counts, dtype=torch.int32, device=device),
            persistent=False,
        )
        self.register_buffer(
            "token_arange",
            torch.arange(self.patch_tokens, dtype=torch.int32, device=device),
            persistent=False,
        )

        tables = build_wan_unipc_bh2_tables(
            max_steps=self.max_steps,
            flow_shift=flow_shift,
            num_train_timesteps=num_train_timesteps,
        )
        self.register_buffer("model_timesteps_table", tables.model_timesteps.to(device=device), persistent=False)
        self.register_buffer("sigma_table", tables.sigmas.to(device=device), persistent=False)
        self.register_buffer("use_corrector_table", tables.use_corrector.to(device=device), persistent=False)
        self.register_buffer("corr_x_table", tables.corr_x.to(device=device), persistent=False)
        self.register_buffer("corr_m2_table", tables.corr_m2.to(device=device), persistent=False)
        self.register_buffer("corr_m1_table", tables.corr_m1.to(device=device), persistent=False)
        self.register_buffer("corr_m0_table", tables.corr_m0.to(device=device), persistent=False)
        self.register_buffer("pred_x_table", tables.pred_x.to(device=device), persistent=False)
        self.register_buffer("pred_m1_table", tables.pred_m1.to(device=device), persistent=False)
        self.register_buffer("pred_m0_table", tables.pred_m0.to(device=device), persistent=False)

    def numeric_tensors(self) -> tuple[torch.Tensor, ...]:
        return (self.variant_geom, self.variant_f0_tokens, self.use_corrector_table)

    def _select_variant_index(
        self,
        image_width: torch.Tensor,
        image_height: torch.Tensor,
        video_frames: torch.Tensor,
    ) -> torch.Tensor:
        if len(self.variants) == 1:
            return torch.zeros((1,), dtype=torch.int64, device=image_width.device)
        target = torch.stack(
            (
                image_width.reshape(1).to(torch.int32),
                image_height.reshape(1).to(torch.int32),
                video_frames.reshape(1).to(torch.int32),
            ),
            dim=-1,
        )  # [1, 3]
        matches = (self.variant_geom == target).all(dim=-1).to(torch.int32)
        return matches.argmax(dim=0, keepdim=True).to(torch.int64)

    def _transformer_forward_packed(
        self,
        packed_latents: torch.Tensor,
        timestep_tokens: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        rotary_emb: tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        """Execute `WanTransformer3DModel` directly over packed `(B, patch_tokens, 192)` tokens."""
        tr = self.transformer
        model_dtype = tr.patch_embedding.weight.dtype
        # `patch_embedding` is `Conv3d(48, inner_dim, kernel_size=(1, 2, 2), stride=(1, 2, 2))`.
        # Permuting weight `(inner_dim, C, pt, ph, pw) -> (inner_dim, pt * ph * pw * C)` aligns
        # directly with `pack_wan_latents` (`thwpqc`) and `proj_out` without 5-D reshaping.
        w_in = tr.patch_embedding.weight.permute(0, 2, 3, 4, 1).reshape(tr.patch_embedding.out_channels, -1)
        b_in = tr.patch_embedding.bias
        hidden_states = F.linear(packed_latents.to(dtype=model_dtype), w_in, b_in).contiguous()

        ts_seq_len = timestep_tokens.shape[1]
        temb, timestep_proj, enc_states, _ = tr.condition_embedder(
            timestep_tokens.flatten(),
            encoder_hidden_states.to(dtype=model_dtype),
            None,
            timestep_seq_len=ts_seq_len,
        )
        timestep_proj = timestep_proj.unflatten(2, (6, -1))

        for block in tr.blocks:
            hidden_states = block(hidden_states, enc_states, timestep_proj, rotary_emb)

        shift, scale = (tr.scale_shift_table.unsqueeze(0) + temb.unsqueeze(2)).chunk(2, dim=2)
        shift = shift.squeeze(2)
        scale = scale.squeeze(2)
        hidden_states = (tr.norm_out(hidden_states.float()) * (1.0 + scale) + shift).type_as(hidden_states)
        return tr.proj_out(hidden_states)

    def unipc_step(
        self,
        latents: torch.Tensor,
        velocity: torch.Tensor,
        last_sample: torch.Tensor,
        model_output_0: torch.Tensor,
        model_output_1: torch.Tensor,
        step_index: int | torch.Tensor,
        total_steps: int | torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Apply one FP32 UniPC-BH2 step returning `(next_latents, new_last_sample, new_m0, new_m1)`."""
        device = latents.device
        step_idx = _normalize_step_index(step_index, device).clamp(0, self.max_steps - 1)
        total_idx = _normalize_step_index(total_steps, device).clamp(1, self.max_steps)

        def pick(table: torch.Tensor) -> torch.Tensor:
            return table[total_idx, step_idx].to(device=device).reshape(1, 1, 1)

        x = latents.to(torch.float32)
        v = velocity.to(torch.float32)
        prev_x = last_sample.to(torch.float32)
        m2 = model_output_0.to(torch.float32)
        m1 = model_output_1.to(torch.float32)

        sigma = pick(self.sigma_table)
        m_cur = x - sigma * v

        use_corr = pick(self.use_corrector_table)
        x_corr_candidate = (
            pick(self.corr_x_table) * prev_x
            + pick(self.corr_m2_table) * m2
            + pick(self.corr_m1_table) * m1
            + pick(self.corr_m0_table) * m_cur
        )
        x_corr = torch.where(use_corr, x_corr_candidate, x)

        x_next = (
            pick(self.pred_x_table) * x_corr
            + pick(self.pred_m1_table) * m_cur
            + pick(self.pred_m0_table) * m1
        )
        return x_next, x_corr, m1, m_cur

    def forward(
        self,
        latents: torch.Tensor,
        ref_first_frame: torch.Tensor,
        has_ref_image: torch.Tensor,
        cond_prompt_embeds: torch.Tensor,
        last_sample: torch.Tensor,
        model_output_0: torch.Tensor,
        model_output_1: torch.Tensor,
        step_index: int | torch.Tensor,
        total_steps: int | torch.Tensor,
        image_width: torch.Tensor,
        image_height: torch.Tensor,
        video_frames: torch.Tensor,
        guidance_scale: float | torch.Tensor = DEFAULT_GUIDANCE_SCALE,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run 2-pass CFG velocity prediction (with I2V `expand_timesteps` when active) and one UniPC-BH2 step."""
        device = latents.device
        v_idx = self._select_variant_index(image_width, image_height, video_frames)
        f_cos = self.rope_cos_table.index_select(0, v_idx)  # [1, patch_tokens, 1, head_dim]
        f_sin = self.rope_sin_table.index_select(0, v_idx)
        f0_count = self.variant_f0_tokens.index_select(0, v_idx).reshape(1)  # [1]

        is_i2v = has_ref_image.reshape(1) > 0
        is_frame0_tok = is_i2v.view(1, 1) & (self.token_arange.unsqueeze(0) < f0_count.unsqueeze(1))

        # Pad `ref_first_frame` (`[1, max_spatial_patches, 192]`) out to `patch_tokens` so frame-0
        # token positions `0..f0_count-1` substitute cleanly via `torch.where`.
        if self.max_spatial_patches < self.patch_tokens:
            ref_padded = F.pad(ref_first_frame, (0, 0, 0, self.patch_tokens - self.max_spatial_patches))
        else:
            ref_padded = ref_first_frame[:, : self.patch_tokens]
        model_input = torch.where(is_frame0_tok.unsqueeze(-1), ref_padded.to(latents.dtype), latents)

        step_idx = _normalize_step_index(step_index, device).clamp(0, self.max_steps - 1)
        total_idx = _normalize_step_index(total_steps, device).clamp(1, self.max_steps)
        t_scalar = self.model_timesteps_table[total_idx, step_idx].reshape(1, 1).expand(1, self.patch_tokens)
        timestep_tokens = torch.where(is_frame0_tok, torch.zeros_like(t_scalar), t_scalar)

        rotary_emb = (f_cos, f_sin)
        v_cond = self._transformer_forward_packed(
            model_input, timestep_tokens, cond_prompt_embeds, rotary_emb
        ).float()
        v_uncond = self._transformer_forward_packed(
            model_input, timestep_tokens, self.uncond_prompt_embeds, rotary_emb
        ).float()

        if isinstance(guidance_scale, torch.Tensor):
            scale = guidance_scale.to(device=device, dtype=torch.float32).reshape(1, 1, 1)
        else:
            scale = torch.full((1, 1, 1), float(guidance_scale), dtype=torch.float32, device=device)
        velocity = torch.where(scale == 1.0, v_cond, v_uncond + scale * (v_cond - v_uncond))

        return self.unipc_step(
            latents,
            velocity,
            last_sample,
            model_output_0,
            model_output_1,
            step_index,
            total_steps,
        )


class Wan22VideoDecoder(nn.Module):
    """CUDA-graph-safe causal 3-D `AutoencoderKLWan` decoder outputting BT.709 limited-range NV12."""

    def __init__(
        self,
        vae: AutoencoderKLWan,
        *,
        variant: VideoVariant,
    ) -> None:
        super().__init__()
        self.vae = vae
        self.variant = variant
        self.t_lat = (variant.frames - 1) // VAE_TEMPORAL_COMPRESSION + 1
        self.h_lat = variant.height // VAE_SPATIAL_COMPRESSION
        self.w_lat = variant.width // VAE_SPATIAL_COMPRESSION
        self.pph = variant.height // SPATIAL_PATCH_STRIDE
        self.ppw = variant.width // SPATIAL_PATCH_STRIDE
        self.f0_tokens = self.pph * self.ppw
        self.patch_tokens = self.t_lat * self.f0_tokens

        cfg = vae.config
        self.latent_channels = int(cfg.z_dim)
        vae_dtype = next(vae.decoder.parameters()).dtype
        device = next(vae.decoder.parameters()).device

        mean = torch.tensor(cfg.latents_mean, dtype=vae_dtype, device=device).view(
            1, self.latent_channels, 1, 1, 1
        )
        std = torch.tensor(cfg.latents_std, dtype=vae_dtype, device=device).view(
            1, self.latent_channels, 1, 1, 1
        )
        self.register_buffer("latents_mean", mean.contiguous(), persistent=False)
        self.register_buffer("latents_std", std.contiguous(), persistent=False)
        self.register_buffer(
            "token_arange",
            torch.arange(self.patch_tokens, dtype=torch.int32, device=device),
            persistent=False,
        )

    def forward(
        self,
        packed_latents: torch.Tensor,
        ref_first_frame: torch.Tensor | None = None,
        has_ref_image: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Decode `(1, patch_tokens, 192)` into BT.709 limited-range NV12 `uint8[1, T, H * 3 // 2, W]`."""
        lat = packed_latents
        if ref_first_frame is not None and has_ref_image is not None:
            is_f0 = (has_ref_image.reshape(1, 1) > 0) & (self.token_arange.unsqueeze(0) < self.f0_tokens)
            if ref_first_frame.shape[1] < self.patch_tokens:
                ref_pad = F.pad(ref_first_frame, (0, 0, 0, self.patch_tokens - ref_first_frame.shape[1]))
            else:
                ref_pad = ref_first_frame[:, : self.patch_tokens]
            lat = torch.where(is_f0.unsqueeze(-1), ref_pad.to(lat.dtype), lat)

        z_5d = unpack_wan_latents(
            lat,
            channels=self.latent_channels,
            ppf=self.t_lat,
            pph=self.pph,
            ppw=self.ppw,
        )
        vae_dtype = next(self.vae.decoder.parameters()).dtype
        mean = self.latents_mean.to(device=z_5d.device, dtype=vae_dtype)
        std = self.latents_std.to(device=z_5d.device, dtype=vae_dtype)
        z_raw = z_5d.to(dtype=vae_dtype) * std + mean

        rgb_video = self.vae._decode(z_raw).sample  # [1, 3, T, H, W] in [-1, 1]
        return unit_range_rgb_to_nv12_bt709_limited(rgb_video)
