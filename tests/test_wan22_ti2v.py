# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Tests for Wan2.2-TI2V-5B (`/v1/videos` T2V + I2V): NV12 math, UniPC schedule, Diffusers parity, and CUDA graphs."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from diffusers.models.autoencoders.autoencoder_kl_wan import AutoencoderKLWan
from diffusers.models.transformers.transformer_wan import WanTransformer3DModel
from diffusers.schedulers.scheduling_unipc_multistep import UniPCMultistepScheduler
from ignition.errors import UsageError
from ignition.parameters import ParameterContext, VisionParameters
from ignition.preparation import runtime_core_pb2 as pb
from ignition.preparation.rebuild_manifest import declared_views
from jinja2 import Environment
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import UMT5Config, UMT5EncoderModel

from hyperflare_diffusion_recipes.cli import main as cli_main
from hyperflare_diffusion_recipes.components.nv12 import (
    unit_range_rgb_to_nv12_bt709_limited,
)
from hyperflare_diffusion_recipes.components.preparation import (
    STATUS_ERROR,
    STATUS_FINISHED,
    STATUS_RUNNING,
)
from hyperflare_diffusion_recipes.parameters import (
    DiffusionVideoVariantsParameters,
    VideoVariant,
    parse_video_variants,
)
from hyperflare_diffusion_recipes.recipes import resolve
from hyperflare_diffusion_recipes.recipes.wan22_ti2v.bootstrap import (
    PreparationConfig,
    extract_wan22_token_ids,
    prepare_from_modules,
    prepare_wan22_frontend_and_assets,
)
from hyperflare_diffusion_recipes.recipes.wan22_ti2v.model import (
    Wan22Denoiser,
    Wan22UMT5TextEncoder,
    build_wan_unipc_bh2_tables,
    pack_wan_latents,
)
from hyperflare_diffusion_recipes.recipes.wan22_ti2v.recipe import (
    DEFAULT_FLOW_SHIFT,
    DEFAULT_GUIDANCE_SCALE,
    DEFAULT_STEPS,
    RECIPE,
    VIDEO_FPS,
    WAN22_TI2V_CHAT_TEMPLATE,
    WAN_IMAGE_BREAK_TOKEN,
    WAN_IMAGE_END_TOKEN,
    WAN_IMAGE_TOKEN,
    Wan22TI2VParameters,
    video_variant_patch_tokens,
)


def _build_synthetic_umt5_tokenizer_dir(root: Path) -> Path:
    """Create a minimal UMT5 tokenizer directory with `</s>` and `<extra_id_0..2>`."""
    root.mkdir(parents=True, exist_ok=True)
    vocab: dict[str, int] = {"<pad>": 0, "</s>": 1, "<s>": 2, "<unk>": 3}
    words = ["cinematic", "golden", "retriever", "running", "beach", "waves", "sunset", "bad", "blur"]
    for idx, w in enumerate(words, start=4):
        vocab[w] = idx
    for i in range(4 + len(words), 60):
        vocab[f"tok_{i}"] = i
    vocab[WAN_IMAGE_END_TOKEN] = 61
    vocab[WAN_IMAGE_BREAK_TOKEN] = 62
    vocab[WAN_IMAGE_TOKEN] = 63

    tok = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok.add_special_tokens(
        ["<pad>", "</s>", "<s>", "<unk>", WAN_IMAGE_TOKEN, WAN_IMAGE_BREAK_TOKEN, WAN_IMAGE_END_TOKEN]
    )
    tok.save(str(root / "tokenizer.json"))
    (root / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "clean_up_tokenization_spaces": False,
                "eos_token": "</s>",
                "pad_token": "<pad>",
                "unk_token": "<unk>",
                "additional_special_tokens": [
                    WAN_IMAGE_TOKEN,
                    WAN_IMAGE_BREAK_TOKEN,
                    WAN_IMAGE_END_TOKEN,
                ],
            }
        ),
        encoding="utf-8",
    )
    return root


def _build_tiny_wan_modules(
    dtype: torch.dtype = torch.bfloat16,
) -> tuple[UMT5EncoderModel, WanTransformer3DModel, AutoencoderKLWan]:
    torch.manual_seed(7)
    t5_cfg = UMT5Config(
        vocab_size=64,
        d_model=32,
        d_kv=8,
        num_heads=4,
        d_ff=64,
        num_layers=2,
        dropout_rate=0.0,
    )
    text_encoder = UMT5EncoderModel(t5_cfg).to(dtype).eval()

    transformer = WanTransformer3DModel(
        patch_size=(1, 2, 2),
        num_attention_heads=2,
        attention_head_dim=24,
        in_channels=8,
        out_channels=8,
        text_dim=32,
        freq_dim=16,
        ffn_dim=64,
        num_layers=2,
        cross_attn_norm=True,
        qk_norm="rms_norm_across_heads",
        rope_max_seq_len=64,
    ).to(dtype).eval()
    # Match `from_pretrained(..., torch_dtype=torch.bfloat16)` `_keep_in_fp32_modules`.
    transformer.scale_shift_table.data = transformer.scale_shift_table.data.to(torch.float32)
    transformer.condition_embedder.time_embedder.to(torch.float32)

    vae = AutoencoderKLWan(
        base_dim=16,
        decoder_base_dim=16,
        z_dim=8,
        dim_mult=[1, 1, 1, 1],
        num_res_blocks=1,
        temperal_downsample=[False, True, True],
        latents_mean=[0.1 * i for i in range(8)],
        latents_std=[0.5 + 0.05 * i for i in range(8)],
        is_residual=False,
        in_channels=12,
        out_channels=12,
        patch_size=2,
        scale_factor_temporal=4,
        scale_factor_spatial=16,
    ).to(dtype).eval()
    return text_encoder, transformer, vae


def test_wan22_parameters_and_cli_help(capsys):
    resolved = resolve("wan2.2-ti2v-5b")
    assert resolved.recipe is RECIPE
    assert resolved.checkpoint.repository == "Wan-AI/Wan2.2-TI2V-5B-Diffusers"
    assert resolved.recipe.parameters.steps == DEFAULT_STEPS
    assert resolved.recipe.parameters.quantization == "bf16"

    variants = resolved.recipe.parameters.video_variants.parsed()
    assert [v.label for v in variants] == [
        "832x480x49",
        "480x832x49",
        "1280x704x49",
        "704x1280x49",
    ]
    assert video_variant_patch_tokens(variants[0]) == video_variant_patch_tokens(variants[1]) == 5070
    assert video_variant_patch_tokens(variants[2]) == video_variant_patch_tokens(variants[3]) == 11440

    ctx = ParameterContext(recipe=resolved.recipe, checkpoint=resolved.checkpoint)
    with pytest.raises(UsageError, match="divisible by 32"):
        Wan22TI2VParameters(
            video_variants=DiffusionVideoVariantsParameters(catalog="850x480x49", spatial_multiple=32)
        ).validate(ctx)
    with pytest.raises(UsageError, match="4k \\+ 1"):
        parse_video_variants("832x480x48", spatial_multiple=32, temporal_stride=4)

    with pytest.raises(SystemExit) as exc:
        cli_main(["export", "wan2.2-ti2v-5b", "--help"])
    assert exc.value.code == 0
    out = capsys.readouterr().out
    for flag in ("--video-variants", "--steps", "--quantization", "--vae-tiling"):
        assert flag in out


def test_nv12_bt709_limited_range_exact_colors():
    # Build 2 frames of 4x4 RGB in [-1, 1]: frame 0 split top=black (-1), bottom=white (+1);
    # frame 1 uniform pure red (+1, -1, -1).
    rgb = torch.full((1, 3, 2, 4, 4), -1.0, dtype=torch.float32)
    rgb[0, :, 0, 2:, :] = 1.0  # Bottom half white on frame 0.
    rgb[0, 0, 1, :, :] = 1.0   # Pure red on frame 1.
    nv12 = unit_range_rgb_to_nv12_bt709_limited(rgb)
    assert nv12.dtype == torch.uint8
    assert tuple(nv12.shape) == (1, 2, 6, 4)

    # Frame 0 luma: top 2 rows = 16 (studio black), bottom 2 rows = 235 (studio white); chroma neutral = 128.
    assert torch.all(nv12[0, 0, :2, :] == 16)
    assert torch.all(nv12[0, 0, 2:4, :] == 235)
    assert torch.all(nv12[0, 0, 4:, :] == 128)

    # Frame 1 pure red (1, 0, 0): Y = round(16 + 219 * 0.2126) = 63, Cb = 102, Cr = 240.
    assert torch.all(nv12[0, 1, :4, :] == 63)
    assert torch.all(nv12[0, 1, 4:, 0::2] == 102)
    assert torch.all(nv12[0, 1, 4:, 1::2] == 240)


def test_wan22_chat_template_and_frontend_assets(tmp_path: Path):
    tok_dir = _build_synthetic_umt5_tokenizer_dir(tmp_path / "tok")
    image_id, break_id, end_id, eos_id, neg_ids = extract_wan22_token_ids(
        tok_dir, vocab_size=64, negative_prompt="bad blur"
    )
    assert (image_id, break_id, end_id, eos_id) == (63, 62, 61, 1)
    assert neg_ids[-1] == 1

    env = Environment()
    tmpl = env.from_string(WAN22_TI2V_CHAT_TEMPLATE)
    t2v_rendered = tmpl.render(messages=[{"role": "user", "content": "golden retriever"}])
    assert t2v_rendered == "golden retriever</s>"

    i2v_rendered = tmpl.render(
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": "image://0"}},
                    {"type": "text", "text": "golden retriever"},
                ],
            }
        ]
    )
    assert i2v_rendered == f"{WAN_IMAGE_TOKEN}golden retriever</s>"

    frontend, assets = prepare_wan22_frontend_and_assets(tok_dir, enable_vision=True)
    assert "max_side_patch_merge" in frontend["image"]
    assert "tokenizer" in assets and "chat_template" in assets


def test_wan_unipc_bh2_tables_match_diffusers_scheduler():
    torch.manual_seed(0)
    max_steps = 16
    tables = build_wan_unipc_bh2_tables(max_steps=max_steps, flow_shift=DEFAULT_FLOW_SHIFT)

    for num_steps in (1, 2, 5, 12):
        sched = UniPCMultistepScheduler(
            prediction_type="flow_prediction",
            use_flow_sigmas=True,
            use_karras_sigmas=False,
            flow_shift=DEFAULT_FLOW_SHIFT,
            final_sigmas_type="zero",
            solver_order=2,
            solver_type="bh2",
            predict_x0=True,
            lower_order_final=True,
            num_train_timesteps=1000,
        )
        sched.set_timesteps(num_steps)
        assert torch.allclose(
            tables.model_timesteps[num_steps, :num_steps],
            sched.timesteps.to(torch.float32),
        )

        x_ref = torch.randn((1, 8, 16), dtype=torch.float32)
        x_ours = x_ref.clone()
        last_s = torch.zeros_like(x_ours)
        m0 = torch.zeros_like(x_ours)
        m1 = torch.zeros_like(x_ours)

        for i in range(num_steps):
            v = torch.randn_like(x_ref) * 0.25
            t = sched.timesteps[i]
            x_ref = sched.step(v, t, x_ref, return_dict=False)[0]

            sigma = tables.sigmas[num_steps, i]
            m_cur = x_ours - sigma * v
            if bool(tables.use_corrector[num_steps, i].item()):
                x_corr = (
                    tables.corr_x[num_steps, i] * last_s
                    + tables.corr_m2[num_steps, i] * m0
                    + tables.corr_m1[num_steps, i] * m1
                    + tables.corr_m0[num_steps, i] * m_cur
                )
            else:
                x_corr = x_ours
            x_ours = (
                tables.pred_x[num_steps, i] * x_corr
                + tables.pred_m1[num_steps, i] * m_cur
                + tables.pred_m0[num_steps, i] * m1
            )
            last_s, m0, m1 = x_corr, m1, m_cur

        assert (x_ours - x_ref).abs().max().item() < 1e-5


def test_wan22_umt5_and_denoiser_match_eager_diffusers_cpu():
    # Use FP32 on CPU to avoid oneDNN BF16 Conv3d SIGFPE while testing tighter FP32 parity.
    text_encoder, transformer, _ = _build_tiny_wan_modules(dtype=torch.float32)
    stage = Wan22UMT5TextEncoder(
        text_encoder,
        max_text_seq_len=16,
        visual_strip_token_ids=(61, 62, 63),
    ).eval()

    # Raw sequence containing leading row-broken image tokens [63, 63, 62, 63, 63, 61] + prompt [4, 5, 6, 1] + pad.
    raw_ids = torch.tensor([63, 63, 62, 63, 63, 61, 4, 5, 6, 1, 0, 0, 0, 0, 0, 0], dtype=torch.long)
    raw_vis = torch.tensor([0, 1, -1, 2, 3, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1], dtype=torch.int32)
    raw_len = torch.tensor([10], dtype=torch.int32)

    clean_ids = torch.tensor([[4, 5, 6, 1] + [0] * 12], dtype=torch.long)
    clean_mask = torch.tensor([[1, 1, 1, 1] + [0] * 12], dtype=torch.long)
    with torch.no_grad():
        ref_out = text_encoder(clean_ids, clean_mask).last_hidden_state.clone()
        ref_out[:, 4:] = 0
        ours_out, ours_len = stage(raw_ids, raw_len, raw_vis)

    assert int(ours_len.item()) == 4
    assert torch.equal(ours_out, ref_out)

    # Verify packed denoiser matches 5-D WanTransformer3DModel across two shared-token variants: 64x32x5 and 32x64x5.
    v_land = VideoVariant(width=64, height=32, frames=5)  # t_lat=2, pph=1, ppw=2 -> 4 tokens
    v_port = VideoVariant(width=32, height=64, frames=5)  # t_lat=2, pph=2, ppw=1 -> 4 tokens
    uncond = torch.randn((1, 16, 32), dtype=torch.float32)
    cond = torch.randn((1, 16, 32), dtype=torch.float32)
    denoiser = Wan22Denoiser(
        transformer,
        variants=(v_land, v_port),
        uncond_prompt_embeds=uncond,
        max_spatial_patches=2,
        max_steps=8,
    ).eval()

    for variant in (v_land, v_port):
        t_lat = 2
        h_lat = variant.height // 16
        w_lat = variant.width // 16
        z5 = torch.randn((1, 8, t_lat, h_lat, w_lat), dtype=torch.float32)
        ref_z0_5d = torch.randn((1, 8, 1, h_lat, w_lat), dtype=torch.float32)
        packed_z = pack_wan_latents(z5)
        packed_z0 = pack_wan_latents(ref_z0_5d)

        # Test I2V mode (`has_ref_image=1`): frame 0 replaced by z_0, timestep=0 on frame 0 and t on frame 1.
        t_val = float(denoiser.model_timesteps_table[4, 0].item())
        z_in_5d = z5.clone()
        z_in_5d[:, :, :1] = ref_z0_5d
        f0_toks = (h_lat // 2) * (w_lat // 2)
        ts_vec = torch.tensor([[0.0] * f0_toks + [t_val] * (4 - f0_toks)], dtype=torch.float32)
        with torch.no_grad():
            v_c_ref = transformer(z_in_5d, ts_vec, cond, return_dict=False)[0].float()
            v_u_ref = transformer(z_in_5d, ts_vec, uncond, return_dict=False)[0].float()
            v_cfg_ref = pack_wan_latents(v_u_ref + DEFAULT_GUIDANCE_SCALE * (v_c_ref - v_u_ref))
            next_ref, _, _, _ = denoiser.unipc_step(
                packed_z,
                v_cfg_ref,
                torch.zeros_like(packed_z),
                torch.zeros_like(packed_z),
                torch.zeros_like(packed_z),
                step_index=0,
                total_steps=4,
            )
            next_ours, _, _, _ = denoiser(
                packed_z,
                packed_z0,
                torch.tensor([1], dtype=torch.int32),
                cond,
                torch.zeros_like(packed_z),
                torch.zeros_like(packed_z),
                torch.zeros_like(packed_z),
                step_index=0,
                total_steps=4,
                image_width=torch.tensor([variant.width], dtype=torch.int32),
                image_height=torch.tensor([variant.height], dtype=torch.int32),
                video_frames=torch.tensor([variant.frames], dtype=torch.int32),
                guidance_scale=DEFAULT_GUIDANCE_SCALE,
            )
        assert (next_ours - next_ref).abs().max().item() < 1e-4


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for graph capture parity")
@pytest.mark.parametrize("quantization", ["bf16", "mxfp8"])
def test_wan22_cuda_graph_capture_t2v_i2v_and_weight_declarations(tmp_path: Path, quantization: str):
    tok_dir = _build_synthetic_umt5_tokenizer_dir(tmp_path / f"tok_{quantization}")
    text_encoder, transformer, vae = _build_tiny_wan_modules()

    if quantization == "mxfp8":
        # b12x MXFP8 blockscaled GEMMs require 128-aligned input widths (`d_model=128, d_ff=256, inner_dim=128`).
        t5_cfg_128 = UMT5Config(
            vocab_size=64,
            d_model=128,
            d_kv=32,
            num_heads=4,
            d_ff=256,
            num_layers=2,
            dropout_rate=0.0,
        )
        text_encoder = UMT5EncoderModel(t5_cfg_128).to(torch.bfloat16).eval()
        transformer = WanTransformer3DModel(
            patch_size=(1, 2, 2),
            num_attention_heads=4,
            attention_head_dim=32,
            in_channels=8,
            out_channels=8,
            text_dim=128,
            freq_dim=32,
            ffn_dim=256,
            num_layers=2,
            cross_attn_norm=True,
            qk_norm="rms_norm_across_heads",
            rope_max_seq_len=64,
        ).to(torch.bfloat16).eval()
        transformer.scale_shift_table.data = transformer.scale_shift_table.data.to(torch.float32)
        transformer.condition_embedder.time_embedder.to(torch.float32)

    params = Wan22TI2VParameters(
        video_variants=DiffusionVideoVariantsParameters(
            catalog="64x32x5,32x64x5",
            spatial_multiple=32,
            min_side=32,
            max_side=256,
            temporal_stride=4,
            min_frames=5,
            max_frames=17,
        ),
        steps=4,
        quantization=quantization,
        max_concurrency=2,
        vision=VisionParameters(),
    )
    cfg = PreparationConfig(parameters=params, retain_graphs=True)
    prepared = prepare_from_modules(
        text_encoder=text_encoder,
        transformer=transformer,
        vae=vae,
        tokenizer_dir=tok_dir,
        config=cfg,
        text_buckets=(16, 32),
        patch_capacities=(16, 32),
        features_per_request=8,
        max_text_seq_len=16,
        negative_prompt="bad blur",
    )

    # Consolidated denoise graph: 64x32x5 and 32x64x5 share 4 patch tokens -> 1 denoise_b1_p4 graph!
    assert "denoise_b1_p4" in prepared.graphs
    assert "decode_b1_64x32x5" in prepared.graphs
    assert "decode_b1_32x64x5" in prepared.graphs
    assert "vision_p16" in prepared.graphs

    contract = prepared.server_config["model_contract"]
    assert contract["frontend"]["position_dimensions"] == 0
    assert contract["frontend"]["image_tokens"]["span"] is None
    decode_outs = [
        out
        for g in contract["graphs"]
        if g["graph"] == "decode_b1_64x32x5"
        for out in g["outputs"]
    ]
    assert len(decode_outs) == 1
    assert decode_outs[0]["kind"] == pb.VIDEO_NV12_U8
    assert decode_outs[0]["rate_hz"] == VIDEO_FPS
    assert prepared.server_config["reserve_bytes"] > 0

    views = list(declared_views(prepared.rebuild_weights))
    assert len(views) > 0

    # Replay T2V pipeline (`vision_feature_slot = -1`) and verify FINISHED completion + valid NV12 ranges.
    b = prepared.buffers
    b["frame_index"].fill_(0)
    b["submission_sequence"].fill_(10)
    b["live_rows"].fill_(1)
    b["row_slot_ids"].fill_(-1)
    b["row_slot_ids"][0] = 0
    b["row_generations"].fill_(0)
    b["row_generations"][0] = 3
    b["request_state_rows"].fill_(0)
    b["request_state_rows"][0, 0] = 1
    b["sampling_seed"][0] = 1234
    b["image_width"].fill_(64)
    b["image_height"].fill_(32)
    b["video_frames"].fill_(5)
    b["diffusion_step_count"].fill_(3)
    b["guidance_scale"].fill_(5.0)
    b["vision_feature_slot"].fill_(-1)
    b["vision_token_indices"].fill_(-1)
    b["token_ids"].zero_()
    b["token_ids"][:4] = torch.tensor([4, 5, 6, 1], dtype=torch.int32, device="cuda")
    b["query_lengths"].fill_(4)

    prepared.graphs["encode_b1_t16"].replay()
    torch.cuda.synchronize()
    assert int(b["completion_records"][0, 0, 5].item()) == STATUS_RUNNING

    for step in range(3):
        b["diffusion_step_index"].fill_(step)
        prepared.graphs["denoise_b1_p4"].replay()
    prepared.graphs["decode_b1_64x32x5"].replay()
    torch.cuda.synchronize()

    assert int(b["completion_records"][0, 0, 5].item()) == STATUS_FINISHED
    nv12_t2v = b["nv12_output_64x32x5"].clone()
    assert tuple(nv12_t2v.shape) == (1, 5, 48, 64)
    assert int(nv12_t2v[:, :, :32, :].min().item()) >= 16
    assert int(nv12_t2v[:, :, :32, :].max().item()) <= 235
    assert int(nv12_t2v[:, :, 32:, :].min().item()) >= 16
    assert int(nv12_t2v[:, :, 32:, :].max().item()) <= 240

    # Replay I2V pipeline (`vision_p16` -> `encode_b1_t16` with `vision_feature_slot = 0`) and verify output changes.
    b["vision_slot"].fill_(0)
    b["vision_generation"].fill_(4)
    b["vision_feature_slot"].fill_(0)
    b["vision_num_patches"].fill_(8)
    b["vision_num_features"].fill_(2)
    b["vision_cu_seqlens"][0] = 0
    b["vision_cu_seqlens"][1] = 8
    b["vision_feature_offset"].fill_(0)
    b["vision_pixel_values"][:8].fill_(0.75)
    for idx in range(8):
        b["vision_position_ids"][idx, 0] = idx // 4
        b["vision_position_ids"][idx, 1] = idx % 4
    prepared.graphs["vision_p16"].replay()
    torch.cuda.synchronize()
    assert int(b["completion_records"][0, 0, 5].item()) == STATUS_RUNNING

    b["row_generations"][0] = 4
    b["vision_feature_slot"].fill_(0)
    b["token_ids"][:7] = torch.tensor([63, 63, 61, 4, 5, 6, 1], dtype=torch.int32, device="cuda")
    b["vision_token_indices"].fill_(-1)
    b["vision_token_indices"][:2] = torch.tensor([0, 1], dtype=torch.int32, device="cuda")
    b["query_lengths"].fill_(7)
    prepared.graphs["encode_b1_t16"].replay()
    for step in range(3):
        b["diffusion_step_index"].fill_(step)
        prepared.graphs["denoise_b1_p4"].replay()
    prepared.graphs["decode_b1_64x32x5"].replay()
    torch.cuda.synchronize()

    assert int(b["completion_records"][0, 0, 5].item()) == STATUS_FINISHED
    nv12_i2v = b["nv12_output_64x32x5"].clone()
    assert not torch.equal(nv12_t2v, nv12_i2v)

    # Verify invalid vision generation triggers device-side STATUS_ERROR without mutating state row.
    b["row_generations"][0] = 99
    prepared.graphs["encode_b1_t16"].replay()
    torch.cuda.synchronize()
    assert int(b["completion_records"][0, 0, 5].item()) == STATUS_ERROR
