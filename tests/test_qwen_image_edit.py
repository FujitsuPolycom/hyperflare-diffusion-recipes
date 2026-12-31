# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Tests for Qwen-Image-Edit-2509 (`text+image -> image`): multi-image vision, text compaction, denoiser, quantization, graphs, and native serve."""

from __future__ import annotations

import base64
import io
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request

from diffusers.models.autoencoders.autoencoder_kl_qwenimage import AutoencoderKLQwenImage
from diffusers.models.transformers.transformer_qwenimage import QwenImageTransformer2DModel
from diffusers.pipelines.qwenimage.pipeline_qwenimage_edit_plus import calculate_shift
from diffusers.schedulers.scheduling_flow_match_euler_discrete import FlowMatchEulerDiscreteScheduler
from ignition.errors import UsageError
from ignition.parameters import ParameterContext, VisionParameters
from ignition.preparation import runtime_core_pb2 as pb
from ignition.preparation.rebuild_manifest import declared_views, weight_payload_request
from jinja2 import Environment
import numpy as np
from PIL import Image
import pytest
from safetensors.torch import save_file
from tokenizers import Tokenizer, models, pre_tokenizers
import torch
import torch.nn as nn
from transformers.models.qwen2_5_vl.configuration_qwen2_5_vl import Qwen2_5_VLConfig
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VLForConditionalGeneration

from hyperflare_diffusion_recipes.cli import main as cli_main
from hyperflare_diffusion_recipes.components.mxfp8 import MXFP8Linear, MXFP8WorkspacePool
from hyperflare_diffusion_recipes.components.nvfp4 import NVFP4Linear, NVFP4WorkspacePool
from hyperflare_diffusion_recipes.components.preparation import (
    STATUS_ERROR,
    STATUS_FINISHED,
    STATUS_RUNNING,
)
from hyperflare_diffusion_recipes.parameters import DiffusionResolutionsParameters
from hyperflare_diffusion_recipes.recipes import aliases, resolve
from hyperflare_diffusion_recipes.recipes.qwen_image_edit.bootstrap import (
    PreparationConfig,
    extract_qwen_edit_token_templates,
    load_qwen_edit_text_encoder_streaming,
    load_qwen_edit_transformer_streaming,
    prepare_from_modules,
)
from hyperflare_diffusion_recipes.recipes.qwen_image_edit.model import (
    Qwen25VLVisionGraphRunner,
    QwenEditDecoder,
    QwenEditDenoiser,
    QwenEditTextEncoder,
    QwenEditVisionEncoder,
    pack_qwen_latents,
    unpack_qwen_latents,
)
from hyperflare_diffusion_recipes.recipes.qwen_image_edit.recipe import (
    DEFAULT_QUANTIZATION,
    DEFAULT_STEPS,
    DEFAULT_TRUE_CFG_SCALE,
    ENCODER_SEQ_LEN,
    INPUT_TEXT_BUCKETS,
    MAX_INPUT_TOKENS,
    QUANTIZATION_CHOICES,
    QWEN_IMAGE_EDIT_CHAT_TEMPLATE,
    QWEN_IMAGE_EDIT_SYSTEM_PROMPT,
    RECIPE,
    STORED_PROMPT_TOKENS,
    VISION_FEATURES_PER_REQUEST,
    VISION_MAX_IMAGES,
    QwenImageEditParameters,
)

from tests._paths import find_flare_bin

FLARE_BIN = find_flare_bin()

_SYNTH_IMAGE_TOKEN_ID = 200
_SYNTH_VIDEO_TOKEN_ID = 201
_SYNTH_VISION_START_ID = 202
_SYNTH_VISION_END_ID = 203
_SYNTH_IM_START_ID = 204
_SYNTH_IM_END_ID = 205
_SYNTH_BOS_ID = 1
_SYNTH_EOS_ID = 205
_MAX_SYNTH_GPU_BYTES = 3 << 30  # Strictly < 3 GiB for synthetic GPU tests.


def _build_synthetic_processor_dir(root: Path) -> Path:
    """Create minimal Qwen2.5-VL processor + config files accepted by Helios and Qwen-Image-Edit."""
    root.mkdir(parents=True, exist_ok=True)
    vocab: dict[str, int] = {"<unk>": 0, "<|endoftext|>": 1}
    words = [
        "system", "user", "assistant", "\n", "Picture", "1", "2", "3", ":", " ",
        "Describe", "key", "features", "edit", "blue", "bird", "sky", "make", "red",
        "the", "of", "input", "image", "a", "new", "combine", "left", "right",
    ]
    next_id = 2
    for w in words:
        if w not in vocab:
            vocab[w] = next_id
            next_id += 1
    for i in range(next_id, 200):
        vocab[f"tok_{i}"] = i
    vocab["<|image_pad|>"] = _SYNTH_IMAGE_TOKEN_ID
    vocab["<|video_pad|>"] = _SYNTH_VIDEO_TOKEN_ID
    vocab["<|vision_start|>"] = _SYNTH_VISION_START_ID
    vocab["<|vision_end|>"] = _SYNTH_VISION_END_ID
    vocab["<|im_start|>"] = _SYNTH_IM_START_ID
    vocab["<|im_end|>"] = _SYNTH_IM_END_ID
    for i in range(206, 256):
        vocab[f"extra_{i}"] = i

    tok = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Split(pattern=r"\n|\s+|:", behavior="isolated")
    tok.add_special_tokens([
        "<|endoftext|>",
        "<|im_start|>",
        "<|im_end|>",
        "<|vision_start|>",
        "<|vision_end|>",
        "<|image_pad|>",
        "<|video_pad|>",
    ])
    tok.save(str(root / "tokenizer.json"))

    (root / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "clean_up_tokenization_spaces": False,
                "eos_token": "<|im_end|>",
                "pad_token": "<|endoftext|>",
                "additional_special_tokens": [
                    "<|im_start|>",
                    "<|im_end|>",
                    "<|vision_start|>",
                    "<|vision_end|>",
                    "<|image_pad|>",
                    "<|video_pad|>",
                ],
            }
        ),
        encoding="utf-8",
    )
    (root / "preprocessor_config.json").write_text(
        json.dumps(
            {
                "image_processor_type": "Qwen2VLImageProcessorFast",
                "processor_class": "Qwen2VLProcessor",
                "patch_size": 14,
                "temporal_patch_size": 2,
                "merge_size": 2,
                "image_mean": [0.48145466, 0.4578275, 0.40821073],
                "image_std": [0.26862954, 0.26130258, 0.27577711],
                "do_resize": True,
                "do_rescale": True,
                "do_normalize": True,
                "do_convert_rgb": True,
                "resample": 3,
                "rescale_factor": 1.0 / 255.0,
            }
        ),
        encoding="utf-8",
    )
    (root / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen2_5_vl",
                "vocab_size": 256,
                "image_token_id": _SYNTH_IMAGE_TOKEN_ID,
                "video_token_id": _SYNTH_VIDEO_TOKEN_ID,
                "vision_start_token_id": _SYNTH_VISION_START_ID,
                "vision_end_token_id": _SYNTH_VISION_END_ID,
                "vision_config": {
                    "patch_size": 14,
                    "temporal_patch_size": 2,
                    "spatial_merge_size": 2,
                    "in_channels": 3,
                    "window_size": 112,
                },
            }
        ),
        encoding="utf-8",
    )
    return root


def _build_synthetic_modules(
    *,
    dtype: torch.dtype = torch.float32,
    seed: int = 123,
    aligned_128: bool = False,
) -> tuple[Qwen2_5_VLForConditionalGeneration, QwenImageTransformer2DModel, AutoencoderKLQwenImage]:
    """Construct compact Qwen2.5-VL, DiT, and VAE modules (`aligned_128=True` aligns block linears to 128)."""
    torch.manual_seed(seed)
    if aligned_128:
        text_hidden = 128
        text_inter = 256
        text_heads = 4
        text_kv_heads = 4
        mrope_section = [4, 6, 6]
        dit_head_dim = 64
        dit_heads = 2
        dit_axes = (16, 24, 24)
    else:
        text_hidden = 64
        text_inter = 128
        text_heads = 4
        text_kv_heads = 2
        mrope_section = [2, 3, 3]
        dit_head_dim = 32
        dit_heads = 2
        dit_axes = (8, 12, 12)

    vl_cfg = Qwen2_5_VLConfig(
        text_config={
            "vocab_size": 256,
            "hidden_size": text_hidden,
            "intermediate_size": text_inter,
            "num_hidden_layers": 2,
            "num_attention_heads": text_heads,
            "num_key_value_heads": text_kv_heads,
            "rms_norm_eps": 1e-6,
            "rope_theta": 1000000.0,
            "rope_scaling": {"type": "default", "mrope_section": mrope_section},
            "layer_types": ["full_attention", "full_attention"],
            "bos_token_id": _SYNTH_BOS_ID,
            "eos_token_id": _SYNTH_EOS_ID,
        },
        vision_config={
            "depth": 4,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_heads": 4,
            "out_hidden_size": text_hidden,
            "patch_size": 14,
            "spatial_merge_size": 2,
            "temporal_patch_size": 2,
            "in_channels": 3,
            "window_size": 112,
            "fullatt_block_indexes": [1, 3],
        },
        image_token_id=_SYNTH_IMAGE_TOKEN_ID,
        video_token_id=_SYNTH_VIDEO_TOKEN_ID,
        vision_start_token_id=_SYNTH_VISION_START_ID,
        vision_end_token_id=_SYNTH_VISION_END_ID,
    )
    vl = Qwen2_5_VLForConditionalGeneration(vl_cfg).to(dtype=dtype).eval()
    dit = QwenImageTransformer2DModel(
        patch_size=2,
        in_channels=64,
        out_channels=16,
        num_layers=2,
        attention_head_dim=dit_head_dim,
        num_attention_heads=dit_heads,
        joint_attention_dim=text_hidden,
        axes_dims_rope=dit_axes,
    ).to(dtype=dtype).eval()
    vae = AutoencoderKLQwenImage(
        base_dim=16,
        z_dim=16,
        dim_mult=[1, 2, 2, 2],
        num_res_blocks=1,
        attn_scales=[],
        temperal_downsample=[False, True, True],
    ).to(dtype=dtype).eval()
    return vl, dit, vae


def _make_qwen_patches_from_rgb(
    rgb_m11: torch.Tensor,
    *,
    patch_capacity: int,
    patch_size: int = 16,
    merge: int = 2,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack `[3, H, W]` in `[-1, 1]` into Helios `ImageSettings::Qwen` patch tensors."""
    _, h, w = rgb_m11.shape
    gh = h // patch_size
    gw = w // patch_size
    n_patches = gh * gw
    assert n_patches <= patch_capacity

    pixels = torch.zeros((patch_capacity, 3 * 2 * patch_size * patch_size), dtype=torch.float32)
    pos_ids = torch.zeros((patch_capacity, 2), dtype=torch.int64)
    interp_idx = torch.zeros((patch_capacity, 4), dtype=torch.int64)
    interp_w = torch.zeros((patch_capacity, 4), dtype=torch.float32)
    interp_w[:n_patches, 0] = 1.0

    p = 0
    for by in range(gh // merge):
        for bx in range(gw // merge):
            for dy in range(merge):
                for dx in range(merge):
                    row = by * merge + dy
                    col = bx * merge + dx
                    pos_ids[p, 0] = row
                    pos_ids[p, 1] = col
                    patch = rgb_m11[
                        :, row * patch_size : (row + 1) * patch_size, col * patch_size : (col + 1) * patch_size
                    ]
                    patch_t2 = patch.unsqueeze(1).expand(3, 2, patch_size, patch_size).reshape(-1)
                    pixels[p] = patch_t2
                    p += 1
    return pixels, pos_ids, interp_idx, interp_w, torch.tensor([n_patches], dtype=torch.int32)


def _render_synthetic_edit_tokens(
    tokenizer: Tokenizer,
    *,
    raw_feature_counts: list[int],
    prompt_text: str,
) -> tuple[list[int], list[int]]:
    """Render `QWEN_IMAGE_EDIT_CHAT_TEMPLATE` for `len(raw_feature_counts)` images and expand `<|image_pad|>` spans."""
    tmpl = Environment().from_string(QWEN_IMAGE_EDIT_CHAT_TEMPLATE)
    content: list[dict[str, object]] = [
        {"type": "image_url", "image_url": {"url": f"image://{idx}"}}
        for idx in range(len(raw_feature_counts))
    ]
    content.append({"type": "text", "text": prompt_text})
    rendered = tmpl.render(messages=[{"role": "user", "content": content}], add_generation_prompt=True)
    base_ids = tokenizer.encode(rendered, add_special_tokens=False).ids

    expanded_ids: list[int] = []
    vis_indices: list[int] = []
    img_cursor = 0
    feat_offset = 0
    for tid in base_ids:
        if tid == _SYNTH_IMAGE_TOKEN_ID:
            f_count = raw_feature_counts[img_cursor]
            img_cursor += 1
            for k in range(f_count):
                expanded_ids.append(_SYNTH_IMAGE_TOKEN_ID)
                vis_indices.append(feat_offset + k)
            feat_offset += f_count
        else:
            expanded_ids.append(int(tid))
            vis_indices.append(-1)
    assert img_cursor == len(raw_feature_counts)
    return expanded_ids, vis_indices


def test_recipe_registration_parameters_quantization_and_chat_template(capsys):
    assert "qwen-image-edit-2509" in aliases()
    resolved = resolve("qwen-image-edit-2509")
    ckpt = resolved.checkpoint
    assert resolved.recipe is RECIPE
    assert ckpt.repository == "Qwen/Qwen-Image-Edit-2509"
    assert RECIPE.parameters.steps == DEFAULT_STEPS
    assert RECIPE.parameters.quantization == DEFAULT_QUANTIZATION
    assert QUANTIZATION_CHOICES == ("bf16", "mxfp8", "nvfp4")
    assert RECIPE.parameters.max_concurrency == 2
    assert RECIPE.context == MAX_INPUT_TOKENS == 4096
    assert INPUT_TEXT_BUCKETS == (128, 512, 1536, 4096)
    assert ENCODER_SEQ_LEN == 1280
    assert STORED_PROMPT_TOKENS == 1216
    assert VISION_MAX_IMAGES == 3
    assert VISION_FEATURES_PER_REQUEST == 3072
    assert RECIPE.max_images == 3
    assert RECIPE.image_bytes == 32 << 20
    assert RECIPE.ranks[1].vision_slot_bytes == 6 << 20

    ctx = ParameterContext(recipe=RECIPE, checkpoint=ckpt, world_size=1)
    RECIPE.parameters.validate(ctx)
    assert RECIPE.weights_bytes(ckpt, 1, QwenImageEditParameters(quantization="bf16")) == 56_800_000_000
    assert RECIPE.weights_bytes(ckpt, 1, QwenImageEditParameters(quantization="mxfp8")) == 30_800_000_000
    assert RECIPE.weights_bytes(ckpt, 1, QwenImageEditParameters(quantization="nvfp4")) == 18_100_000_000

    with pytest.raises(UsageError):
        QwenImageEditParameters(prompt_encoder="PROMPT_RAW_TEXT").validate(ctx)
    with pytest.raises(UsageError):
        QwenImageEditParameters(vision=VisionParameters(language_model_only=True)).validate(ctx)
    with pytest.raises(UsageError):
        QwenImageEditParameters(quantization="fp4").validate(ctx)

    with pytest.raises(SystemExit) as exc:
        cli_main(["export", "qwen-image-edit-2509", "--help"])
    assert exc.value.code == 0
    help_out = capsys.readouterr().out
    assert "--quantization" in help_out
    assert "mxfp8" in help_out and "nvfp4" in help_out

    env = Environment()
    tmpl = env.from_string(QWEN_IMAGE_EDIT_CHAT_TEMPLATE)
    rendered_multi = tmpl.render(
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": "image://0"}},
                    {"type": "image_url", "image_url": {"url": "image://1"}},
                    {"type": "image_url", "image_url": {"url": "image://2"}},
                    {"type": "text", "text": "Combine all three references."},
                ],
            }
        ],
        add_generation_prompt=True,
    )
    assert rendered_multi == (
        f"<|im_start|>system\n{QWEN_IMAGE_EDIT_SYSTEM_PROMPT}<|im_end|>\n"
        "<|im_start|>user\n"
        "Picture 1: <|vision_start|><|image_pad|><|vision_end|>"
        "Picture 2: <|vision_start|><|image_pad|><|vision_end|>"
        "Picture 3: <|vision_start|><|image_pad|><|vision_end|>"
        "Combine all three references.<|im_end|>\n<|im_start|>assistant\n"
    )

    rendered_t2i = tmpl.render(
        messages=[{"role": "user", "content": "A blue budgie on a branch."}],
        add_generation_prompt=True,
    )
    assert rendered_t2i == (
        f"<|im_start|>system\n{QWEN_IMAGE_EDIT_SYSTEM_PROMPT}<|im_end|>\n"
        "<|im_start|>user\nA blue budgie on a branch.<|im_end|>\n<|im_start|>assistant\n"
    )


@torch.no_grad()
def test_qwen25_vl_vision_runner_matches_upstream():
    """Verify static-capacity windowed+fullatt Qwen25VLVisionGraphRunner matches transformers."""
    with torch.backends.mkldnn.flags(enabled=False):
        vl, _, _ = _build_synthetic_modules(dtype=torch.float32, seed=7)
        visual = vl.model.visual

        gh, gw = 16, 12
        n_patches = gh * gw
        patch_cap = 224
        patches = torch.randn(n_patches, 3 * 2 * 14 * 14, dtype=torch.float32)
        grid_thw = torch.tensor([[1, gh, gw]], dtype=torch.int64)

        ref_out = visual(patches, grid_thw=grid_thw)
        if hasattr(ref_out, "pooler_output"):
            ref_out = ref_out.pooler_output
        elif isinstance(ref_out, tuple):
            ref_out = ref_out[0]

        pos_ids = torch.zeros((patch_cap, 2), dtype=torch.int64)
        p = 0
        for by in range(gh // 2):
            for bx in range(gw // 2):
                for dy in range(2):
                    for dx in range(2):
                        pos_ids[p, 0] = by * 2 + dy
                        pos_ids[p, 1] = bx * 2 + dx
                        p += 1
        padded_patches = torch.zeros((patch_cap, 3 * 2 * 14 * 14), dtype=torch.float32)
        padded_patches[:n_patches] = patches

        runner = Qwen25VLVisionGraphRunner(visual, patch_capacity=patch_cap).eval()
        got = runner(padded_patches, pos_ids, torch.tensor([n_patches], dtype=torch.int32))
        assert got.shape == (patch_cap // 4, 64)
        assert torch.allclose(got[: n_patches // 4], ref_out, atol=1e-4, rtol=1e-4)
        assert (got[n_patches // 4 :] == 0).all()


@torch.no_grad()
def test_qwen_edit_vision_encoder_unpatch_and_aspect_buckets():
    """Verify QwenEditVisionEncoder unpatching recovers exact pixels and picks matching aspect bucket."""
    with torch.backends.mkldnn.flags(enabled=False):
        vl, _, vae = _build_synthetic_modules(dtype=torch.float32, seed=13)
        enc = QwenEditVisionEncoder(
            vl.model.visual,
            vae,
            patch_capacity=64,
            vae_canvases=((128, 128), (128, 64), (64, 128)),
            vit_canvases=((56, 56), (84, 56), (56, 84)),
            vit_patch_capacity=32,
            max_ref_tokens=64,
        ).eval()

        rgb_land = torch.linspace(-0.75, 0.75, 3 * 64 * 128, dtype=torch.float32).view(3, 64, 128)
        pix, pos, _, _, n_p = _make_qwen_patches_from_rgb(rgb_land, patch_capacity=64)
        canvas, act_h, act_w = enc._unpatch_to_canvas(pix, pos, n_p)
        assert int(act_h.item()) == 64 and int(act_w.item()) == 128
        assert torch.allclose(canvas[0, :, :64, :128], rgb_land, atol=1e-6)

        vit_feat, vit_grid, vae_lat, vae_grid = enc(pix, pos, n_p)
        assert vit_grid.tolist() == [2, 3]
        assert vae_grid.tolist() == [4, 8]
        assert vit_feat.shape == (8, 64)
        assert (vit_feat[6:] == 0).all()
        assert vae_lat.shape == (64, 64)
        assert (vae_lat[32:] == 0).all()

        raw_mu = vae.encode(rgb_land.unsqueeze(0).unsqueeze(2)).latent_dist.mode()
        mean = torch.tensor(vae.config.latents_mean, dtype=torch.float32).view(1, 16, 1, 1, 1)
        std = torch.tensor(vae.config.latents_std, dtype=torch.float32).view(1, 16, 1, 1, 1)
        ref_packed = pack_qwen_latents((raw_mu - mean) / std).squeeze(0)
        assert torch.allclose(vae_lat[:32], ref_packed, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize(
    ("active_grids", "raw_counts"),
    [
        ([(3, 2)], [16]),
        ([(3, 2), (2, 4)], [16, 12]),
        ([(3, 2), (2, 4), (4, 3)], [16, 12, 20]),
    ],
)
@torch.no_grad()
def test_qwen_edit_text_encoder_multi_image_mrope_and_upstream_parity(
    tmp_path: Path,
    active_grids: list[tuple[int, int]],
    raw_counts: list[int],
):
    """Verify 1-, 2-, and 3-image QwenEditTextEncoder matches upstream Qwen2_5_VLModel.get_rope_index and hidden states."""
    proc_dir = _build_synthetic_processor_dir(tmp_path / f"proc_{len(active_grids)}")
    tokenizer = Tokenizer.from_file(str(proc_dir / "tokenizer.json"))
    vl, _, _ = _build_synthetic_modules(dtype=torch.float32, seed=19 + len(active_grids))
    image_id, vend_id, drop_idx, empty_t2i_ids, tail_ids = extract_qwen_edit_token_templates(
        proc_dir, vocab_size=256
    )

    enc_len = 160
    max_vit = 24
    encoder = QwenEditTextEncoder(
        vl,
        drop_idx=drop_idx,
        encoder_seq_len=enc_len,
        max_vit_tokens=max_vit,
        max_images=3,
        image_token_id=image_id,
        vision_end_token_id=vend_id,
        empty_t2i_token_ids=empty_t2i_ids,
        empty_turn_tail_ids=tail_ids,
    ).eval()

    prompt_text = "combine left bird make right sky blue"
    expanded_ids, vis_indices = _render_synthetic_edit_tokens(
        tokenizer,
        raw_feature_counts=raw_counts,
        prompt_text=prompt_text,
    )
    t_in = 256
    raw_len = len(expanded_ids)
    assert raw_len < t_in

    raw_ids_t = torch.zeros((t_in,), dtype=torch.int64)
    raw_ids_t[:raw_len] = torch.tensor(expanded_ids, dtype=torch.int64)
    raw_vis_t = torch.full((t_in,), -1, dtype=torch.int32)
    raw_vis_t[:raw_len] = torch.tensor(vis_indices, dtype=torch.int32)

    vit_feats = torch.randn((3, max_vit, 64), dtype=torch.float32)
    vit_grids = torch.zeros((3, 2), dtype=torch.int32)
    raw_features = torch.zeros((3,), dtype=torch.int32)
    for m, ((gh, gw), f_cnt) in enumerate(zip(active_grids, raw_counts)):
        vit_grids[m, 0] = gh
        vit_grids[m, 1] = gw
        raw_features[m] = f_cnt

    num_images = len(active_grids)
    (
        cond_ids,
        cond_len_t,
        cond_pos_3d,
        _,
        uncond_ids,
        uncond_len_t,
        uncond_pos_3d,
        _,
    ) = encoder.compact_and_build_cond_uncond(
        raw_ids_t,
        torch.tensor([raw_len], dtype=torch.int32),
        raw_vis_t,
        torch.tensor([num_images], dtype=torch.int32),
        vit_grids,
        raw_features,
    )
    cond_emb, cond_eff, uncond_emb, uncond_eff = encoder(
        raw_ids_t,
        torch.tensor([raw_len], dtype=torch.int32),
        raw_vis_t,
        torch.tensor([num_images], dtype=torch.int32),
        vit_feats,
        vit_grids,
        raw_features,
    )

    # Build exact upstream conditional and unconditional (`negative_prompt=""`) sequences via Jinja template.
    vit_counts = [gh * gw for gh, gw in active_grids]
    expected_cond_seq, _ = _render_synthetic_edit_tokens(
        tokenizer,
        raw_feature_counts=vit_counts,
        prompt_text=prompt_text,
    )
    expected_uncond_seq, _ = _render_synthetic_edit_tokens(
        tokenizer,
        raw_feature_counts=vit_counts,
        prompt_text="",
    )

    assert cond_ids[: int(cond_len_t.item())].tolist() == expected_cond_seq
    assert uncond_ids[: int(uncond_len_t.item())].tolist() == expected_uncond_seq
    assert int(cond_eff.item()) == len(expected_cond_seq) - drop_idx
    assert int(uncond_eff.item()) == len(expected_uncond_seq) - drop_idx

    merge = int(vl.config.vision_config.spatial_merge_size)
    image_grid_thw = torch.tensor(
        [[1, gh * merge, gw * merge] for gh, gw in active_grids],
        dtype=torch.int64,
    )

    def upstream_ref(seq: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
        ids = torch.tensor([seq], dtype=torch.int64)
        mm_types = (ids == image_id).to(torch.int32)
        pos_ids, _ = vl.model.get_rope_index(
            input_ids=ids,
            mm_token_type_ids=mm_types,
            image_grid_thw=image_grid_thw,
            attention_mask=torch.ones_like(ids),
        )
        inputs_embeds = vl.model.language_model.embed_tokens(ids).clone()
        cat_vit = torch.cat([vit_feats[m, : gh * gw] for m, (gh, gw) in enumerate(active_grids)], dim=0)
        inputs_embeds[ids == image_id] = cat_vit
        out = vl.model.language_model(inputs_embeds=inputs_embeds, position_ids=pos_ids, use_cache=False)
        return pos_ids[:, 0, :], out.last_hidden_state[:, drop_idx:, :]

    ref_cond_pos, ref_cond_hidden = upstream_ref(expected_cond_seq)
    ref_uncond_pos, ref_uncond_hidden = upstream_ref(expected_uncond_seq)

    assert torch.equal(cond_pos_3d[:, : len(expected_cond_seq)], ref_cond_pos)
    assert torch.equal(uncond_pos_3d[:, : len(expected_uncond_seq)], ref_uncond_pos)
    assert torch.allclose(cond_emb[:, : ref_cond_hidden.shape[1]], ref_cond_hidden, atol=1e-4, rtol=1e-4)
    assert torch.allclose(uncond_emb[:, : ref_uncond_hidden.shape[1]], ref_uncond_hidden, atol=1e-4, rtol=1e-4)
    assert (cond_emb[:, ref_cond_hidden.shape[1] :] == 0).all()
    assert (uncond_emb[:, ref_uncond_hidden.shape[1] :] == 0).all()


@torch.no_grad()
def test_qwen_edit_denoiser_sigmas_and_multi_image_upstream_dit_parity():
    """Verify CPU QwenEditDenoiser matches FlowMatchEulerDiscreteScheduler and QwenImageTransformer2DModel across 1..3 reference images."""
    _, dit, _ = _build_synthetic_modules(dtype=torch.float32, seed=31)
    dit = dit.eval()

    # 128x96 -> 8x6 = 48 packed tokens; 96x128 -> 6x8 = 48 packed tokens.
    denoiser = QwenEditDenoiser(
        dit,
        resolutions=((128, 96), (96, 128)),
        max_prompt_tokens=32,
        max_ref_tokens=64,
        max_images=3,
    ).eval()

    # 1. FlowMatchEulerDiscreteScheduler sigma schedule parity (shift depends on out_tokens=48 only).
    s1_curr, s1_next = denoiser._compute_sigmas(
        torch.tensor([0], dtype=torch.int32),
        torch.tensor([1], dtype=torch.int32),
    )
    assert abs(s1_curr.item() - 1.0) < 1e-6 and abs(s1_next.item() - 0.0) < 1e-6

    for total_steps in (2, 4, 28, 40):
        sched = FlowMatchEulerDiscreteScheduler(
            base_image_seq_len=256,
            base_shift=0.5,
            max_image_seq_len=8192,
            max_shift=0.9,
            num_train_timesteps=1000,
            shift=1.0,
            shift_terminal=0.02,
            time_shift_type="exponential",
            use_dynamic_shifting=True,
        )
        mu = calculate_shift(denoiser.out_tokens, base_seq_len=256, max_seq_len=8192, base_shift=0.5, max_shift=0.9)
        raw_sigmas = np.linspace(1.0, 1.0 / total_steps, total_steps)
        sched.set_timesteps(sigmas=raw_sigmas, device="cpu", mu=mu)
        ref_sigmas = sched.sigmas.to(torch.float32)

        for k in range(total_steps):
            s_curr, s_next = denoiser._compute_sigmas(
                torch.tensor([k], dtype=torch.int32),
                torch.tensor([total_steps], dtype=torch.int32),
            )
            assert abs(s_curr.item() - ref_sigmas[k].item()) < 1e-5, f"N={total_steps}, k={k}"
            assert abs(s_next.item() - ref_sigmas[k + 1].item()) < 1e-5, f"N={total_steps}, k={k}"

    # 2. Single-step parity against upstream QwenImageTransformer2DModel for K = 0, 1, 2, 3 reference images.
    all_ref_specs = [(6, 6), (4, 10), (10, 4)]  # Ref 1/2 have max_half=5 > out max_half=4 (tests scale_rope max_vid_index!).
    for ref_k in (0, 1, 2, 3):
        torch.manual_seed(99 + ref_k)
        latents = torch.randn((1, 48, 64), dtype=torch.float32)
        ref_latents = torch.zeros((1, 3, 64, 64), dtype=torch.float32)
        ref_grids = torch.zeros((3, 2), dtype=torch.int32)
        active_ref_parts: list[torch.Tensor] = []
        for m in range(ref_k):
            gh, gw = all_ref_specs[m]
            n_tok = gh * gw
            part = torch.randn((1, n_tok, 64), dtype=torch.float32)
            ref_latents[:, m, :n_tok] = part
            ref_grids[m, 0] = gh
            ref_grids[m, 1] = gw
            active_ref_parts.append(part)
        # Populate inactive slots with non-zero sentinel noise to prove varlen masking ignores inactive slots.
        for m in range(ref_k, 3):
            ref_latents[:, m] = 7.5
            ref_grids[m] = torch.tensor([8, 8], dtype=torch.int32)

        cond_len, uncond_len = 18, 11
        cond_prompt = torch.zeros((1, 32, 64), dtype=torch.float32)
        cond_prompt[:, :cond_len] = torch.randn((1, cond_len, 64), dtype=torch.float32)
        uncond_prompt = torch.zeros((1, 32, 64), dtype=torch.float32)
        uncond_prompt[:, :uncond_len] = torch.randn((1, uncond_len, 64), dtype=torch.float32)

        step_idx = torch.tensor([3], dtype=torch.int32)
        total_steps_t = torch.tensor([28], dtype=torch.int32)
        w_t = torch.tensor([96], dtype=torch.int32)
        h_t = torch.tensor([128], dtype=torch.int32)
        cfg_scale = torch.tensor([4.0], dtype=torch.float32)

        got_next = denoiser(
            latents,
            ref_latents,
            ref_grids,
            torch.tensor([ref_k], dtype=torch.int32),
            cond_prompt,
            torch.tensor([cond_len], dtype=torch.int32),
            uncond_prompt,
            torch.tensor([uncond_len], dtype=torch.int32),
            step_idx,
            total_steps_t,
            w_t,
            h_t,
            cfg_scale,
        )

        s_curr, s_next = denoiser._compute_sigmas(step_idx, total_steps_t)
        img_in = torch.cat([latents, *active_ref_parts], dim=1) if active_ref_parts else latents
        img_shapes = [[(1, 8, 6), *[(1, all_ref_specs[m][0], all_ref_specs[m][1]) for m in range(ref_k)]]]
        ref_cond = dit(
            hidden_states=img_in,
            timestep=s_curr,
            encoder_hidden_states=cond_prompt[:, :cond_len],
            encoder_hidden_states_mask=torch.ones((1, cond_len), dtype=torch.long),
            img_shapes=img_shapes,
            return_dict=False,
        )[0][:, :48]
        ref_uncond = dit(
            hidden_states=img_in,
            timestep=s_curr,
            encoder_hidden_states=uncond_prompt[:, :uncond_len],
            encoder_hidden_states_mask=torch.ones((1, uncond_len), dtype=torch.long),
            img_shapes=img_shapes,
            return_dict=False,
        )[0][:, :48]
        comb = ref_uncond + 4.0 * (ref_cond - ref_uncond)
        guided = comb * (
            torch.linalg.vector_norm(ref_cond, dim=-1, keepdim=True)
            / torch.linalg.vector_norm(comb, dim=-1, keepdim=True).clamp_min(1e-6)
        )
        ref_next = latents + (s_next - s_curr).view(1, 1, 1) * guided
        assert torch.allclose(got_next, ref_next, atol=1e-4, rtol=1e-4), (
            f"ref_k={ref_k} max diff={(got_next - ref_next).abs().max().item()}"
        )


@torch.no_grad()
def test_qwen_edit_decoder_matches_upstream():
    with torch.backends.mkldnn.flags(enabled=False):
        _, _, vae = _build_synthetic_modules(dtype=torch.float32, seed=41)
        dec = QwenEditDecoder(vae, width=96, height=64).eval()
        packed = torch.randn((1, 24, 64), dtype=torch.float32)
        got = dec(packed)
        assert got.shape == (1, 64, 96, 3)
        assert got.dtype == torch.uint8

        unpacked = unpack_qwen_latents(packed, height=64, width=96)
        assert torch.allclose(pack_qwen_latents(unpacked), packed)
        mean = torch.tensor(vae.config.latents_mean, dtype=torch.float32).view(1, 16, 1, 1, 1)
        std = torch.tensor(vae.config.latents_std, dtype=torch.float32).view(1, 16, 1, 1, 1)
        ref_f = vae.decode(unpacked * std + mean, return_dict=False)[0][:, :, 0, :, :]
        ref_u8 = ((ref_f.clamp(-1.0, 1.0) * 0.5 + 0.5) * 255.0).round().to(torch.uint8).permute(0, 2, 3, 1).contiguous()
        assert torch.equal(got, ref_u8)


def _assert_quantization_module_types_and_declared_views(
    *,
    quantization: str,
    visual: nn.Module,
    language_model: nn.Module,
    dit: nn.Module,
    vae: nn.Module,
    rebuild_weights,
) -> None:
    if quantization == "bf16":
        assert not any(isinstance(m, (MXFP8Linear, NVFP4Linear)) for m in language_model.modules())
        assert not any(isinstance(m, (MXFP8Linear, NVFP4Linear)) for m in dit.modules())
    else:
        expected_cls = MXFP8Linear if quantization == "mxfp8" else NVFP4Linear
        for layer in language_model.layers:
            for proj in (
                layer.self_attn.q_proj,
                layer.self_attn.k_proj,
                layer.self_attn.v_proj,
                layer.self_attn.o_proj,
                layer.mlp.gate_proj,
                layer.mlp.up_proj,
                layer.mlp.down_proj,
            ):
                assert isinstance(proj, expected_cls)
        for block in dit.transformer_blocks:
            for proj in (
                block.img_mod[1],
                block.txt_mod[1],
                block.attn.to_q,
                block.attn.to_k,
                block.attn.to_v,
                block.attn.add_q_proj,
                block.attn.add_k_proj,
                block.attn.add_v_proj,
                block.attn.to_out[0],
                block.attn.to_add_out,
                block.img_mlp.net[0].proj,
                block.img_mlp.net[2],
                block.txt_mlp.net[0].proj,
                block.txt_mlp.net[2],
            ):
                assert isinstance(proj, expected_cls)

        # Visual encoder, token embeddings, DiT stem/head, and VAE stay in BF16.
        assert not any(isinstance(m, (MXFP8Linear, NVFP4Linear)) for m in visual.modules())
        assert not any(isinstance(m, (MXFP8Linear, NVFP4Linear)) for m in vae.modules())
        assert language_model.embed_tokens.weight.dtype == torch.bfloat16
        assert isinstance(dit.img_in, nn.Linear) and dit.img_in.weight.dtype == torch.bfloat16
        assert isinstance(dit.txt_in, nn.Linear) and dit.txt_in.weight.dtype == torch.bfloat16
        assert isinstance(dit.proj_out, nn.Linear) and dit.proj_out.weight.dtype == torch.bfloat16
        assert isinstance(dit.norm_out.linear, nn.Linear) and dit.norm_out.linear.weight.dtype == torch.bfloat16

    request = weight_payload_request(rebuild_weights)
    assert request is not None
    view_addrs = {v["address"] for v in request["views"]}
    assert len(view_addrs) == len(request["views"])
    declared_storage_ptrs = {
        tensor.untyped_storage().data_ptr() for _, _, tensor, _, _ in declared_views(rebuild_weights)
    }
    for mod in (visual, language_model, dit, vae):
        for name, param in mod.named_parameters():
            assert param.data_ptr() in view_addrs, f"undeclared parameter {name}"
        for name, sub in mod.named_modules():
            if isinstance(sub, (MXFP8Linear, NVFP4Linear)):
                assert sub.workspace_pool.buffer.data_ptr() not in view_addrs
                for tensor in sub.numeric_tensors():
                    if tensor is not sub.workspace_pool.buffer:
                        assert tensor.untyped_storage().data_ptr() in declared_storage_ptrs, (
                            f"undeclared quantized tensor in {name}"
                        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("quantization", ("bf16", "mxfp8", "nvfp4"))
@torch.no_grad()
def test_synthetic_cuda_graph_multi_image_quantization_and_zero_sync(
    tmp_path: Path,
    quantization: str,
):
    """Capture VISION, ENCODE, DENOISE, and DECODE graphs in bf16/mxfp8/nvfp4 and replay 1/2/3-image edits + error paths."""
    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    torch.empty(0, device=device)
    torch.cuda.reset_peak_memory_stats(device)

    proc_dir = _build_synthetic_processor_dir(tmp_path / f"proc_{quantization}")
    tokenizer = Tokenizer.from_file(str(proc_dir / "tokenizer.json"))
    vl, dit, vae = _build_synthetic_modules(dtype=torch.bfloat16, seed=55, aligned_128=True)

    params = QwenImageEditParameters(
        resolutions=DiffusionResolutionsParameters(
            catalog="128x128,128x96", spatial_multiple=32, min_side=64, max_side=256
        ),
        steps=3,
        quantization=quantization,
        max_concurrency=2,
        prefill_chunk=256,
    )
    config = PreparationConfig(
        parameters=params,
        device=0,
        dtype=torch.bfloat16,
        retain_graphs=True,
    )

    prepared = prepare_from_modules(
        text_encoder=vl,
        transformer=dit,
        vae=vae,
        processor_dir=proc_dir,
        model_config_dir=proc_dir,
        config=config,
        model_id=f"test/qwen-image-edit-{quantization}",
        served_model_name="Qwen-Image-Edit-Synth",
        text_buckets=(128, 256),
        patch_capacities=(64, 128),
        features_per_request=96,
        max_images=3,
        vae_canvases=((128, 128), (128, 96)),
        vit_canvases=((56, 56), (84, 56)),
        vit_patch_capacity=32,
        encoder_seq_len=160,
    )

    assert not hasattr(vl, "lm_head")
    _assert_quantization_module_types_and_declared_views(
        quantization=quantization,
        visual=vl.model.visual,
        language_model=vl.model.language_model,
        dit=dit,
        vae=vae,
        rebuild_weights=prepared.rebuild_weights,
    )

    mc = prepared.server_config["model_contract"]
    assert mc["vision"]["max_images"] == 3
    assert mc["vision"]["features_per_request"] == 96
    assert mc["vision"]["patch_capacities"] == [64, 128]
    assert mc["frontend"]["image_preparation"] == pb.QWEN_IMAGE_PREPARATION
    assert mc["frontend"]["image_layout"] == pb.QWEN_IMAGE_LAYOUT
    assert mc["frontend"]["position_dimensions"] == 3
    assert mc["core_parameters"][0]["name"] == "true_cfg_scale"

    bufs = prepared.buffers
    ref_images_cpu = [
        torch.linspace(-0.8, 0.8, 3 * 96 * 128, dtype=torch.float32).view(3, 96, 128),
        torch.linspace(0.9, -0.6, 3 * 128 * 128, dtype=torch.float32).view(3, 128, 128),
        torch.sin(torch.linspace(-2.0, 2.0, 3 * 96 * 128, dtype=torch.float32)).view(3, 96, 128),
    ]
    preuploaded = []
    for rgb in ref_images_cpu:
        pix, pos, i_idx, i_w, n_p = _make_qwen_patches_from_rgb(rgb, patch_capacity=64)
        n_p_int = int(n_p.item())
        preuploaded.append(
            (
                pix.to(device),
                pos.to(device),
                i_idx.to(device),
                i_w.to(device),
                n_p.to(device),
                torch.tensor([0, n_p_int], dtype=torch.int32, device=device),
                n_p_int // 4,
            )
        )

    def run_edit_pipeline(num_imgs: int, *, generation: int) -> np.ndarray:
        raw_counts = [preuploaded[m][6] for m in range(num_imgs)]
        prompt_seq, vis_idx_seq = _render_synthetic_edit_tokens(
            tokenizer,
            raw_feature_counts=raw_counts,
            prompt_text="combine left bird make right sky blue",
        )
        prompt_t = torch.tensor(prompt_seq, dtype=torch.int32, device=device)
        vis_t = torch.tensor(vis_idx_seq, dtype=torch.int32, device=device)
        offsets_t = []
        running_off = 0
        for f_cnt in raw_counts:
            offsets_t.append(torch.tensor([running_off], dtype=torch.int32, device=device))
            running_off += f_cnt
        gen_i64 = torch.tensor([generation], dtype=torch.int64, device=device)
        zero_i32 = torch.tensor([0], dtype=torch.int32, device=device)
        one_i32 = torch.tensor([1], dtype=torch.int32, device=device)
        step_tensors = [torch.tensor([s], dtype=torch.int32, device=device) for s in range(3)]
        seq_base = generation * 100

        prev_sync_mode = torch.cuda.get_sync_debug_mode()
        torch.cuda.set_sync_debug_mode("error")
        try:
            for m in range(num_imgs):
                pix_d, pos_d, idx_d, w_d, np_d, cu_d, _ = preuploaded[m]
                bufs["frame_index"].copy_(zero_i32)
                bufs["submission_sequence"].fill_(seq_base + m)
                bufs["vision_slot"].copy_(zero_i32)
                bufs["vision_generation"].copy_(gen_i64)
                bufs["vision_feature_slot"].copy_(zero_i32)
                bufs["vision_feature_offset"].copy_(offsets_t[m])
                bufs["vision_num_patches"].copy_(np_d)
                bufs["vision_cu_seqlens"].copy_(cu_d)
                bufs["vision_pixel_values"][:64].copy_(pix_d)
                bufs["vision_position_ids"][:64].copy_(pos_d)
                bufs["vision_interpolation_indices"][:64].copy_(idx_d)
                bufs["vision_interpolation_weights"][:64].copy_(w_d)
                prepared.graphs["vision_p64"].replay()

            bufs["frame_index"].copy_(one_i32)
            bufs["submission_sequence"].fill_(seq_base + 10)
            bufs["live_rows"].copy_(one_i32)
            bufs["row_slot_ids"].fill_(-1)
            bufs["row_slot_ids"][0:1].copy_(zero_i32)
            bufs["row_generations"][0:1].copy_(gen_i64)
            bufs["request_state_rows"][0, 0:1].copy_(one_i32)
            bufs["sampling_seed"][0:1].fill_(42)
            bufs["image_width"][0:1].fill_(128)
            bufs["image_height"][0:1].fill_(96)
            bufs["diffusion_step_count"][0:1].fill_(3)
            bufs["token_ids"].zero_()
            bufs["token_ids"][: len(prompt_seq)].copy_(prompt_t)
            bufs["query_lengths"][0:1].fill_(len(prompt_seq))
            bufs["vision_token_indices"].fill_(-1)
            bufs["vision_token_indices"][: len(vis_idx_seq)].copy_(vis_t)
            bufs["vision_feature_slot"].copy_(zero_i32)
            prepared.graphs["encode_b1_t256"].replay()

            bufs["true_cfg_scale"][0:1].fill_(DEFAULT_TRUE_CFG_SCALE)
            for step in range(3):
                bufs["frame_index"].fill_(step % 2)
                bufs["submission_sequence"].fill_(seq_base + 20 + step)
                bufs["diffusion_step_index"][0:1].copy_(step_tensors[step])
                prepared.graphs["denoise_b1_p48"].replay()

            bufs["frame_index"].copy_(zero_i32)
            bufs["submission_sequence"].fill_(seq_base + 30)
            prepared.graphs["decode_b1_128x96"].replay()
        finally:
            torch.cuda.set_sync_debug_mode(prev_sync_mode)

        torch.cuda.synchronize(device)
        assert bufs["completion_records"][1, 0, 5].item() == STATUS_RUNNING
        rec = bufs["completion_records"][0, 0].cpu().tolist()
        assert rec[0] == generation and rec[5] == STATUS_FINISHED and rec[6] == 0
        out_rgb = bufs["rgb_output_128x96"][0].cpu().numpy().copy()
        assert out_rgb.shape == (96, 128, 3) and out_rgb.dtype == np.uint8
        return out_rgb

    rgb_1 = run_edit_pipeline(1, generation=10)
    rgb_2 = run_edit_pipeline(2, generation=11)
    rgb_3 = run_edit_pipeline(3, generation=12)
    assert not np.array_equal(rgb_1, rgb_2)
    assert not np.array_equal(rgb_2, rgb_3)

    # T2I fallback (no image, vision_feature_slot = -1).
    _, _, drop_idx, empty_t2i_ids, tail_ids = extract_qwen_edit_token_templates(proc_dir, vocab_size=256)
    t2i_seq = list(empty_t2i_ids[:drop_idx]) + [11, 12, *tail_ids]
    bufs["frame_index"].fill_(1)
    bufs["submission_sequence"].fill_(500)
    bufs["row_generations"][0] = 20
    bufs["token_ids"].zero_()
    bufs["token_ids"][: len(t2i_seq)] = torch.tensor(t2i_seq, dtype=torch.int32, device=device)
    bufs["query_lengths"][0] = len(t2i_seq)
    bufs["vision_token_indices"].fill_(-1)
    bufs["vision_feature_slot"].fill_(-1)
    prepared.graphs["encode_b1_t128"].replay()
    for step in range(3):
        bufs["diffusion_step_index"][0] = step
        prepared.graphs["denoise_b1_p48"].replay()
    bufs["frame_index"].fill_(0)
    prepared.graphs["decode_b1_128x96"].replay()
    torch.cuda.synchronize(device)
    assert bufs["completion_records"][0, 0, 5].item() == STATUS_FINISHED
    t2i_rgb = bufs["rgb_output_128x96"][0].cpu().numpy().copy()
    assert not np.array_equal(rgb_1, t2i_rgb)

    # Multi-image VISION error checks:
    # (a) Non-zero vision_feature_offset on fresh generation (image 0) must emit STATUS_ERROR.
    pix_d, pos_d, idx_d, w_d, np_d, cu_d, f0 = preuploaded[0]
    bufs["frame_index"].fill_(0)
    bufs["vision_slot"].fill_(0)
    bufs["vision_generation"].fill_(30)
    bufs["vision_feature_slot"].fill_(0)
    bufs["vision_feature_offset"].fill_(4)
    bufs["vision_num_patches"].copy_(np_d)
    bufs["vision_cu_seqlens"].copy_(cu_d)
    bufs["vision_pixel_values"][:64].copy_(pix_d)
    bufs["vision_position_ids"][:64].copy_(pos_d)
    bufs["vision_interpolation_indices"][:64].copy_(idx_d)
    bufs["vision_interpolation_weights"][:64].copy_(w_d)
    prepared.graphs["vision_p64"].replay()
    torch.cuda.synchronize(device)
    assert bufs["completion_records"][0, 0, 5].item() == STATUS_ERROR

    # (b) Valid image 0 (offset=0), followed by mismatched offset (f0 + 1) on image 1 -> STATUS_ERROR.
    bufs["vision_feature_offset"].fill_(0)
    prepared.graphs["vision_p64"].replay()
    torch.cuda.synchronize(device)
    assert bufs["completion_records"][0, 0, 5].item() == STATUS_RUNNING

    bufs["vision_feature_offset"].fill_(f0 + 1)
    prepared.graphs["vision_p64"].replay()
    torch.cuda.synchronize(device)
    assert bufs["completion_records"][0, 0, 5].item() == STATUS_ERROR

    # (c) Exceeding max_images = 3 on a 4th sequential VISION call -> STATUS_ERROR.
    bufs["vision_feature_offset"].fill_(f0)
    prepared.graphs["vision_p64"].replay()
    bufs["vision_feature_offset"].fill_(2 * f0)
    prepared.graphs["vision_p64"].replay()
    torch.cuda.synchronize(device)
    assert bufs["completion_records"][0, 0, 5].item() == STATUS_RUNNING

    bufs["vision_feature_offset"].fill_(3 * f0)
    prepared.graphs["vision_p64"].replay()
    torch.cuda.synchronize(device)
    assert bufs["completion_records"][0, 0, 5].item() == STATUS_ERROR

    # (d) Stale vision generation mismatch in ENCODE -> STATUS_ERROR.
    bufs["frame_index"].fill_(0)
    bufs["row_generations"][0] = 999
    bufs["vision_feature_slot"].fill_(0)
    bufs["vision_token_indices"][0] = 0
    prepared.graphs["encode_b1_t128"].replay()
    torch.cuda.synchronize(device)
    assert bufs["completion_records"][0, 0, 5].item() == STATUS_ERROR

    peak_bytes = torch.cuda.max_memory_allocated(device)
    assert peak_bytes < _MAX_SYNTH_GPU_BYTES, f"synthetic GPU test used {peak_bytes} B >= 3 GiB"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("quantization", ("bf16", "mxfp8", "nvfp4"))
@torch.no_grad()
def test_streaming_safetensors_loaders_bf16_mxfp8_nvfp4(tmp_path: Path, quantization: str):
    """Verify streaming safetensors loaders drop lm_head, map Qwen2.5-VL keys, and quantize block linears."""
    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    torch.empty(0, device=device)
    torch.cuda.reset_peak_memory_stats(device)
    vl_ref, dit_ref, vae_ref = _build_synthetic_modules(dtype=torch.bfloat16, seed=83, aligned_128=True)

    te_dir = tmp_path / "text_encoder"
    dit_dir = tmp_path / "transformer"
    te_dir.mkdir(parents=True, exist_ok=True)
    dit_dir.mkdir(parents=True, exist_ok=True)
    vl_ref.config.to_json_file(str(te_dir / "config.json"))
    dit_ref.save_config(dit_dir)

    # Save Qwen2.5-VL weights using Hugging Face checkpoint key prefixes (`visual.*`, `model.layers.*`, `lm_head.weight`).
    legacy_vl_tensors: dict[str, torch.Tensor] = {}
    for k, v in vl_ref.state_dict().items():
        if k.startswith("model.visual."):
            legacy_key = k.removeprefix("model.")
        elif k.startswith("model.language_model."):
            legacy_key = "model." + k.removeprefix("model.language_model.")
        else:
            legacy_key = k
        legacy_vl_tensors[legacy_key] = v.detach().clone().contiguous()
    legacy_vl_tensors["lm_head.weight"] = vl_ref.lm_head.weight.detach().clone().contiguous()
    save_file(legacy_vl_tensors, str(te_dir / "model.safetensors"))
    save_file(
        {k: v.detach().clone().contiguous() for k, v in dit_ref.state_dict().items()},
        str(dit_dir / "diffusion_pytorch_model.safetensors"),
    )

    pool = None
    if quantization == "mxfp8":
        pool = MXFP8WorkspacePool(device, initial_bytes=8 << 20)
    elif quantization == "nvfp4":
        pool = NVFP4WorkspacePool(device, initial_bytes=8 << 20)

    loaded_vl = load_qwen_edit_text_encoder_streaming(
        te_dir,
        device=device,
        dtype=torch.bfloat16,
        quantization=quantization,
        workspace_pool=pool,
    )
    loaded_dit = load_qwen_edit_transformer_streaming(
        dit_dir,
        device=device,
        dtype=torch.bfloat16,
        quantization=quantization,
        workspace_pool=pool,
    )
    assert not hasattr(loaded_vl, "lm_head")

    from hyperflare_diffusion_recipes.recipes.qwen_image_edit.bootstrap import declare_qwen_image_edit_weights

    vae_cuda = vae_ref.to(device=device)
    decl = declare_qwen_image_edit_weights(
        loaded_vl.model.visual,
        loaded_vl.model.language_model,
        loaded_dit,
        vae_cuda,
    )
    _assert_quantization_module_types_and_declared_views(
        quantization=quantization,
        visual=loaded_vl.model.visual,
        language_model=loaded_vl.model.language_model,
        dit=loaded_dit,
        vae=vae_cuda,
        rebuild_weights=decl,
    )

    ids = torch.tensor([[2, 5, 9, 14, 19]], dtype=torch.int64, device=device)
    vl_ref_cuda = vl_ref.to(device=device)
    vl_ref_cuda.model.language_model.rotary_emb = type(vl_ref_cuda.model.language_model.rotary_emb)(
        vl_ref_cuda.model.language_model.rotary_emb.config
    ).to(device=device)
    got_lm = loaded_vl.model.language_model(input_ids=ids, use_cache=False).last_hidden_state
    ref_lm = vl_ref_cuda.model.language_model(input_ids=ids, use_cache=False).last_hidden_state
    if quantization == "bf16":
        ref_vl_sd = vl_ref_cuda.state_dict()
        for k, p in loaded_vl.named_parameters():
            assert torch.equal(p, ref_vl_sd[k])
        ref_dit_sd = dit_ref.state_dict()
        for k, p in loaded_dit.named_parameters():
            assert torch.equal(p.cpu(), ref_dit_sd[k])
        assert torch.equal(got_lm, ref_lm)
    else:
        cos_sim = torch.nn.functional.cosine_similarity(got_lm.float().flatten(), ref_lm.float().flatten(), dim=0)
        assert float(cos_sim.item()) > 0.98

    assert torch.cuda.max_memory_allocated(device) < _MAX_SYNTH_GPU_BYTES


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _multipart_edit_request(
    url: str,
    *,
    prompt: str,
    png_bytes: bytes | list[bytes],
    extra_fields: dict[str, str] | None = None,
):
    boundary = "----FlareQwenEditTestBoundary"
    body = io.BytesIO()

    def write_field(name: str, value: str) -> None:
        body.write(f"--{boundary}\r\n".encode())
        body.write(f'Content-Disposition: form-data; name="{name}"\r\n\r\n'.encode())
        body.write(value.encode("utf-8"))
        body.write(b"\r\n")

    write_field("prompt", prompt)
    for key, val in (extra_fields or {}).items():
        write_field(key, val)
    images = [png_bytes] if isinstance(png_bytes, bytes) else list(png_bytes)
    field_name = "image" if len(images) == 1 else "image[]"
    for idx, img_data in enumerate(images):
        body.write(f"--{boundary}\r\n".encode())
        body.write(
            f'Content-Disposition: form-data; name="{field_name}"; filename="in_{idx}.png"\r\n'.encode()
        )
        body.write(b"Content-Type: image/png\r\n\r\n")
        body.write(img_data)
        body.write(b"\r\n")
    body.write(f"--{boundary}--\r\n".encode())

    return urllib.request.Request(
        url,
        data=body.getvalue(),
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST",
    )


_E2E_EXPORT_HELPER = '''
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from ignition.preparation.core_snapshot import export_options
from ignition.preparation.core_storage import CoreStorage
from ignition.preparation.model_core import export_core
from ignition.preparation.module_images import ModuleImages
from ignition.preparation.protection import Publisher
import torch

from hyperflare_diffusion_recipes.parameters import DiffusionResolutionsParameters
from hyperflare_diffusion_recipes.recipes.qwen_image_edit.bootstrap import (
    PreparationConfig,
    prepare_from_modules,
)
from hyperflare_diffusion_recipes.recipes.qwen_image_edit.recipe import QwenImageEditParameters
from tests.test_qwen_image_edit import _build_synthetic_modules, _build_synthetic_processor_dir


def main() -> None:
    out_dir = Path(sys.argv[1])
    out_dir.mkdir(parents=True, exist_ok=True)
    proc_dir = _build_synthetic_processor_dir(out_dir / "proc")
    vl, dit, vae = _build_synthetic_modules(dtype=torch.bfloat16, seed=77)

    key = Ed25519PrivateKey.generate()
    pub_bytes = key.public_key().public_bytes_raw()
    fingerprint = hashlib.sha256(pub_bytes).hexdigest()
    pub = Publisher(key, "local-development", "local-development", development=True)
    pub_file = out_dir / "publisher.json"
    pub_file.write_text(
        json.dumps([{"name": "Local Development", "namespace": "local-development", "public_key": list(pub_bytes), "development": True}]),
        encoding="utf-8",
    )

    params = QwenImageEditParameters(
        resolutions=DiffusionResolutionsParameters(
            catalog="128x128,128x96", spatial_multiple=32, min_side=64, max_side=256
        ),
        steps=2,
        max_concurrency=2,
        prefill_chunk=512,
    )
    config = PreparationConfig(parameters=params, device=0, dtype=torch.bfloat16, retain_graphs=True)
    core_dir = out_dir / "core"
    cache_dir = out_dir / "core_cache"
    staging_dir = out_dir / "staging"

    with ModuleImages() as images, export_options(cache_dir):
        torch.cuda.set_device(0)
        storage = CoreStorage(world=1)
        with storage:
            prepared = prepare_from_modules(
                text_encoder=vl,
                transformer=dit,
                vae=vae,
                processor_dir=proc_dir,
                model_config_dir=proc_dir,
                config=config,
                model_id="test/qwen-image-edit-synth",
                served_model_name="Qwen-Image-Edit-Synth",
                core_storage=storage,
                text_buckets=(128, 512),
                patch_capacities=(256, 512),
                features_per_request=384,
                max_images=3,
                vae_canvases=((128, 128), (128, 96)),
                vit_canvases=((56, 56), (84, 56)),
                vit_patch_capacity=32,
                encoder_seq_len=192,
            )
        with prepared:
            export_core(
                prepared,
                images,
                storage,
                core_dir,
                options={},
                publisher=pub,
                staging=staging_dir,
            )

    (out_dir / "meta.json").write_text(
        json.dumps(
            {
                "core_dir": str(core_dir),
                "publisher_json": str(pub_file),
                "fingerprint": fingerprint,
            }
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
'''


@pytest.mark.skipif(
    not (torch.cuda.is_available() and FLARE_BIN is not None and os.environ.get("FLARE_RUN_QWEN_EDIT_SERVE_TEST") == "1"),
    reason="requires CUDA, flare binary (FLARE_BIN or PATH), and FLARE_RUN_QWEN_EDIT_SERVE_TEST=1",
)
def test_synthetic_export_and_native_flare_serve(tmp_path: Path):
    """Export synthetic Qwen-Image-Edit core and serve live 1..3-image `/v1/images/edits` + `/v1/images/generations` via `flare run`."""
    helper = tmp_path / "export_qwen_edit.py"
    helper.write_text(_E2E_EXPORT_HELPER, encoding="utf-8")
    work_dir = tmp_path / "work"
    env = dict(os.environ)
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1])
    export_proc = subprocess.run(
        [sys.executable, str(helper), str(work_dir)],
        capture_output=True,
        text=True,
        timeout=180,
        env=env,
    )
    assert export_proc.returncode == 0, f"export failed:\nSTDOUT:\n{export_proc.stdout}\nSTDERR:\n{export_proc.stderr}"

    meta = json.loads((work_dir / "meta.json").read_text(encoding="utf-8"))
    core_dir = Path(meta["core_dir"])
    pub_file = Path(meta["publisher_json"])
    trust_file = work_dir / "trust.toml"
    fingerprint = meta["fingerprint"]

    weight_bytes = sum(p.stat().st_size for p in (core_dir / "weights").rglob("*.safetensors"))
    init_state_files = list(core_dir.glob("deployments/*/rank-0/initial-state.safetensors"))
    assert len(init_state_files) == 1
    assert weight_bytes > 2_000_000
    assert init_state_files[0].stat().st_size < 10_000_000

    port = _free_port()
    base = f"http://127.0.0.1:{port}"
    proc = subprocess.Popen(
        [
            str(FLARE_BIN),
            "run",
            str(core_dir),
            "--gpus",
            "0",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--no-advertise",
            "--publisher-keys",
            str(pub_file),
            "--trust-store",
            str(trust_file),
            "--dangerously-accept-publisher",
            "local-development",
            "--dangerously-approve-key",
            fingerprint,
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        env=dict(os.environ),
    )
    try:
        deadline = time.monotonic() + 60.0
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                out = proc.stdout.read() if proc.stdout else ""
                raise AssertionError(f"flare run exited early ({proc.returncode}):\n{out}")
            try:
                with urllib.request.urlopen(f"{base}/v1/models", timeout=2.0) as resp:
                    if resp.status == 200:
                        models_payload = json.loads(resp.read().decode("utf-8"))
                        break
            except Exception:
                time.sleep(0.25)
        else:
            raise AssertionError("timed out waiting for flare run /v1/models")

        m0 = models_payload["data"][0]
        assert m0["architecture"]["modality"] == "text+image->image"
        assert m0["flare"]["image_editing"] is True
        with urllib.request.urlopen(f"{base}/v1/model/info", timeout=5.0) as resp:
            assert resp.status == 200
            info_payload = json.loads(resp.read().decode("utf-8"))
        info0 = info_payload["data"][0]["model_info"]
        assert "/v1/images/edits" in info0["supported_endpoints"]
        assert "/v1/images/generations" in info0["supported_endpoints"]
        assert info0["supports_vision"] is True

        # Multipart /v1/images/edits with 1 and 2 PNGs.
        pngs: list[bytes] = []
        for color in ((64, 160, 220), (220, 96, 64)):
            buf = io.BytesIO()
            Image.new("RGB", (256, 256), color=color).save(buf, format="PNG")
            pngs.append(buf.getvalue())

        for batch_pngs in (pngs[:1], pngs):
            req = _multipart_edit_request(
                f"{base}/v1/images/edits",
                prompt="combine bird and sky",
                png_bytes=batch_pngs,
                extra_fields={"size": "128x96", "response_format": "b64_json", "num_inference_steps": "2"},
            )
            try:
                with urllib.request.urlopen(req, timeout=30.0) as resp:
                    assert resp.status == 200
                    edit_body = json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as err:
                raise AssertionError(
                    f"/v1/images/edits failed HTTP {err.code}: {err.read().decode('utf-8', 'replace')}"
                ) from err
            out_img = Image.open(io.BytesIO(base64.b64decode(edit_body["data"][0]["b64_json"])))
            assert out_img.size == (128, 96)

        # JSON /v1/images/generations T2I fallback.
        gen_req = urllib.request.Request(
            f"{base}/v1/images/generations",
            data=json.dumps({"prompt": "blue bird", "size": "128x128", "response_format": "b64_json"}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(gen_req, timeout=30.0) as resp:
            assert resp.status == 200
            gen_body = json.loads(resp.read().decode("utf-8"))
        gen_img = Image.open(io.BytesIO(base64.b64decode(gen_body["data"][0]["b64_json"])))
        assert gen_img.size == (128, 128)

        # Unsupported negative_prompt must be rejected with HTTP 400.
        bad_req = urllib.request.Request(
            f"{base}/v1/images/generations",
            data=json.dumps({"prompt": "blue bird", "negative_prompt": "blurry"}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(bad_req, timeout=10.0)
        assert exc_info.value.code == 400
    finally:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=15.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5.0)
