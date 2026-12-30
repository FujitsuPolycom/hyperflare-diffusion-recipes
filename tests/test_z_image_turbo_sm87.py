# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU contract, planner, numerical parity, and pre-packer tests for Z-Image-Turbo SM87 Q4_0/Q4_G128."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys

from diffusers import AutoencoderKL
from diffusers.models.transformers.transformer_z_image import ZImageTransformer2DModel
from ignition.errors import UsageError
from ignition.parameters import ParameterContext
from ignition.planning import Gpu, fit, plan
from ignition.preparation.rebuild_manifest import weight_payload_request
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import Qwen3Config, Qwen3Model

from hyperflare_diffusion_recipes.cli import main as cli_main
from hyperflare_diffusion_recipes.components.q4_0 import (
    Q4_0_BYTES_PER_GROUP,
    Q4_0_FORMAT_VERSION,
    Q4_0_GROUP_SIZE,
    Q4_G128_FORMAT_VERSION,
    Q4Embedding,
    Q4G128Linear,
    Q4Linear,
    Q4WorkspacePool,
    dequantize_q4_0_tensor,
    q4_0_tensor_bytes,
    q4_g128_tensor_bytes,
    q4_linear_needs_workspace,
    quantize_per_row_s8_for_q4_g128,
    quantize_tensor_to_q4_0,
    resolve_q4_gemm_backend,
)
from hyperflare_diffusion_recipes.parameters import DiffusionResolutionsParameters
from hyperflare_diffusion_recipes.recipes import resolve
from hyperflare_diffusion_recipes.recipes.z_image_turbo.bootstrap import (
    _ZImageTurboFastAttnProcessor,
    _enable_fast_z_image_attention,
    _enable_fused_rms_norm,
    _enable_inplace_ffn_silu_gating,
    _enable_inplace_vae_silu,
    declare_z_image_turbo_weights,
    is_qwen3_text_encoder_q4_linear,
    is_z_image_transformer_q4_linear,
    load_z_image_turbo_components,
    quantize_z_image_modules_to_q4,
)
from hyperflare_diffusion_recipes.recipes.z_image_turbo.model import (
    ZImageTurboDecoder,
    ZImageTurboDenoiser,
    ZImageTurboTextEncoder,
)
from hyperflare_diffusion_recipes.recipes.z_image_turbo.recipe import (
    CANVAS_MULTIPLE,
    ZImageTurboParameters,
)

# Exact linear (out_features, in_features) shapes in Tongyi-MAI/Z-Image-Turbo.
_DIT_EXACT_SHAPES: tuple[tuple[int, int], ...] = (
    (3840, 3840),
    (10240, 3840),
    (3840, 10240),
    (15360, 256),
)
_QWEN3_4B_EXACT_SHAPES: tuple[tuple[int, int], ...] = (
    (4096, 2560),
    (1024, 2560),
    (2560, 4096),
    (9728, 2560),
    (2560, 9728),
)


def _ga10b_8gb_gpu(*, free_bytes: int = int(7.64 * (1 << 30))) -> Gpu:
    return Gpu(
        index=0,
        name="Orin",
        uuid="GPU-GA10B-ORIN-NANO-8GB",
        total_bytes=8 << 30,
        free_bytes=free_bytes,
        capability=(8, 7),
        integrated=True,
    )


def test_z_image_turbo_recipe_imports_offline_with_sm87_params():
    script = (
        "import sys\n"
        "from hyperflare_diffusion_recipes.recipes import resolve\n"
        "z = resolve('z-image-turbo')\n"
        "assert z.recipe.parameters.weight_quant == 'bf16'\n"
        "assert z.recipe.parameters.vae_dtype == 'bfloat16'\n"
        "assert z.recipe.parameters.attention_backend == 'sdpa'\n"
        "forbidden = {'torch', 'diffusers', 'transformers', 'triton'}\n"
        "loaded = forbidden.intersection(sys.modules)\n"
        "assert not loaded, f'unexpected heavy imports in recipe.py: {sorted(loaded)}'\n"
    )
    proc = subprocess.run([sys.executable, "-c", script], check=False, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr


def test_z_image_turbo_cli_help_and_validation(capsys):
    with pytest.raises(SystemExit) as exc:
        cli_main(["export", "z-image-turbo", "--help"])
    assert exc.value.code == 0
    stdout = capsys.readouterr().out
    for flag in ("--weight-quant", "--vae-dtype", "--attention-backend"):
        assert flag in stdout

    zimage = resolve("z-image-turbo")
    ctx = ParameterContext(recipe=zimage.recipe, checkpoint=zimage.checkpoint)
    for quant in ("bf16", "q4_0", "q4_g128"):
        ZImageTurboParameters(weight_quant=quant).validate(ctx)
    for attn in ("sdpa", "sage"):
        ZImageTurboParameters(attention_backend=attn).validate(ctx)

    with pytest.raises(UsageError, match="--weight-quant"):
        ZImageTurboParameters(weight_quant="int2").validate(ctx)
    with pytest.raises(UsageError, match="--vae-dtype"):
        ZImageTurboParameters(vae_dtype="float16").validate(ctx)
    with pytest.raises(UsageError, match="--attention-backend"):
        ZImageTurboParameters(attention_backend="flash3").validate(ctx)


@pytest.mark.parametrize("weight_quant", ["q4_0", "q4_g128"])
def test_z_image_turbo_sm87_q4_plans_on_8gb_ga10b(weight_quant, monkeypatch):
    zimage = resolve("z-image-turbo")
    res_9 = DiffusionResolutionsParameters(
        catalog="512x512,768x768,1024x1024,1280x720,720x1280,1344x768,768x1344,640x1408,1344x576",
        spatial_multiple=CANVAS_MULTIPLE,
        min_side=256,
        max_side=2048,
    )
    params = ZImageTurboParameters(
        resolutions=res_9,
        max_concurrency=1,
        max_concurrency_limit=16,
        prefill_chunk=512,
        weight_quant=weight_quant,
        vae_dtype="bfloat16",
    )

    gpu_764 = _ga10b_8gb_gpu(free_bytes=int(7.64 * (1 << 30)))
    fitted = fit(zimage.recipe, zimage.checkpoint, (gpu_764,), parameters=params)
    assert fitted.fits, (
        f"expected fit on 8 GiB ga10b ({weight_quant}), "
        f"got fixed={fitted.fixed_bytes / 2**30:.3f} GiB > supply={fitted.supply_bytes / 2**30:.3f} GiB"
    )
    assert (fitted.pages, fitted.snapshots) == (0, 0)

    planned = plan(zimage.recipe, zimage.checkpoint, (gpu_764,), selected=(0,), parameters=params)
    assert planned.fits
    assert planned.weights_bytes == fitted.weights_bytes
    if weight_quant == "q4_g128":
        assert planned.weights_bytes < int(5.15 * (1 << 30))
        assert planned.fixed_bytes < int(5.80 * (1 << 30))
    else:
        assert planned.weights_bytes < int(5.40 * (1 << 30))

    # Headless Linux Jetson Orin Nano MemAvailable (7.16 GiB) with 128 MiB integrated headroom.
    monkeypatch.setattr("ignition.planning.is_small_integrated_memory", lambda total: total <= (16 << 30))
    gpu_716 = _ga10b_8gb_gpu(free_bytes=int(7.16 * (1 << 30)))
    fitted_linux = fit(zimage.recipe, zimage.checkpoint, (gpu_716,), parameters=params)
    assert fitted_linux.headroom_bytes == 128 << 20
    assert fitted_linux.fits


def test_z_image_turbo_default_bf16_budget_unchanged():
    zimage = resolve("z-image-turbo")
    gpu_8gb = _ga10b_8gb_gpu()
    fitted_small = fit(zimage.recipe, zimage.checkpoint, (gpu_8gb,))
    assert not fitted_small.fits
    assert fitted_small.weights_bytes == zimage.checkpoint.device_bytes

    gpu_96gb = Gpu(
        index=0, name="RTX PRO 6000", uuid="GPU-96", total_bytes=96 << 30, free_bytes=94 << 30, capability=(12, 0)
    )
    fitted_large = fit(zimage.recipe, zimage.checkpoint, (gpu_96gb,))
    assert fitted_large.fits
    assert fitted_large.weights_bytes == zimage.checkpoint.device_bytes
    assert fitted_large.graph_bytes == 4 << 30


def test_q4_0_bit_layout_and_backend_resolution():
    """Verify nibble packing matches `unpack_q4_half16` and workspace policy prefers W4A16."""
    vals = torch.tensor(
        [
            [
                -7, -6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7, -7,
                7, 6, 5, 4, 3, 2, 1, 0, -1, -2, -3, -4, -5, -6, -7, 0,
            ]
        ],
        dtype=torch.float32,
    ) * 0.5
    qs, scales = quantize_tensor_to_q4_0(vals)
    assert qs.shape == (1, 4)
    assert qs.dtype == torch.int32
    assert scales.shape == (1, 1)
    assert scales.dtype == torch.float16
    assert qs.nbytes + scales.nbytes == Q4_0_BYTES_PER_GROUP

    d = float(scales[0, 0].to(torch.float32).item())
    words = [int(qs[0, t].item()) & 0xFFFFFFFF for t in range(4)]
    unpacked = [0.0] * Q4_0_GROUP_SIZE
    for t in range(4):
        w = words[t]
        for k in range(4):
            byte_val = (w >> (8 * k)) & 0xFF
            lo = byte_val & 0x0F
            hi = (byte_val >> 4) & 0x0F
            unpacked[4 * t + k] = d * (lo - 8.0)
            unpacked[16 + 4 * t + k] = d * (hi - 8.0)

    expected = torch.tensor([unpacked], dtype=torch.float32)
    deq = dequantize_q4_0_tensor(qs, scales, 1, 32, dtype=torch.float32)
    assert torch.equal(deq, expected)
    assert torch.allclose(deq, vals, atol=1e-3, rtol=0.0)

    zeros = torch.zeros((2, 64), dtype=torch.float32)
    z_qs, z_sc = quantize_tensor_to_q4_0(zeros)
    z_deq = dequantize_q4_0_tensor(z_qs, z_sc, 2, 64, dtype=torch.float32)
    assert torch.isfinite(z_deq).all()
    assert torch.equal(z_deq, zeros)

    assert resolve_q4_gemm_backend("auto") == "w4a16"
    assert not q4_linear_needs_workspace("auto", device="cpu")
    assert not q4_linear_needs_workspace("w4a16", device="cpu")
    assert q4_linear_needs_workspace("dequant", device="cpu")


@pytest.mark.parametrize("out_features,in_features", [*_DIT_EXACT_SHAPES, *_QWEN3_4B_EXACT_SHAPES])
def test_q4_0_and_q4_g128_linear_parity_across_exact_shapes(out_features, in_features):
    """Exercise every exact Z-Image-Turbo DiT and Qwen3-4B (N, K) linear geometry on CPU."""
    torch.manual_seed(out_features * 31 + in_features)
    assert in_features % Q4_0_GROUP_SIZE == 0
    assert q4_0_tensor_bytes(out_features, in_features) == out_features * (in_features // 32) * 18
    assert q4_g128_tensor_bytes(out_features, in_features) == (
        out_features * (in_features // 2) + out_features * (in_features // 128) * 2
    )

    sample_n = min(out_features, 128)
    w_bf16 = (torch.randn((sample_n, in_features), dtype=torch.float32) * (in_features**-0.5)).to(torch.bfloat16)
    bias_bf16 = (torch.randn((sample_n,), dtype=torch.float32) * 0.05).to(torch.bfloat16)

    q4_lin = Q4Linear.from_float_tensor(w_bf16, bias=bias_bf16, workspace_pool=None)
    g128_lin = Q4G128Linear.from_float_tensor(w_bf16, bias=bias_bf16, device="cpu")

    for rows in (1, 17):
        x = torch.randn((1, rows, in_features), dtype=torch.bfloat16)
        with torch.no_grad():
            ref = F.linear(x.float(), w_bf16.float(), bias_bf16.float())
            w_deq = dequantize_q4_0_tensor(q4_lin.qs, q4_lin.scales, sample_n, in_features, dtype=torch.float32)
            ref_deq = F.linear(x.float(), w_deq, bias_bf16.float())
            got_q4 = q4_lin(x).float()
            got_g128 = g128_lin(x).float()
        assert got_q4.shape == ref.shape and got_g128.shape == ref.shape
        assert torch.isfinite(got_q4).all() and torch.isfinite(got_g128).all()
        rel_l2_q4 = float((got_q4 - ref).norm() / ref.norm().clamp_min(1e-6))
        rel_l2_g128 = float((got_g128 - ref).norm() / ref.norm().clamp_min(1e-6))
        deq_rel_l2 = float((got_q4 - ref_deq).norm() / ref_deq.norm().clamp_min(1e-6))
        assert rel_l2_q4 < 0.14
        assert rel_l2_g128 < 0.16
        assert deq_rel_l2 < 0.01


def test_q4_0_embedding_parity_and_bounds():
    torch.manual_seed(7)
    vocab, dim = 256, 2560
    emb = nn.Embedding(vocab, dim).to(torch.bfloat16)
    q4_emb = Q4Embedding.from_embedding(emb, device="cpu")
    assert q4_emb.qs.nbytes + q4_emb.scales.nbytes == q4_0_tensor_bytes(vocab, dim)

    ids = torch.tensor([[0, 5, 42, 255]], dtype=torch.long)
    with torch.no_grad():
        ref = emb(ids).float()
        got = q4_emb(ids).float()
    assert got.shape == (1, 4, dim)
    assert torch.isfinite(got).all()
    assert float((got - ref).norm() / ref.norm().clamp_min(1e-6)) < 0.12

    oob = q4_emb(torch.tensor([[-1, vocab]], dtype=torch.long))
    assert torch.equal(oob, torch.zeros_like(oob))


def _build_tiny_z_image_modules(seed: int = 13, *, dim: int = 96, hidden_size: int = 64):
    torch.manual_seed(seed)
    n_heads = dim // 32
    qwen_cfg = Qwen3Config(
        vocab_size=64,
        hidden_size=hidden_size,
        intermediate_size=hidden_size * 2,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=hidden_size // 4,
    )
    qwen3 = Qwen3Model(qwen_cfg).to(torch.bfloat16).eval()
    transformer = ZImageTransformer2DModel(
        all_patch_size=(2,),
        all_f_patch_size=(1,),
        in_channels=4,
        dim=dim,
        n_layers=2,
        n_refiner_layers=1,
        n_heads=n_heads,
        n_kv_heads=n_heads,
        cap_feat_dim=hidden_size,
        axes_dims=[8, 12, 12],
        axes_lens=[128, 32, 32],
    ).to(torch.bfloat16).eval()
    vae = AutoencoderKL(
        in_channels=3,
        out_channels=3,
        down_block_types=("DownEncoderBlock2D", "DownEncoderBlock2D"),
        up_block_types=("UpDecoderBlock2D", "UpDecoderBlock2D"),
        block_out_channels=(8, 8),
        layers_per_block=1,
        latent_channels=4,
        norm_num_groups=4,
        scaling_factor=0.3611,
        shift_factor=0.1159,
        use_quant_conv=False,
        use_post_quant_conv=False,
    ).to(torch.bfloat16).eval()
    return qwen3, transformer, vae


@pytest.mark.parametrize("weight_quant", ["q4_0", "q4_g128"])
def test_z_image_turbo_q4_modules_parity_and_weight_declaration(weight_quant):
    dim = 384 if weight_quant == "q4_g128" else 96
    hidden = 128 if weight_quant == "q4_g128" else 64
    qwen3_bf16, dit_bf16, _ = _build_tiny_z_image_modules(seed=21, dim=dim, hidden_size=hidden)
    qwen3_q4, dit_q4, vae_q4 = _build_tiny_z_image_modules(seed=21, dim=dim, hidden_size=hidden)

    enc_bf16 = ZImageTurboTextEncoder(qwen3_bf16).eval()
    enc_q4 = ZImageTurboTextEncoder(qwen3_q4).eval()
    ws = Q4WorkspacePool("cpu", max_dequant_elems=64 * 1024) if weight_quant == "q4_0" else None
    text_n, dit_n = quantize_z_image_modules_to_q4(
        encode_stage=enc_q4,
        transformer=dit_q4,
        weight_quant=weight_quant,
        workspace_pool=ws,
        device="cpu",
        quantize_embed_tokens=True,
    )
    assert text_n == 2 * 7
    assert dit_n == 4 * 7 + 3
    assert isinstance(enc_q4.embed_tokens, Q4Embedding)
    assert isinstance(dit_q4.all_x_embedder["2-1"], nn.Linear)
    assert isinstance(dit_q4.all_final_layer["2-1"].linear, nn.Linear)
    assert isinstance(dit_q4.t_embedder.mlp[0], nn.Linear)
    assert isinstance(dit_q4.cap_embedder[1], nn.Linear)

    ids = torch.tensor([[1, 5, 9, 13, 17, 21, 25, 29] * 4], dtype=torch.long)
    with torch.no_grad():
        prompt_ref = enc_bf16(ids).float()
        prompt_q4 = enc_q4(ids).float()
    assert torch.isfinite(prompt_q4).all()
    assert float(F.cosine_similarity(prompt_q4.reshape(-1), prompt_ref.reshape(-1), dim=0)) > 0.96

    den_bf16 = ZImageTurboDenoiser(dit_bf16, width=64, height=48, text_seq_len=32, num_steps=4).eval()
    den_q4 = ZImageTurboDenoiser(dit_q4, width=64, height=48, text_seq_len=32, num_steps=4).eval()
    latents = torch.randn((1, 4, 6, 8), dtype=torch.float32)
    with torch.no_grad():
        next_ref = den_bf16(latents, prompt_ref.to(torch.bfloat16), torch.tensor(0, dtype=torch.int32))
        next_q4 = den_q4(latents, prompt_q4.to(torch.bfloat16), torch.tensor(0, dtype=torch.int32))
    assert torch.isfinite(next_q4).all()
    assert float(F.cosine_similarity(next_q4.reshape(-1), next_ref.reshape(-1), dim=0)) > 0.96

    dec_q4 = ZImageTurboDecoder(vae_q4, squeeze_batch=True).eval()
    with torch.no_grad():
        rgb = dec_q4(next_q4)
    assert rgb.shape == (12, 16, 3)
    assert rgb.dtype == torch.uint8

    # Weight declaration must cover every Q4Linear/Q4G128Linear and Q4Embedding buffer while excluding workspace scratch.
    decl = declare_z_image_turbo_weights(enc_q4, dit_q4, vae_q4)
    req = weight_payload_request(decl)
    addrs = {v["address"] for v in req["views"]}
    assert enc_q4.embed_tokens.qs.data_ptr() in addrs
    assert enc_q4.embed_tokens.scales.data_ptr() in addrs
    expected_cls = Q4G128Linear if weight_quant == "q4_g128" else Q4Linear
    for mod in (*enc_q4.modules(), *dit_q4.modules()):
        if isinstance(mod, expected_cls):
            assert mod.qs.data_ptr() in addrs
            assert mod.scales.data_ptr() in addrs
            if mod.bias is not None:
                assert mod.bias.data_ptr() in addrs
    if ws is not None:
        assert ws.buffer.data_ptr() not in addrs


@pytest.mark.parametrize("quant_format", ["q4_0", "q4_g128"])
def test_pack_z_image_turbo_q4_sm87_roundtrip(tmp_path: Path, quant_format: str):
    """Run scripts/pack_z_image_turbo_q4_sm87.py for q4_0 and q4_g128 and verify reload parity."""
    repo_root = Path(__file__).resolve().parents[1]
    script_path = repo_root / "scripts" / "pack_z_image_turbo_q4_sm87.py"
    assert script_path.is_file()

    src_dir = tmp_path / f"raw_{quant_format}"
    dst_dir = tmp_path / f"packed_{quant_format}"
    qwen3, dit, vae = _build_tiny_z_image_modules(seed=37, dim=128, hidden_size=128)

    qwen3.save_pretrained(src_dir / "text_encoder", safe_serialization=True)
    dit.to(torch.float32).save_pretrained(src_dir / "transformer", safe_serialization=True)
    vae.to(torch.float32).save_pretrained(src_dir / "vae", safe_serialization=True)
    (src_dir / "tokenizer").mkdir(parents=True, exist_ok=True)
    (src_dir / "tokenizer" / "tokenizer.json").write_text("{}", encoding="utf-8")
    (src_dir / "model_index.json").write_text(json.dumps({"_class_name": "ZImagePipeline"}), encoding="utf-8")

    expected_fmt = Q4_G128_FORMAT_VERSION if quant_format == "q4_g128" else Q4_0_FORMAT_VERSION

    # 1. Dry-run audit must not create dst_dir.
    dry_proc = subprocess.run(
        [
            sys.executable,
            str(script_path),
            "--src",
            str(src_dir),
            "--dst",
            str(dst_dir),
            "--quant-format",
            quant_format,
            "--dry-run",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert dry_proc.returncode == 0, dry_proc.stderr
    assert not dst_dir.exists()
    dry_manifest = json.loads(dry_proc.stdout)
    assert dry_manifest["format"] == expected_fmt
    assert dry_manifest["stats"]["text_encoder"]["dropped_tensors"] > 0
    assert dry_manifest["stats"]["vae"]["dropped_tensors"] > 0

    # 2. Full CPU packing run.
    pack_proc = subprocess.run(
        [
            sys.executable,
            str(script_path),
            "--src",
            str(src_dir),
            "--dst",
            str(dst_dir),
            "--quant-format",
            quant_format,
            "--vae-dtype",
            "bfloat16",
            "--quantize-embed-tokens",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert pack_proc.returncode == 0, pack_proc.stderr
    manifest_file = dst_dir / "q4_manifest.json"
    sha_file = dst_dir / "SHA256SUMS"
    assert manifest_file.is_file() and sha_file.is_file()
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    assert manifest["format"] == expected_fmt
    assert manifest["embed_tokens_quantized"] is True
    assert manifest["vae_dtype"] == "bfloat16"

    for line in sha_file.read_text(encoding="utf-8").splitlines():
        expected_hex, rel_path = line.split("  ", 1)
        actual_hex = hashlib.sha256((dst_dir / rel_path).read_bytes()).hexdigest()
        assert actual_hex == expected_hex, f"SHA256 mismatch for {rel_path}"

    # 3. Loading a pre-packed Q4 checkpoint with weight_quant="bf16" fails closed.
    with pytest.raises(ValueError, match=f"--weight-quant {quant_format}"):
        load_z_image_turbo_components(dst_dir, device="cpu", weight_quant="bf16")

    # 4. Reload pre-packed checkpoint and verify bit-exact parity with online load from raw src_dir.
    te_packed, dit_packed, vae_packed, ws_packed = load_z_image_turbo_components(
        dst_dir, device="cpu", dtype=torch.bfloat16, weight_quant=quant_format, vae_dtype="bfloat16"
    )
    te_online, dit_online, vae_online, _ = load_z_image_turbo_components(
        src_dir, device="cpu", dtype=torch.bfloat16, weight_quant=quant_format, vae_dtype="bfloat16"
    )
    assert ws_packed is None
    expected_linear = Q4G128Linear if quant_format == "q4_g128" else Q4Linear
    assert any(isinstance(m, expected_linear) for m in dit_packed.modules())
    assert any(isinstance(m, expected_linear) for m in te_packed.modules())

    ids = torch.tensor([[2, 7, 11, 19, 23, 31, 37, 41] * 4], dtype=torch.long)
    latents = torch.randn((1, 4, 6, 8), dtype=torch.float32)
    with torch.no_grad():
        p_packed = ZImageTurboTextEncoder(te_packed).eval()(ids)
        p_online = ZImageTurboTextEncoder(te_online).eval()(ids)
        assert torch.equal(p_packed, p_online)

        d_packed = ZImageTurboDenoiser(dit_packed, width=64, height=48, text_seq_len=32, num_steps=4).eval()(
            latents, p_packed, torch.tensor(0, dtype=torch.int32)
        )
        d_online = ZImageTurboDenoiser(dit_online, width=64, height=48, text_seq_len=32, num_steps=4).eval()(
            latents, p_online, torch.tensor(0, dtype=torch.int32)
        )
        assert torch.equal(d_packed, d_online)

        rgb_packed = ZImageTurboDecoder(vae_packed, squeeze_batch=True).eval()(d_packed)
        rgb_online = ZImageTurboDecoder(vae_online, squeeze_batch=True).eval()(d_online)
        assert torch.equal(rgb_packed, rgb_online)


def test_quantization_predicates_match_expected_submodules():
    assert is_z_image_transformer_q4_linear("layers.0.attention.to_q")
    assert is_z_image_transformer_q4_linear("layers.29.attention.to_out.0")
    assert is_z_image_transformer_q4_linear("noise_refiner.1.feed_forward.w2")
    assert is_z_image_transformer_q4_linear("context_refiner.0.feed_forward.w1")
    assert is_z_image_transformer_q4_linear("layers.12.adaLN_modulation.0")
    assert not is_z_image_transformer_q4_linear("all_x_embedder.2-1")
    assert not is_z_image_transformer_q4_linear("all_final_layer.2-1.linear")
    assert not is_z_image_transformer_q4_linear("t_embedder.mlp.0")
    assert not is_z_image_transformer_q4_linear("cap_embedder.1")

    assert is_qwen3_text_encoder_q4_linear("layers.0.self_attn.q_proj")
    assert is_qwen3_text_encoder_q4_linear("layers.34.mlp.down_proj")
    assert not is_qwen3_text_encoder_q4_linear("embed_tokens")
    assert not is_qwen3_text_encoder_q4_linear("norm")


def test_tiled_vae_decoder_matches_untiled_shape_and_constant_field():
    _, _, vae = _build_tiny_z_image_modules(seed=51)
    vae = vae.to(torch.float32).eval()
    dec_untiled = ZImageTurboDecoder(
        vae, width=32, height=24, vae_spatial_compression=2, squeeze_batch=True
    ).eval()
    dec_single_tile = ZImageTurboDecoder(
        vae,
        width=32,
        height=24,
        vae_spatial_compression=2,
        squeeze_batch=True,
        tile_latent_size=16,
        tile_latent_overlap=2,
    ).eval()
    dec_multi_tile = ZImageTurboDecoder(
        vae,
        width=32,
        height=24,
        vae_spatial_compression=2,
        squeeze_batch=True,
        tile_latent_size=8,
        tile_latent_overlap=2,
    ).eval()
    torch.manual_seed(52)
    latents = torch.randn(1, 4, 12, 16, dtype=torch.float32)
    with torch.no_grad():
        rgb_untiled = dec_untiled(latents)
        rgb_single = dec_single_tile(latents)
        rgb_multi = dec_multi_tile(latents)
    assert torch.equal(rgb_single, rgb_untiled)
    assert rgb_multi.shape == (24, 32, 3)
    assert rgb_multi.dtype == torch.uint8

    # Verify exact partition-of-unity feather blending with a pointwise 2x decoder.
    pointwise = torch.nn.Sequential(
        torch.nn.Upsample(scale_factor=2, mode="nearest"),
        torch.nn.Conv2d(4, 3, kernel_size=1),
    ).eval()
    dec_multi_tile.post_quant_conv = None
    dec_multi_tile.decoder = pointwise
    dec_untiled.post_quant_conv = None
    dec_untiled.decoder = pointwise
    with torch.no_grad():
        assert torch.equal(dec_multi_tile(latents), dec_untiled(latents))


def test_fused_rms_norm_inplace_ffn_vae_and_fast_attention_backends():
    _, dit_ref, vae_ref = _build_tiny_z_image_modules(seed=61, dim=128, hidden_size=128)
    _, dit_opt, vae_opt = _build_tiny_z_image_modules(seed=61, dim=128, hidden_size=128)
    dit_ref = dit_ref.to(torch.float32).eval()
    dit_opt = dit_opt.to(torch.float32).eval()
    _enable_fused_rms_norm(dit_opt)
    _enable_inplace_ffn_silu_gating(dit_opt)
    _enable_inplace_vae_silu(vae_opt)

    assert all(m.inplace for m in vae_opt.decoder.modules() if isinstance(m, nn.SiLU))

    ffn_ref = dit_ref.layers[0].feed_forward
    ffn_opt = dit_opt.layers[0].feed_forward
    dim = ffn_ref.w1.in_features
    torch.manual_seed(62)
    for seq_len in (64, 1600):
        x = torch.randn(1, seq_len, dim, dtype=torch.float32)
        with torch.no_grad():
            assert torch.allclose(ffn_ref(x), ffn_opt(x), atol=1e-5, rtol=1e-5)

    rn_ref = dit_ref.layers[0].attention_norm1
    rn_opt = dit_opt.layers[0].attention_norm1
    x_rn = torch.randn(1, 32, dim, dtype=torch.float32)
    with torch.no_grad():
        assert torch.allclose(rn_ref(x_rn), rn_opt(x_rn), atol=1e-5, rtol=1e-5)

    # In-place VAE SiLU must be bit-exact with out-of-place SiLU.
    latents = torch.randn((1, 4, 6, 8), dtype=torch.float32)
    with torch.no_grad():
        rgb_ref = ZImageTurboDecoder(vae_ref, squeeze_batch=True).eval()(latents)
        rgb_opt = ZImageTurboDecoder(vae_opt, squeeze_batch=True).eval()(latents)
    assert torch.equal(rgb_ref, rgb_opt)

    # Fast attention supports explicit `sdpa` and `sage` (clean SDPA fallback on CPU/short seqs).
    for backend in ("sdpa", "sage"):
        _enable_fast_z_image_attention(dit_opt, attention_backend=backend)
        proc = dit_opt.layers[0].attention.processor
        assert isinstance(proc, _ZImageTurboFastAttnProcessor)
        assert proc.attention_backend == backend

    # Shared per-row INT8 prequantization in Q4G128Linear must be bit-exact with direct calls.
    torch.manual_seed(91)
    w = (torch.randn(128, 256, dtype=torch.float32) * (256**-0.5)).to(torch.bfloat16)
    bias = (torch.randn(128, dtype=torch.float32) * 0.05).to(torch.bfloat16)
    x_q = torch.randn(1, 24, 256, dtype=torch.bfloat16)
    lin = Q4G128Linear.from_float_tensor(w, bias=bias, device="cpu")
    with torch.no_grad():
        y_direct = lin(x_q)
        pre = quantize_per_row_s8_for_q4_g128(x_q.reshape(24, 256))
        y_shared = lin(x_q, pre_q8=pre)
        ref = F.linear(x_q.float(), w.float(), bias.float())
    assert torch.equal(y_direct, y_shared)
    assert float(F.cosine_similarity(y_direct.float().reshape(-1), ref.reshape(-1), dim=0)) > 0.99
