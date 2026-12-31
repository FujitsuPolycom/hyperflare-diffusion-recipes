# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit, numerical parity, and CUDA graph tests for ACE-Step v1.5 XL Turbo (`acestep_v15`)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

from diffusers import AceStepPipeline, FlowMatchEulerDiscreteScheduler
from diffusers.models.autoencoders.autoencoder_oobleck import AutoencoderOobleck
from diffusers.models.condition_embedders.condition_embedder_ace_step import AceStepConditionEncoder
from diffusers.models.transformers.ace_step_transformer import AceStepTransformer1DModel
from ignition.declaration import RankCosts
from ignition.errors import UsageError
from ignition.parameters import ParameterContext
from ignition.preparation import core_proto, runtime_core_pb2 as pb
from ignition.preparation.rebuild_manifest import rebuild_weights_metadata, weight_payload_request
from jinja2 import Environment
import pytest
from safetensors.torch import save_file
from tokenizers import Tokenizer, models, pre_tokenizers, processors
import torch
from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3Model

from hyperflare_diffusion_recipes.components.mxfp8 import MXFP8Linear, MXFP8WorkspacePool
from hyperflare_diffusion_recipes.components.philox import philox_normal
from hyperflare_diffusion_recipes.components.preparation import (
    STATUS_FINISHED,
    STATUS_INACTIVE,
    STATUS_RUNNING,
)
from hyperflare_diffusion_recipes.recipes import resolve
from hyperflare_diffusion_recipes.recipes.acestep_v15.bootstrap import (
    PreparationConfig,
    declare_acestep_weights,
    extract_acestep_tokenizer_metadata,
    is_acestep_quantized_linear_name,
    load_acestep_transformer_streaming,
    prepare_from_modules,
)
from hyperflare_diffusion_recipes.recipes.acestep_v15.model import (
    TARGET_AMPLITUDE,
    AceStepDecoder,
    AceStepDenoiser,
    AceStepEncodeStage,
    acestep_shifted_sigma_pair_on_device,
    acestep_shifted_timesteps,
)
from hyperflare_diffusion_recipes.recipes.acestep_v15.recipe import (
    ACESTEP_CHAT_TEMPLATE,
    DEFAULT_SHIFT,
    SAMPLE_RATE,
    AceStepParameters,
    build_acestep_chat_template,
    estimate_acestep_state_row_bytes,
)

_HUB_CACHE = Path(os.environ.get("HF_HUB_CACHE") or (Path.home() / ".cache" / "huggingface" / "hub"))
_CACHED_SNAPSHOT = (
    _HUB_CACHE
    / "models--ACE-Music--acestep-v15-xl-turbo-diffusers"
    / "snapshots"
    / "200ba991ae448051e14b0183157e35c2d27c9fb0"
)

_SYNTH_ENDOFTEXT_ID = 240
_SYNTH_IM_START_ID = 241
_SYNTH_IM_END_ID = 242


def _build_synthetic_tokenizer_dir(root: Path, *, with_post_processor: bool = True) -> Path:
    """Create a fast offline Qwen3-style tokenizer with `<|im_end|>` and `<|endoftext|>`."""
    root.mkdir(parents=True, exist_ok=True)
    vocab: dict[str, int] = {"<unk>": 0}
    words = [
        "#", "Instruction", "Fill", "the", "audio", "semantic", "mask", "based",
        "on", "given", "conditions:", "Caption", "Metas", "-", "bpm:", "N/A",
        "timesignature:", "keyscale:", "duration:", "2", "4", "30", "seconds",
        "Languages", "en", "Lyric", "[Verse]", "[Chorus]", "Neon", "lights",
        "upbeat", "synthwave", "track", "ambient", "piano", "solo", "\n", " ",
    ]
    next_id = 1
    for word in words:
        if word not in vocab:
            vocab[word] = next_id
            next_id += 1
    for idx in range(next_id, 240):
        vocab[f"tok_{idx}"] = idx
    vocab["<|endoftext|>"] = _SYNTH_ENDOFTEXT_ID
    vocab["<|im_start|>"] = _SYNTH_IM_START_ID
    vocab["<|im_end|>"] = _SYNTH_IM_END_ID
    for idx in range(243, 256):
        vocab[f"extra_{idx}"] = idx

    tok = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Split(pattern=r"\n|\s+", behavior="isolated")
    tok.add_special_tokens(["<|endoftext|>", "<|im_start|>", "<|im_end|>"])
    if with_post_processor:
        tok.post_processor = processors.TemplateProcessing(
            single="$A <|endoftext|>",
            pair="$A $B <|endoftext|>",
            special_tokens=[("<|endoftext|>", _SYNTH_ENDOFTEXT_ID)],
        )
    tok.save(str(root / "tokenizer.json"))

    (root / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "clean_up_tokenization_spaces": False,
                "eos_token": "<|im_end|>",
                "pad_token": "<|endoftext|>",
                "additional_special_tokens": ["<|im_start|>", "<|im_end|>"],
            }
        ),
        encoding="utf-8",
    )
    return root


def _build_synthetic_acestep_modules(
    *,
    dtype: torch.dtype = torch.float32,
    seed: int = 19,
) -> tuple[Qwen3Model, AceStepConditionEncoder, AceStepTransformer1DModel, AutoencoderOobleck]:
    """Build tiny synthetic ACE-Step modules with 128-aligned DiT linear widths (for BF16 & MXFP8)."""
    torch.manual_seed(seed)
    text_encoder = Qwen3Model(
        Qwen3Config(
            vocab_size=256,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            rms_norm_eps=1e-6,
            rope_theta=1000000.0,
        )
    ).to(dtype=dtype).eval()

    condition_encoder = AceStepConditionEncoder(
        hidden_size=128,
        intermediate_size=256,
        text_hidden_dim=64,
        timbre_hidden_dim=8,
        num_lyric_encoder_hidden_layers=2,
        num_timbre_encoder_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        sliding_window=8,
    ).to(dtype=dtype).eval()

    with torch.no_grad():
        # Populate non-zero silence_latent so timbre and context latents exercise real values.
        condition_encoder.silence_latent.normal_(mean=0.0, std=0.25)

    transformer = AceStepTransformer1DModel(
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        in_channels=24,  # 8 (src_latents) + 8 (chunk_mask) + 8 (noisy latents).
        audio_acoustic_hidden_dim=8,
        patch_size=2,
        sliding_window=8,
        encoder_hidden_size=128,
        is_turbo=True,
        model_version="turbo",
    ).to(dtype=dtype).eval()

    with torch.no_grad():
        # Non-zero condition_embedder bias ensures cross-attention padding mask is exercised.
        transformer.condition_embedder.bias.uniform_(-1.5, 1.5)

    # downsampling_ratios [4, 6, 8, 10] has product 1,920 -> 48,000 / 1,920 = 25 Hz latent rate.
    with torch.backends.mkldnn.flags(enabled=False):
        vae = AutoencoderOobleck(
            encoder_hidden_size=16,
            downsampling_ratios=[4, 6, 8, 10],
            channel_multiples=[1, 1, 2, 2],
            decoder_channels=8,
            decoder_input_channels=8,
            audio_channels=2,
            sampling_rate=SAMPLE_RATE,
        ).to(dtype=dtype).eval()

    return text_encoder, condition_encoder, transformer, vae


def test_acestep_recipe_offline_import_and_parameter_validation():
    script = (
        "import sys\n"
        "from hyperflare_diffusion_recipes.recipes.acestep_v15 import RECIPE, AceStepParameters, parse_durations\n"
        "assert RECIPE.name == 'acestep_v15'\n"
        "assert parse_durations('30') == (30,)\n"
        "assert parse_durations('4,30,120,30') == (4, 30, 120)\n"
        "forbidden = {'torch', 'diffusers', 'transformers', 'triton', 'b12x'}\n"
        "assert not forbidden.intersection(sys.modules)\n"
    )
    proc = subprocess.run([sys.executable, "-c", script], check=False, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr

    resolved = resolve("acestep-v15-xl-turbo")
    ctx = ParameterContext(recipe=resolved.recipe, checkpoint=resolved.checkpoint, world_size=1)

    valid = AceStepParameters(durations="10,30,60", steps=12, max_text_tokens=512, quantization="mxfp8")
    valid.validate(ctx)
    assert valid.parsed_durations() == (10, 30, 60)

    # Verify MXFP8 weight budget adjustment and dynamic state-row sizing.
    bf16_bytes = resolved.recipe.weights_bytes(resolved.checkpoint, 1, AceStepParameters(quantization="bf16"))
    mxfp8_bytes = resolved.recipe.weights_bytes(resolved.checkpoint, 1, valid)
    assert mxfp8_bytes < bf16_bytes

    adjusted_costs = valid.adjust_rank_costs(RankCosts(state_row_bytes=1024), ctx)
    assert adjusted_costs.state_row_bytes == estimate_acestep_state_row_bytes(
        max_duration_s=60, max_text_tokens=512
    )

    for bad_durations, err_match in [
        ("", "non-empty"),
        ("15", "divisible by 2"),
        ("0", "outside supported bounds"),
        ("122", "outside supported bounds"),
        ("abc", "invalid duration"),
        ("10,,20", "empty entry"),
    ]:
        with pytest.raises(UsageError, match=err_match):
            AceStepParameters(durations=bad_durations).validate(ctx)

    for bad_steps in (0, 33):
        with pytest.raises(UsageError, match="steps"):
            AceStepParameters(steps=bad_steps).validate(ctx)

    with pytest.raises(UsageError, match="quantization"):
        AceStepParameters(quantization="fp4").validate(ctx)


def test_acestep_chat_template_formats_plain_and_lyrics_delimiters(tmp_path):
    env = Environment()
    template = env.from_string(ACESTEP_CHAT_TEMPLATE)
    dummy_pipe = object.__new__(AceStepPipeline)

    cases = [
        ("upbeat synthwave track", "upbeat synthwave track", ""),
        ("upbeat synthwave track\n[Lyrics]\n[Verse]\nNeon lights", "upbeat synthwave track", "[Verse]\nNeon lights"),
        ("ambient piano solo\n# Lyric\n[Chorus]\nNeon", "ambient piano solo", "[Chorus]\nNeon"),
        ("ambient piano solo\nLyrics:\n[Verse]\nlights", "ambient piano solo", "[Verse]\nlights"),
        ("[Lyrics]\n[Verse]\nNeon lights", "", "[Verse]\nNeon lights"),
    ]
    for user_input, expected_caption, expected_lyrics in cases:
        rendered = template.render(
            messages=[{"role": "user", "content": user_input}],
            add_generation_prompt=True,
        )
        ref_text, ref_lyrics = dummy_pipe._format_prompt(
            prompt=expected_caption,
            lyrics=expected_lyrics,
            vocal_language="en",
            audio_duration=30.0,
        )
        assert rendered == ref_text + "<|im_end|>" + ref_lyrics

    # Verify token-level split parity on synthetic Qwen3-style tokenizer (with TemplateProcessing)
    # and on the cached real Qwen3-Embedding-0.6B tokenizer when present locally.
    tok_dirs = [_build_synthetic_tokenizer_dir(tmp_path / "tok", with_post_processor=True)]
    if (_CACHED_SNAPSHOT / "tokenizer" / "tokenizer.json").is_file():
        tok_dirs.append(_CACHED_SNAPSHOT / "tokenizer")

    for tok_dir in tok_dirs:
        raw_tok = Tokenizer.from_file(str(tok_dir / "tokenizer.json"))
        hf_tok = PreTrainedTokenizerFast(
            tokenizer_file=str(tok_dir / "tokenizer.json"),
            eos_token="<|im_end|>",
            pad_token="<|endoftext|>",
            clean_up_tokenization_spaces=False,
        )
        sep_id, post_eos, empty_lyric = extract_acestep_tokenizer_metadata(tok_dir)
        qwen, cond, _, _ = _build_synthetic_acestep_modules()
        stage = AceStepEncodeStage(
            qwen,
            cond,
            sep_token_id=sep_id,
            max_cond_tokens=256,
            post_eos_token_ids=post_eos,
            empty_lyric_token_ids=empty_lyric,
            timbre_fix_frames=16,
        ).eval()

        for user_input, expected_caption, expected_lyrics in cases:
            rendered = template.render(
                messages=[{"role": "user", "content": user_input}],
                add_generation_prompt=True,
            )
            encoded_ids = raw_tok.encode(rendered, add_special_tokens=False).ids
            bucket = 192
            padded = torch.zeros((bucket,), dtype=torch.int64)
            padded[: len(encoded_ids)] = torch.tensor(encoded_ids, dtype=torch.int64)
            q_len = torch.tensor([len(encoded_ids)], dtype=torch.int32)

            text_ids, text_mask, lyric_ids, lyric_mask = stage.split_prompt_and_lyric_tokens(padded, q_len)
            actual_text = text_ids[0, text_mask[0]].tolist()
            actual_lyric = lyric_ids[0, lyric_mask[0]].tolist()

            ref_text, ref_lyrics = dummy_pipe._format_prompt(
                prompt=expected_caption,
                lyrics=expected_lyrics,
                vocal_language="en",
                audio_duration=30.0,
            )
            assert actual_text == hf_tok(ref_text).input_ids
            assert actual_lyric == hf_tok(ref_lyrics).input_ids


@pytest.mark.parametrize("num_steps", [1, 4, 8, 16, 32])
@pytest.mark.parametrize("shift", [1.0, 2.0, 3.0, 6.5, 10.0])
def test_acestep_shifted_schedule_matches_diffusers_pipeline(num_steps: int, shift: float):
    dummy_pipe = object.__new__(AceStepPipeline)
    ref_t = dummy_pipe._get_timestep_schedule(
        num_inference_steps=num_steps,
        shift=shift,
        dtype=torch.float32,
    )
    sched = FlowMatchEulerDiscreteScheduler(num_train_timesteps=1, shift=1.0)
    sched.set_timesteps(sigmas=ref_t.tolist())

    sigmas, timesteps = acestep_shifted_timesteps(num_steps, shift=shift)
    assert torch.allclose(timesteps, sched.timesteps, atol=1e-6, rtol=0.0)
    assert torch.allclose(sigmas, sched.sigmas, atol=1e-6, rtol=0.0)

    total_t = torch.tensor([num_steps], dtype=torch.int32)
    shift_t = torch.tensor([shift], dtype=torch.float32)
    for step_idx in range(num_steps):
        s_curr, s_next = acestep_shifted_sigma_pair_on_device(
            torch.tensor([step_idx], dtype=torch.int32),
            total_t,
            shift_t,
        )
        assert torch.allclose(s_curr, sched.sigmas[step_idx : step_idx + 1], atol=1e-6, rtol=0.0)
        assert torch.allclose(s_next, sched.sigmas[step_idx + 1 : step_idx + 2], atol=1e-6, rtol=0.0)


@pytest.mark.parametrize(
    ("style_prompt", "lyrics", "user_input", "scale_vae_out"),
    [
        ("upbeat synthwave track", "", "upbeat synthwave track", 0.25),
        (
            "upbeat synthwave track",
            "[Verse]\nNeon lights",
            "upbeat synthwave track\n[Lyrics]\n[Verse]\nNeon lights",
            4.0,  # Forces raw VAE waveform peak > 1.0 to exercise anti-clip normalization!
        ),
    ],
)
def test_acestep_stages_match_eager_diffusers_pipeline_on_cpu(
    tmp_path,
    style_prompt: str,
    lyrics: str,
    user_input: str,
    scale_vae_out: float,
):
    tok_dir = _build_synthetic_tokenizer_dir(tmp_path / "tok", with_post_processor=True)
    raw_tok = Tokenizer.from_file(str(tok_dir / "tokenizer.json"))
    hf_tok = PreTrainedTokenizerFast(
        tokenizer_file=str(tok_dir / "tokenizer.json"),
        eos_token="<|im_end|>",
        pad_token="<|endoftext|>",
        clean_up_tokenization_spaces=False,
    )

    duration_s = 2
    steps = 4
    shift = 3.0
    latent_frames = duration_s * 25  # 50 frames.

    with torch.backends.mkldnn.flags(enabled=False), torch.no_grad():
        qwen, cond, dit, vae = _build_synthetic_acestep_modules(dtype=torch.float32, seed=31)
        # Scale final decoder conv weight to test both peak <= 1.0 and peak > 1.0 anti-clip regimes.
        vae.decoder.conv2.weight_g.mul_(scale_vae_out)

        initial_latents = philox_normal((1, latent_frames, 8), seed=101, dtype=torch.float32)

        # 1. Run upstream eager AceStepPipeline BEFORE folding weight_norm / dropping vae.encoder.
        scheduler = FlowMatchEulerDiscreteScheduler(num_train_timesteps=1, shift=1.0)
        pipe = AceStepPipeline(
            vae=vae,
            text_encoder=qwen,
            tokenizer=hf_tok,
            transformer=dit,
            condition_encoder=cond,
            scheduler=scheduler,
        )
        # Restrict timbre silence frames on both paths to keep CPU test fast while exercising exact parity.
        cond.silence_latent = cond.silence_latent[:, :64, :].contiguous()
        ref_audio = pipe(
            prompt=style_prompt,
            lyrics=lyrics,
            audio_duration=float(duration_s),
            num_inference_steps=steps,
            shift=shift,
            latents=initial_latents.clone(),
            output_type="pt",
        ).audios

        # 2. Run our zero-sync Encode -> Denoise -> Decode modules over templated prompt tokens.
        sep_id, post_eos, empty_lyric = extract_acestep_tokenizer_metadata(tok_dir, vocab_size=256)
        max_cond_tokens = 160
        encode_stage = AceStepEncodeStage(
            qwen,
            cond,
            sep_token_id=sep_id,
            max_cond_tokens=max_cond_tokens,
            post_eos_token_ids=post_eos,
            empty_lyric_token_ids=empty_lyric,
            timbre_fix_frames=64,
        ).eval()
        denoiser = AceStepDenoiser(
            dit,
            cond,
            latent_frames=latent_frames,
            max_cond_tokens=max_cond_tokens,
        ).eval()
        decoder = AceStepDecoder(vae, duration_s=duration_s).eval()
        assert vae.encoder is None

        rendered = Environment().from_string(build_acestep_chat_template(duration_s)).render(
            messages=[{"role": "user", "content": user_input}],
            add_generation_prompt=True,
        )
        token_list = raw_tok.encode(rendered, add_special_tokens=False).ids
        padded_tokens = torch.zeros((128,), dtype=torch.int64)
        padded_tokens[: len(token_list)] = torch.tensor(token_list, dtype=torch.int64)

        cond_embeds, cond_len = encode_stage(padded_tokens, torch.tensor([len(token_list)], dtype=torch.int32))
        latents = initial_latents.clone()
        total_t = torch.tensor([steps], dtype=torch.int32)
        shift_t = torch.tensor([shift], dtype=torch.float32)
        for step_idx in range(steps):
            latents = denoiser(
                latents,
                cond_embeds,
                cond_len.reshape(1),
                torch.tensor([step_idx], dtype=torch.int32),
                total_t,
                shift_t,
            )
        actual_audio = decoder(latents)

    assert actual_audio.shape == (1, 2, duration_s * SAMPLE_RATE)
    assert actual_audio.dtype == torch.float32
    assert torch.isfinite(actual_audio).all()
    assert torch.allclose(actual_audio.abs().amax(), torch.tensor(TARGET_AMPLITUDE), atol=1e-5, rtol=0.0)
    assert torch.allclose(actual_audio, ref_audio, atol=1e-4, rtol=1e-4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required for graph capture and MXFP8 checks")
@pytest.mark.parametrize("quantization", ["bf16", "mxfp8"])
def test_acestep_cuda_graph_capture_declared_views_and_inactive_isolation(tmp_path, quantization: str):
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    torch.cuda.reset_peak_memory_stats(device)

    tok_dir = _build_synthetic_tokenizer_dir(tmp_path / f"tok_{quantization}", with_post_processor=True)
    raw_tok = Tokenizer.from_file(str(tok_dir / "tokenizer.json"))
    hf_tok = PreTrainedTokenizerFast(
        tokenizer_file=str(tok_dir / "tokenizer.json"),
        eos_token="<|im_end|>",
        pad_token="<|endoftext|>",
        clean_up_tokenization_spaces=False,
    )

    duration_s = 2
    steps = 4
    latent_frames = duration_s * 25  # 50 frames -> 25 patch tokens.
    patch_tokens = latent_frames // 2

    qwen, cond, dit, vae = _build_synthetic_acestep_modules(dtype=torch.bfloat16, seed=47)
    cond.silence_latent = cond.silence_latent[:, :64, :].contiguous()

    # Compute eager GPU AceStepPipeline BF16 reference prior to MXFP8 quantization & VAE folding.
    ref_seed = 777
    initial_latents = philox_normal(
        (1, latent_frames, 8), seed=ref_seed, dtype=torch.float32, device=device
    ).to(torch.bfloat16)

    if quantization == "bf16":
        qwen_ref, cond_ref, dit_ref, vae_ref = _build_synthetic_acestep_modules(dtype=torch.bfloat16, seed=47)
        cond_ref.silence_latent = cond_ref.silence_latent[:, :64, :].contiguous()
        pipe_ref = AceStepPipeline(
            vae=vae_ref.to(device),
            text_encoder=qwen_ref.to(device),
            tokenizer=hf_tok,
            transformer=dit_ref.to(device),
            condition_encoder=cond_ref.to(device),
            scheduler=FlowMatchEulerDiscreteScheduler(num_train_timesteps=1, shift=1.0),
        )
        with torch.no_grad():
            eager_audio = pipe_ref(
                prompt="upbeat synthwave track",
                lyrics="[Verse]\nNeon lights",
                audio_duration=float(duration_s),
                num_inference_steps=steps,
                shift=DEFAULT_SHIFT,
                latents=initial_latents.clone(),
                output_type="pt",
            ).audios.clone()
        del pipe_ref, qwen_ref, cond_ref, dit_ref, vae_ref

    params = AceStepParameters(
        max_concurrency=2,
        max_concurrency_limit=4,
        prefill_chunk=128,
        durations=str(duration_s),
        steps=steps,
        max_text_tokens=128,
        quantization=quantization,
    )
    config = PreparationConfig(
        parameters=params,
        device=0,
        dtype=torch.bfloat16,
        retain_graphs=True,
    )

    prepared = prepare_from_modules(
        text_encoder=qwen,
        condition_encoder=cond,
        transformer=dit,
        vae=vae,
        tokenizer_dir=tok_dir,
        config=config,
        text_buckets=(64, 128),
        timbre_fix_frames=64,
    )

    # 1. Verify native Helios server_config + ModelContract + AUDIO_PCM_F32 output validation.
    model_index = pb.ModelIndex()
    core_proto.serving(model_index, prepared.server_config)
    assert model_index.HasField("contract")
    assert model_index.HasField("frontend")
    assert list(model_index.contract.served_names) == ["ACE-Step-v1.5-XL-Turbo"]
    assert set(prepared.server_config["assets"]) == {"tokenizer", "chat_template"}
    mc = prepared.server_config["model_contract"]
    assert mc["core_parameters"] == [
        {"name": "shift", "default_value": 3.0, "range": {"min": 1.0, "max": 10.0}}
    ]
    assert mc["iteration_bounds"] == {"default_steps": steps, "min_steps": 1, "max_steps": 32}
    decode_contract = next(g for g in mc["graphs"] if g["graph"] == f"decode_b1_{duration_s}s")
    assert decode_contract["outputs"] == [
        {
            "buffer": f"audio_output_{duration_s}s",
            "kind": pb.AUDIO_PCM_F32,
            "rate_hz": SAMPLE_RATE,
            "default_variant": True,
        }
    ]

    # 2. Verify complete WeightDeclaration (`unavailable == []`, silence_latent included, MXFP8 views covered).
    declaration = declare_acestep_weights(qwen, cond, dit, vae)
    assert vae.encoder is None
    meta = rebuild_weights_metadata(declaration)
    assert meta["unavailable"] == []
    payload = weight_payload_request(declaration)
    assert payload is not None
    views = payload["views"]
    view_names = [v["name"] for v in views]
    view_addrs = [v["address"] for v in views]
    assert len(view_names) == len(set(view_names))
    assert len(view_addrs) == len(set(view_addrs))
    assert "condition_encoder.silence_latent" in view_names
    assert not any("vae.encoder" in n or n.endswith("weight_g") for n in view_names)
    if quantization == "mxfp8":
        assert any(isinstance(m, MXFP8Linear) for m in dit.modules())
        assert any("mxfp8_weight" in n for n in view_names)

    # 3. Verify zero-host-sync execution of every stage forward under sync_debug_mode("error").
    prev_sync_mode = torch.cuda.get_sync_debug_mode()
    torch.cuda.set_sync_debug_mode("error")
    try:
        for fwd in prepared.forwards.values():
            fwd()
        torch.cuda.synchronize(device)
    finally:
        torch.cuda.set_sync_debug_mode(prev_sync_mode)

    # 4. Replay captured CUDA graphs end-to-end: encode -> N x denoise -> decode.
    bufs = prepared.buffers
    bufs["state_pool"].zero_()
    bufs["completion_records"].zero_()
    bufs[f"audio_output_{duration_s}s"].zero_()

    rendered = Environment().from_string(build_acestep_chat_template(duration_s)).render(
        messages=[{"role": "user", "content": "upbeat synthwave track\n[Lyrics]\n[Verse]\nNeon lights"}],
        add_generation_prompt=True,
    )
    prompt_ids = raw_tok.encode(rendered, add_special_tokens=False).ids
    assert len(prompt_ids) <= 128

    slot = 1
    state_row = 2
    generation = 99
    bufs["frame_index"].fill_(0)
    bufs["submission_sequence"].fill_(10)
    bufs["live_rows"].fill_(1)
    bufs["row_slot_ids"].fill_(-1)
    bufs["row_slot_ids"][0] = slot
    bufs["row_generations"].fill_(0)
    bufs["row_generations"][0] = generation
    bufs["request_state_rows"].fill_(0)
    bufs["request_state_rows"][slot, 0] = state_row
    bufs["sampling_seed"].fill_(0)
    bufs["sampling_seed"][0] = ref_seed
    bufs["diffusion_step_count"].fill_(steps)
    bufs["shift"].fill_(DEFAULT_SHIFT)
    bufs["token_ids"].zero_()
    bufs["token_ids"][: len(prompt_ids)] = torch.tensor(prompt_ids, dtype=torch.int32, device=device)
    bufs["query_lengths"].fill_(0)
    bufs["query_lengths"][0] = len(prompt_ids)

    prepared.graphs["encode_b1_t128"].replay()
    torch.cuda.synchronize(device)
    rec_enc = bufs["completion_records"][0, slot].cpu().tolist()
    assert rec_enc[0] == generation
    assert rec_enc[2] == len(prompt_ids)
    assert rec_enc[5] == STATUS_RUNNING
    assert bufs["completion_records"][0, 0, 5].item() == STATUS_INACTIVE

    for step_idx in range(steps):
        bufs["submission_sequence"].fill_(11 + step_idx)
        bufs["diffusion_step_index"].fill_(step_idx)
        prepared.graphs[f"denoise_b1_p{patch_tokens}"].replay()
    torch.cuda.synchronize(device)
    rec_den = bufs["completion_records"][0, slot].cpu().tolist()
    assert rec_den[2] == steps
    assert rec_den[3] == steps
    assert rec_den[5] == STATUS_RUNNING

    bufs["submission_sequence"].fill_(20)
    prepared.graphs[f"decode_b1_{duration_s}s"].replay()
    torch.cuda.synchronize(device)
    rec_dec = bufs["completion_records"][0, slot].cpu().tolist()
    assert rec_dec[0] == generation
    assert rec_dec[2] == steps
    assert rec_dec[3] == steps
    assert rec_dec[5] == STATUS_FINISHED

    pcm_shift3 = bufs[f"audio_output_{duration_s}s"].clone()
    assert pcm_shift3.shape == (1, 2, duration_s * SAMPLE_RATE)
    assert pcm_shift3.dtype == torch.float32
    assert torch.isfinite(pcm_shift3).all()
    assert torch.allclose(pcm_shift3.abs().amax(), torch.tensor(TARGET_AMPLITUDE, device=device), atol=1e-5, rtol=0.0)

    if quantization == "bf16":
        assert torch.allclose(pcm_shift3, eager_audio, atol=2e-2, rtol=2e-2)

    # Verify runtime `shift` core_parameter alters denoising trajectory without graph recapture.
    bufs["shift"].fill_(7.5)
    for step_idx in range(steps):
        bufs["diffusion_step_index"].fill_(step_idx)
        prepared.graphs[f"denoise_b1_p{patch_tokens}"].replay()
    prepared.graphs[f"decode_b1_{duration_s}s"].replay()
    torch.cuda.synchronize(device)
    pcm_shift7 = bufs[f"audio_output_{duration_s}s"].clone()
    assert torch.isfinite(pcm_shift7).all()
    assert not torch.allclose(pcm_shift3, pcm_shift7, atol=1e-5, rtol=0.0)

    # 5. Verify STATUS_INACTIVE isolation: live_rows == 0 must perform zero state/output mutation.
    saved_state_pool = bufs["state_pool"].clone()
    saved_audio_out = bufs[f"audio_output_{duration_s}s"].clone()
    bufs["frame_index"].fill_(1)
    bufs["submission_sequence"].fill_(99)
    bufs["live_rows"].fill_(0)
    # Poison staging inputs (including total_steps=0 and shift=0.0) to confirm inactive safety.
    bufs["diffusion_step_count"].zero_()
    bufs["shift"].zero_()
    bufs["sampling_seed"].fill_(123456)
    bufs["token_ids"].fill_(7)

    for g_name in ("encode_b1_t64", f"denoise_b1_p{patch_tokens}", f"decode_b1_{duration_s}s"):
        prepared.graphs[g_name].replay()
        torch.cuda.synchronize(device)
        assert torch.equal(bufs["state_pool"], saved_state_pool), f"inactive {g_name} mutated state_pool"
        assert torch.equal(
            bufs[f"audio_output_{duration_s}s"], saved_audio_out
        ), f"inactive {g_name} mutated audio_output"
        assert (bufs["completion_records"][1, :, 5] == STATUS_INACTIVE).all()

    peak_mem_bytes = torch.cuda.max_memory_allocated(device)
    assert peak_mem_bytes < 3 * (1 << 30), f"synthetic GPU test memory {peak_mem_bytes:,} B exceeded 3 GiB limit"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required for streaming MXFP8 loader check")
def test_acestep_streaming_transformer_loader_bf16_and_mxfp8(tmp_path):
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    torch.cuda.reset_peak_memory_stats(device)

    _, _, ref_dit, _ = _build_synthetic_acestep_modules(dtype=torch.bfloat16, seed=83)
    tx_dir = tmp_path / "transformer"
    tx_dir.mkdir()
    (tx_dir / "config.json").write_text(json.dumps(dict(ref_dit.config)), encoding="utf-8")

    state = {k: v.detach().cpu().contiguous() for k, v in ref_dit.state_dict().items()}
    keys = sorted(state.keys())
    mid = len(keys) // 2
    s1 = "diffusion_pytorch_model-00001-of-00002.safetensors"
    s2 = "diffusion_pytorch_model-00002-of-00002.safetensors"
    save_file({k: state[k] for k in keys[:mid]}, str(tx_dir / s1))
    save_file({k: state[k] for k in keys[mid:]}, str(tx_dir / s2))
    weight_map = {k: (s1 if idx < mid else s2) for idx, k in enumerate(keys)}
    (tx_dir / "diffusion_pytorch_model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": 0}, "weight_map": weight_map}),
        encoding="utf-8",
    )

    bf16_dit = load_acestep_transformer_streaming(
        tx_dir, device=device, dtype=torch.bfloat16, quantization="bf16"
    )
    assert not any(p.is_meta for p in bf16_dit.parameters())
    assert not any(isinstance(m, MXFP8Linear) for m in bf16_dit.modules())

    ws_pool = MXFP8WorkspacePool(device, initial_bytes=4 << 20)
    mxfp8_dit = load_acestep_transformer_streaming(
        tx_dir,
        device=device,
        dtype=torch.bfloat16,
        quantization="mxfp8",
        workspace_pool=ws_pool,
    )
    mxfp8_names = [name for name, mod in mxfp8_dit.named_modules() if isinstance(mod, MXFP8Linear)]
    # 2 layers x (4 self_attn + 4 cross_attn + 3 mlp) = 22 MXFP8Linear modules.
    assert len(mxfp8_names) == 22
    assert all(is_acestep_quantized_linear_name(name) for name in mxfp8_names)
    assert isinstance(mxfp8_dit.condition_embedder, torch.nn.Linear)
    assert not any(p.is_meta for p in mxfp8_dit.parameters())
    assert torch.cuda.max_memory_allocated(device) < 3 * (1 << 30)
