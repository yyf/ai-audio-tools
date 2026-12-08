#!/usr/bin/env python3
"""Smoke tests for domain-first ToC categorization."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from scout import (  # noqa: E402
    AUDIO_INDUSTRY_CONFERENCE_TOPICS,
    COMMERCIAL_OK_SECTION,
    CONDITIONING_ADAPTERS_SECTION,
    CONDITIONING_SIGNALS_SECTION,
    CONFERENCE_TOPICS_SOURCE,
    KEEP_THRESHOLD,
    LATENCY_NON_REALTIME_SECTION,
    LATENCY_REALTIME_SECTION,
    LOCAL_SECTION,
    LORA_SECTION,
    MAX_PER_SECTION,
    MIN_CATEGORY_SCORE,
    MIN_COMMERCIAL_OK_PR_SLOTS,
    MIN_CONDITIONING_PR_SLOTS,
    MIN_LATENCY_PR_SLOTS,
    MIN_LOCAL_PR_SLOTS,
    MIN_LORA_PR_SLOTS,
    MIN_MODEL_PR_SLOTS,
    MIN_MODEL_TYPE_PR_SLOTS,
    MIN_PIPELINE_PR_SLOTS,
    MODEL_TYPE_SECTIONS,
    PIPELINES_SECTION,
    Candidate,
    RunStats,
    build_pr_body,
    categorize,
    classify_model_arch,
    format_license_annotation,
    infer_accel_label,
    infer_local_hw,
    license_tier,
    negative_hit,
    select_for_pr,
    should_route_commercial_ok,
    should_route_conditioning,
    should_route_latency,
    should_route_local,
    should_route_lora,
    should_route_model_type,
    should_route_pipeline,
    star_velocity,
)

CASES: list[tuple[str, str, list[str], tuple[str, str]]] = [
    # Speech
    (
        "openai/whisper",
        "Robust speech recognition via large-scale weak supervision",
        ["asr", "speech-to-text"],
        ("Speech", "Recognition"),
    ),
    (
        "coqui-ai/TTS",
        "a deep learning toolkit for Text-to-Speech",
        ["tts", "text-to-speech"],
        ("Speech", "Synthesis"),
    ),
    (
        "myshell-ai/OpenVoice",
        "Instant voice cloning by MyShell",
        ["voice-cloning", "tts"],
        ("Speech", "Synthesis"),
    ),
    (
        "pipecat-ai/pipecat",
        "Open Source framework for voice and multimodal conversational AI",
        ["voice-agent", "realtime"],
        ("Speech", "Production"),
    ),
    (
        "facebookresearch/encodec",
        "State-of-the-art deep learning based audio codec",
        ["codec", "audio"],
        ("Speech", "Production"),
    ),
    (
        "lgy1027/matrix-live-diarizer",
        "Local-first meeting transcription with live captions and diarization",
        ["transcription", "diarization"],
        ("Speech", "Recognition"),
    ),
    # Music
    (
        "facebookresearch/audiocraft",
        "PyTorch library for audio generation research including MusicGen",
        ["musicgen", "audio-generation"],
        ("Music", "Generation"),
    ),
    (
        "deezer/spleeter",
        "Deezer source separation library including pretrained models",
        ["source-separation"],
        ("Music", "Production"),
    ),
    (
        "librosa/librosa",
        "Python library for audio and music analysis",
        ["mir", "audio-analysis"],
        ("Music", "Analysis"),
    ),
    (
        "spotify/basic-pitch",
        "A lightweight yet powerful audio-to-MIDI converter",
        ["mir", "midi"],
        ("Music", "Analysis"),
    ),
    (
        "riffusion/riffusion",
        "Stable diffusion for real-time music generation",
        ["music-generation"],
        ("Music", "Generation"),
    ),
    # Audio
    (
        "wavmark/wavmark",
        "AI-based Audio Watermarking Tool",
        ["watermark", "security"],
        ("Audio", "Security"),
    ),
    (
        "midas-research/audino",
        "Open source audio annotation tool for humans",
        ["annotation"],
        ("Audio", "Annotation"),
    ),
    (
        "laion-ai/clap",
        "Contrastive Language-Audio Pretraining audio foundation model",
        ["audio-llm", "clap"],
        ("Audio", "Model"),
    ),
    (
        "NVIDIA/audio-flamingo",
        "Audio Flamingo 2: An Audio-Language Model with Long-Audio Understanding",
        ["audio-language-model"],
        ("Audio", "Model"),
    ),
    (
        "multimodal-art-projection/YuE",
        "Open Full-song Music Generation Foundation Model",
        ["music-generation", "foundation-model"],
        ("Music", "Model"),
    ),
    (
        "someone/speech-foundation",
        "A pretrained speech foundation model for multilingual understanding",
        ["speech", "foundation-model"],
        ("Speech", "Model"),
    ),
    (
        "kunitoki/yup",
        "The modern framework optimized for realtime audio and GPU-native creative software",
        ["audio", "framework"],
        ("Audio", "Framework"),
    ),
    (
        "hearbenchmark/hear-eval-kit",
        "Holistic Evaluation of Audio Representations benchmark leaderboard",
        ["benchmark", "evaluation"],
        ("Audio", "Benchmark"),
    ),
    (
        "Stability-AI/stable-audio-tools",
        "Generative models for conditional audio generation",
        ["audio-generation"],
        ("Music", "Generation"),
    ),
    (
        "csun22/Synthetic-Voice-Detection-Vocoder-Artifacts",
        "AI-Synthesized Voice Detection Using Neural Vocoder Artifacts",
        ["deepfake", "forensic"],
        ("Audio", "Security"),
    ),
    (
        "suno-ai/bark",
        "Bark is Suno's open-source text-to-speech model",
        ["tts"],
        ("Speech", "Synthesis"),
    ),
]

# Should NOT clear the ToC bar (general / off-topic).
WEAK: list[tuple[str, str, list[str]]] = [
    (
        "mastra-ai/mastra",
        "Mastra is the modern TypeScript framework for AI-powered applications",
        ["typescript", "agents"],
    ),
    (
        "unslothai/unsloth",
        "Local UI to run and train LLMs and diffusion models",
        ["llm", "training"],
    ),
    (
        "off-grid-ai/OGAM",
        "Chat, see, speak, and generate images — GGUF LLMs, vision, Stable Diffusion",
        ["llm", "offline"],
    ),
]

# Hard-reject via NEGATIVE_KEYWORDS even if audio-adjacent wording appears.
NEGATIVE_CASES: list[tuple[str, str, list[str], str]] = [
    (
        "someone/cool-discord-music",
        "A Discord bot for playing music and TTS clips",
        ["discord", "bot"],
        "discord bot",
    ),
    (
        "someone/homelab-audio",
        "My homelab media stack with Whisper and TTS",
        ["homelab"],
        "homelab",
    ),
    (
        "strawberrymusicplayer/strawberry",
        "Strawberry Music Player",
        ["music", "player"],
        "music player",
    ),
    (
        "mholzi/beatify",
        "Music quiz party game for Home Assistant",
        ["homeassistant"],
        "party game",
    ),
]


def _fake_candidate(
    name: str,
    category: tuple[str, str],
    cat_score: int,
    conf: int,
    *,
    license_spdx: str | None = None,
    license_tier_name: str = "skip",
    stars: int = 50,
    forks: int = 0,
    created_days_ago: int = 100,
) -> Candidate:
    from datetime import datetime, timedelta, timezone

    now = datetime.now(timezone.utc)
    return Candidate(
        full_name=name,
        html_url=f"https://github.com/{name}",
        description="x" * 20,
        stars=stars,
        pushed_at=now,
        category=category,
        category_score=cat_score,
        confidence=conf,
        rationale="test",
        license_spdx=license_spdx,
        license_tier=license_tier_name,
        forks=forks,
        created_at=now - timedelta(days=created_days_ago),
    )


def main() -> int:
    failed = 0
    for full_name, desc, topics, expected in CASES:
        got, score = categorize(full_name, desc, topics)
        ok = got == expected and score >= MIN_CATEGORY_SCORE
        status = "OK" if ok else "FAIL"
        if not ok:
            failed += 1
        print(f"{status}: {full_name} -> {got[0]} > {got[1]} (score={score}) expected {expected[0]} > {expected[1]}")

    for full_name, desc, topics in WEAK:
        got, score = categorize(full_name, desc, topics)
        ok = score < MIN_CATEGORY_SCORE
        status = "OK" if ok else "FAIL"
        if not ok:
            failed += 1
        print(f"{status}: weak {full_name} -> {got[0]} > {got[1]} (score={score}) expect < {MIN_CATEGORY_SCORE}")

    for full_name, desc, topics, expect_phrase in NEGATIVE_CASES:
        hit = negative_hit(full_name, desc, topics)
        ok = hit == expect_phrase
        status = "OK" if ok else "FAIL"
        if not ok:
            failed += 1
        print(f"{status}: negative {full_name} -> {hit!r} expected {expect_phrase!r}")

    # Section cap: 4 Speech>Synthesis candidates → keep MAX_PER_SECTION.
    stats = RunStats()
    pool = [
        _fake_candidate(f"org/tts-{i}", ("Speech", "Synthesis"), 30 - i, 80 - i)
        for i in range(4)
    ]
    pool.append(_fake_candidate("org/asr-1", ("Speech", "Recognition"), 40, 90))
    selected = select_for_pr(pool, stats)
    synth = [c for c in selected if c.category == ("Speech", "Synthesis")]
    recog = [c for c in selected if c.category == ("Speech", "Recognition")]
    ok_cap = len(synth) == MAX_PER_SECTION and len(recog) == 1
    # Highest ToC scores first within the section.
    ok_order = [c.category_score for c in synth] == sorted(
        (c.category_score for c in synth), reverse=True
    )
    status = "OK" if ok_cap and ok_order else "FAIL"
    if not (ok_cap and ok_order):
        failed += 1
    print(
        f"{status}: section cap synth={len(synth)} recog={len(recog)} "
        f"(max={MAX_PER_SECTION}); keep_band={KEEP_THRESHOLD}"
    )

    # Model focus: reserve slots even when non-model scores higher;
    # prefer more popular (stars) models in the reserved band.
    stats2 = RunStats()
    model_pool = [
        _fake_candidate("org/audio-fm", ("Audio", "Model"), 20, 60, stars=100),
        _fake_candidate("org/music-fm", ("Music", "Model"), 18, 58, stars=500),
        _fake_candidate("org/speech-fm", ("Speech", "Model"), 16, 56, stars=50),
    ]
    hot_pool = [
        _fake_candidate(f"org/hot-asr-{i}", ("Speech", "Recognition"), 50 - i, 90 - i)
        for i in range(8)
    ]
    selected2 = select_for_pr(model_pool + hot_pool, stats2)
    model_count = sum(
        1
        for c in selected2
        if c.category[1] == "Model" and c.category[0] != "Commercial OK"
    )
    ok_models = model_count >= min(MIN_MODEL_PR_SLOTS, len(model_pool))
    ok_first = selected2 and selected2[0].category[1] == "Model"
    # Most-starred model should lead the models band.
    ok_popular = selected2 and selected2[0].full_name == "org/music-fm"
    body = build_pr_body("2026-10-22", RunStats(scanned=1), selected2)
    ok_body = (
        "Latest & popular models (Audio / Music / Speech)" in body
        and "| Stars | Updated |" in body
        and "org/music-fm" in body
        # Models stay in the dedicated section, not duplicated in Keep/Review.
        and body.index("## Latest & popular models")
        < body.index("## Keep")
    )
    # Keep table should not re-list Model category rows.
    keep_section = body.split("## Keep", 1)[-1].split("## Review", 1)[0]
    ok_no_dup = "org/music-fm" not in keep_section and "org/audio-fm" not in keep_section
    status = (
        "OK" if ok_models and ok_first and ok_popular and ok_body and ok_no_dup else "FAIL"
    )
    if not (ok_models and ok_first and ok_popular and ok_body and ok_no_dup):
        failed += 1
    print(
        f"{status}: model focus models={model_count} "
        f"(min={MIN_MODEL_PR_SLOTS}); first={selected2[0].full_name if selected2 else None}"
    )

    # License tiers + Commercial OK routing / reservation.
    license_cases = [
        ("MIT", "friendly"),
        ("Apache-2.0", "friendly"),
        ("BSD-3-Clause", "friendly"),
        ("CC0-1.0", "friendly"),
        ("CC-BY-4.0", "ok_with_care"),
        ("MPL-2.0", "ok_with_care"),
        ("LGPL-3.0", "ok_with_care"),
        ("GPL-3.0", "restricted"),
        ("AGPL-3.0", "restricted"),
        ("CC-BY-NC-4.0", "restricted"),
        ("CC-BY-SA-4.0", "restricted"),
        (None, "restricted"),
    ]
    ok_tiers = True
    for spdx, expect in license_cases:
        got = license_tier(spdx)
        if got != expect:
            ok_tiers = False
            print(f"FAIL: license_tier({spdx!r}) -> {got!r} expected {expect!r}")
    ok_label = format_license_annotation("GPL-3.0", "restricted") == (
        "GPL-3.0 · Restricted"
    ) and format_license_annotation("MIT", "friendly") == ("MIT · Commercial OK")
    if ok_tiers and ok_label:
        print(f"OK: license_tier ({len(license_cases)} cases) + labels")
    else:
        failed += 1
        if not ok_label:
            print("FAIL: format_license_annotation")

    ok_route = (
        should_route_commercial_ok(("Audio", "Model"), [], "friendly")
        and should_route_commercial_ok(("Audio", "Model"), [], "restricted")
        and should_route_commercial_ok(
            ("Speech", "Synthesis"), ["text-to-speech"], "ok_with_care"
        )
        and should_route_commercial_ok(
            ("Music", "Generation"), ["sound-effects", "foley"], "restricted"
        )
        and should_route_commercial_ok(
            ("Audio", "Framework"), ["acoustics", "room-acoustics"], "friendly"
        )
        and should_route_commercial_ok(
            ("Audio", "Framework"), ["spatial-audio", "ambisonics", "aes"], "restricted"
        )
        and should_route_commercial_ok(
            ("Music", "Analysis"), ["ismir", "mir", "dcase"], "friendly"
        )
        and should_route_commercial_ok(
            ("Audio", "Framework"), ["nime", "dafx", "adc"], "friendly"
        )
        and should_route_commercial_ok(
            ("Speech", "Recognition"), ["speech-translation"], "friendly"
        )
        and not should_route_commercial_ok(
            ("Speech", "Recognition"), ["unrelated-topic"], "friendly"
        )
    )
    ok_source = (
        "music-technology-conferences" in CONFERENCE_TOPICS_SOURCE
        and "nime" in AUDIO_INDUSTRY_CONFERENCE_TOPICS
        and "aes" in AUDIO_INDUSTRY_CONFERENCE_TOPICS
        and "ismir" in AUDIO_INDUSTRY_CONFERENCE_TOPICS
    )
    status = "OK" if ok_route and ok_source else "FAIL"
    if not (ok_route and ok_source):
        failed += 1
    print(f"{status}: should_route_commercial_ok (conference-repo topics)")

    stats3 = RunStats()
    commercial_pool = [
        _fake_candidate(
            "org/mit-tts",
            COMMERCIAL_OK_SECTION,
            20,
            70,
            license_spdx="MIT",
            license_tier_name="friendly",
            stars=80,
        ),
        _fake_candidate(
            "org/gpl-sfx",
            COMMERCIAL_OK_SECTION,
            18,
            68,
            license_spdx="GPL-3.0",
            license_tier_name="restricted",
            stars=300,
        ),
        _fake_candidate(
            "org/apache-music",
            COMMERCIAL_OK_SECTION,
            18,
            68,
            license_spdx="Apache-2.0",
            license_tier_name="friendly",
            stars=200,
        ),
    ]
    hot_pool3 = [
        _fake_candidate(f"org/hot-tool-{i}", ("Speech", "Recognition"), 50 - i, 90 - i)
        for i in range(8)
    ]
    selected3 = select_for_pr(commercial_pool + hot_pool3, stats3)
    commercial_count = sum(1 for c in selected3 if c.category == COMMERCIAL_OK_SECTION)
    ok_commercial = commercial_count >= min(
        MIN_COMMERCIAL_OK_PR_SLOTS, len(commercial_pool)
    )
    ok_commercial_first = selected3 and selected3[0].category == COMMERCIAL_OK_SECTION
    # Prefer MIT/Apache over higher-star Restricted when seeding Commercial OK.
    ok_prefers_friendly = selected3 and selected3[0].full_name == "org/apache-music"
    body3 = build_pr_body("2026-11-09", RunStats(scanned=1), selected3)
    ok_commercial_body = (
        "Commercial OK — featured demos" in body3
        and "| License | Tier |" in body3
        and "Restricted" in body3
        and body3.index("## Commercial OK") < body3.index("## Latest & popular models")
    )
    status = (
        "OK"
        if ok_commercial
        and ok_commercial_first
        and ok_prefers_friendly
        and ok_commercial_body
        else "FAIL"
    )
    if not (
        ok_commercial
        and ok_commercial_first
        and ok_prefers_friendly
        and ok_commercial_body
    ):
        failed += 1
    print(
        f"{status}: commercial OK count={commercial_count} "
        f"(min={MIN_COMMERCIAL_OK_PR_SLOTS}); "
        f"first={selected3[0].full_name if selected3 else None}"
    )

    # Pipelines: AI audio pipelines (speech/music/film/gaming/realtime).
    ok_pipe_route = (
        should_route_pipeline(
            "org/voice-agent",
            "Voice agent platform chaining ASR, LLM, and TTS for telephony",
            ["voice-agent", "asr", "tts"],
            ("Speech", "Production"),
        )
        and should_route_pipeline(
            "org/music-studio",
            "End-to-end music creation pipeline with musicgen and stem separation",
            ["music-generation"],
            ("Music", "Production"),
        )
        and should_route_pipeline(
            "org/game-audio",
            "Realtime game audio pipeline for foley and sound design",
            ["game-audio", "foley"],
            ("Audio", "Framework"),
        )
        and not should_route_pipeline(
            "org/plain-whisper",
            "Robust speech recognition via large-scale weak supervision",
            ["asr", "speech-to-text"],
            ("Speech", "Recognition"),
        )
        and not should_route_pipeline(
            "org/audio-fm",
            "An audio language foundation model",
            ["foundation-model"],
            ("Audio", "Model"),
        )
    )
    status = "OK" if ok_pipe_route else "FAIL"
    if not ok_pipe_route:
        failed += 1
    print(f"{status}: should_route_pipeline")

    stats4 = RunStats()
    pipeline_pool = [
        _fake_candidate(
            "org/hot-agent",
            PIPELINES_SECTION,
            22,
            75,
            stars=400,
        ),
        _fake_candidate(
            "org/new-pipeline",
            PIPELINES_SECTION,
            20,
            72,
            stars=60,
        ),
    ]
    pipeline_pool[0].description = (
        "Popular voice agent chaining speech-to-text, llm, and text-to-speech"
    )
    pipeline_pool[1].description = (
        "Music production pipeline with realtime sound design workflows"
    )
    hot_pool4 = [
        _fake_candidate(f"org/hot-asr-{i}", ("Speech", "Recognition"), 50 - i, 90 - i)
        for i in range(8)
    ]
    selected4 = select_for_pr(pipeline_pool + hot_pool4, stats4)
    pipeline_count = sum(1 for c in selected4 if c.category == PIPELINES_SECTION)
    ok_pipe_slots = pipeline_count >= min(MIN_PIPELINE_PR_SLOTS, len(pipeline_pool))
    ok_pipe_first = selected4 and selected4[0].category == PIPELINES_SECTION
    ok_pipe_popular = selected4 and selected4[0].full_name == "org/hot-agent"
    body4 = build_pr_body("2026-11-09", RunStats(scanned=1), selected4)
    ok_pipe_body = (
        "Pipelines — AI audio pipelines" in body4
        and "org/hot-agent" in body4
        and body4.index("## Pipelines") < body4.index("## Latest & popular models")
        and body4.index("## Commercial OK") < body4.index("## Pipelines")
    )
    status = (
        "OK"
        if ok_pipe_slots and ok_pipe_first and ok_pipe_popular and ok_pipe_body
        else "FAIL"
    )
    if not (ok_pipe_slots and ok_pipe_first and ok_pipe_popular and ok_pipe_body):
        failed += 1
    print(
        f"{status}: pipelines count={pipeline_count} "
        f"(min={MIN_PIPELINE_PR_SLOTS}); "
        f"first={selected4[0].full_name if selected4 else None}"
    )

    # LoRA: popular/emerging AI audio adapters.
    ok_lora_route = (
        should_route_lora(
            "org/tts-lora",
            "LoRA adapters for multilingual text-to-speech fine-tuning",
            ["lora", "tts"],
            ("Speech", "Synthesis"),
        )
        and should_route_lora(
            "org/music-peft",
            "PEFT low-rank adaptation for music generation models",
            ["peft", "music-generation"],
            ("Music", "Generation"),
        )
        and not should_route_lora(
            "org/llm-lora",
            "LoRA fine-tunes for general LLM chat",
            ["lora"],
            ("Speech", "Recognition"),
        )
    )
    status = "OK" if ok_lora_route else "FAIL"
    if not ok_lora_route:
        failed += 1
    print(f"{status}: should_route_lora")

    stats5 = RunStats()
    lora_pool = [
        _fake_candidate("org/hot-lora", LORA_SECTION, 20, 70, stars=350),
        _fake_candidate("org/new-lora", LORA_SECTION, 18, 65, stars=40),
    ]
    lora_pool[0].description = "Popular LoRA for speech-to-text ASR adaptation"
    lora_pool[1].description = "Emerging PEFT adapter for singing voice synthesis"
    hot_pool5 = [
        _fake_candidate(f"org/tool-{i}", ("Speech", "Recognition"), 50 - i, 90 - i)
        for i in range(8)
    ]
    selected5 = select_for_pr(lora_pool + hot_pool5, stats5)
    lora_count = sum(1 for c in selected5 if c.category == LORA_SECTION)
    ok_lora_slots = lora_count >= min(MIN_LORA_PR_SLOTS, len(lora_pool))
    ok_lora_first = selected5 and selected5[0].category == LORA_SECTION
    ok_lora_popular = selected5 and selected5[0].full_name == "org/hot-lora"
    body5 = build_pr_body("2026-11-09", RunStats(scanned=1), selected5)
    ok_lora_body = (
        "LoRA — AI audio adapters" in body5
        and "org/hot-lora" in body5
        and body5.index("## LoRA") < body5.index("## Latest & popular models")
        and body5.index("## Pipelines") < body5.index("## LoRA")
    )
    status = (
        "OK"
        if ok_lora_slots and ok_lora_first and ok_lora_popular and ok_lora_body
        else "FAIL"
    )
    if not (ok_lora_slots and ok_lora_first and ok_lora_popular and ok_lora_body):
        failed += 1
    print(
        f"{status}: lora count={lora_count} "
        f"(min={MIN_LORA_PR_SLOTS}); "
        f"first={selected5[0].full_name if selected5 else None}"
    )

    # Local: on-device / macOS / MLX audio-video-multimodal.
    ok_local_route = (
        should_route_local(
            "org/mlx-whisper",
            "Run Whisper on Apple Silicon with MLX for local speech recognition",
            ["mlx", "whisper", "asr"],
            ("Speech", "Recognition"),
        )
        and should_route_local(
            "org/gguf-tts",
            "Quantized GGUF text-to-speech that runs locally on a laptop",
            ["gguf", "tts"],
            ("Speech", "Synthesis"),
        )
        and should_route_local(
            "org/macos-multimodal",
            "On-device multimodal audio-visual model for macOS CoreML",
            ["coreml", "multimodal"],
            ("Audio", "Model"),
        )
        and not should_route_local(
            "org/cloud-asr",
            "Cloud speech recognition API with GPU server farm",
            ["asr"],
            ("Speech", "Recognition"),
        )
        and not should_route_local(
            "org/mlx-llm",
            "MLX chat LLM for Apple Silicon text generation",
            ["mlx"],
            ("Speech", "Recognition"),
        )
    )
    hw = infer_local_hw(
        "org/mlx-whisper",
        "MLX Whisper on Apple Silicon macOS, needs 8GB RAM",
        ["mlx"],
    )
    ok_hw = (
        hw["accel"] == "MLX"
        and "macOS" in hw["os"]
        and hw["ram"] == "8GB+"
    )
    status = "OK" if ok_local_route and ok_hw else "FAIL"
    if not (ok_local_route and ok_hw):
        failed += 1
    print(f"{status}: should_route_local + infer_local_hw")

    stats6 = RunStats()
    local_pool = [
        _fake_candidate("org/hot-mlx", LOCAL_SECTION, 20, 72, stars=280),
        _fake_candidate("org/new-local", LOCAL_SECTION, 18, 66, stars=35),
    ]
    local_pool[0].description = (
        "Popular MLX speech recognition for macOS Apple Silicon"
    )
    local_pool[1].description = (
        "Emerging quantized GGUF music model that runs locally"
    )
    hot_pool6 = [
        _fake_candidate(f"org/tool-{i}", ("Speech", "Recognition"), 50 - i, 90 - i)
        for i in range(8)
    ]
    selected6 = select_for_pr(local_pool + hot_pool6, stats6)
    local_count = sum(1 for c in selected6 if c.category == LOCAL_SECTION)
    ok_local_slots = local_count >= min(MIN_LOCAL_PR_SLOTS, len(local_pool))
    ok_local_first = selected6 and selected6[0].category == LOCAL_SECTION
    ok_local_popular = selected6 and selected6[0].full_name == "org/hot-mlx"
    body6 = build_pr_body("2026-05-02", RunStats(scanned=1), selected6)
    ok_local_body = (
        "Local — on-device / macOS / resource-constrained" in body6
        and "| Accel | OS | Min HW | RAM | Disk |" in body6
        and "org/hot-mlx" in body6
        and body6.index("## Local") < body6.index("## Latest & popular models")
        and body6.index("## LoRA") < body6.index("## Local")
    )
    status = (
        "OK"
        if ok_local_slots and ok_local_first and ok_local_popular and ok_local_body
        else "FAIL"
    )
    if not (
        ok_local_slots and ok_local_first and ok_local_popular and ok_local_body
    ):
        failed += 1
    print(
        f"{status}: local count={local_count} "
        f"(min={MIN_LOCAL_PR_SLOTS}); "
        f"first={selected6[0].full_name if selected6 else None}"
    )

    # Latency: realtime vs non-realtime models (stars → ★/day → forks).
    ok_lat_route = (
        should_route_latency(
            "org/rt-asr",
            "Low-latency realtime streaming speech recognition model",
            ["realtime", "asr"],
            ("Speech", "Recognition"),
        )
        == LATENCY_REALTIME_SECTION
        and should_route_latency(
            "org/batch-music",
            "Foundation model for offline generation of full-song music",
            ["foundation-model", "music-generation"],
            ("Music", "Model"),
        )
        == LATENCY_NON_REALTIME_SECTION
        and should_route_latency(
            "org/plain-tool",
            "Generic audio utilities without latency framing",
            ["audio"],
            ("Audio", "Framework"),
        )
        is None
    )
    ok_vel = abs(star_velocity(100, None) - 0.0) < 1e-9
    from datetime import datetime, timedelta, timezone

    created = datetime.now(timezone.utc) - timedelta(days=50)
    ok_vel = ok_vel and abs(star_velocity(100, created) - 2.0) < 1e-9
    ok_accel = (
        infer_accel_label("org/x", "CUDA NVIDIA GPU required for ASR", [])
        == "CUDA only"
        and infer_accel_label("org/y", "MLX Apple Silicon speech model", ["mlx"])
        == "MLX-compatible"
    )
    status = "OK" if ok_lat_route and ok_vel and ok_accel else "FAIL"
    if not (ok_lat_route and ok_vel and ok_accel):
        failed += 1
    print(f"{status}: should_route_latency + star_velocity + accel")

    stats7 = RunStats()
    latency_pool = [
        _fake_candidate(
            "org/hot-rt",
            LATENCY_REALTIME_SECTION,
            20,
            72,
            stars=500,
            forks=80,
            created_days_ago=200,
        ),
        _fake_candidate(
            "org/new-nrt",
            LATENCY_NON_REALTIME_SECTION,
            18,
            68,
            stars=40,
            forks=5,
            created_days_ago=20,
        ),
    ]
    latency_pool[0].description = (
        "Popular realtime low-latency streaming TTS model for speech"
    )
    latency_pool[1].description = (
        "Emerging foundation model for offline music generation"
    )
    hot_pool7 = [
        _fake_candidate(f"org/tool-{i}", ("Speech", "Recognition"), 50 - i, 90 - i)
        for i in range(8)
    ]
    selected7 = select_for_pr(latency_pool + hot_pool7, stats7)
    latency_count = sum(
        1
        for c in selected7
        if c.category in {LATENCY_REALTIME_SECTION, LATENCY_NON_REALTIME_SECTION}
    )
    ok_lat_slots = latency_count >= min(MIN_LATENCY_PR_SLOTS, len(latency_pool))
    # Prefer seeding both modes; first latency entry should be highest stars.
    ok_lat_modes = {LATENCY_REALTIME_SECTION, LATENCY_NON_REALTIME_SECTION}.issubset(
        {c.category for c in selected7}
    )
    body7 = build_pr_body("2026-05-08", RunStats(scanned=1), selected7)
    ok_lat_body = (
        "Latency — realtime vs non-realtime models" in body7
        and "| Mode | Stars | ★/day | Forks | Accel |" in body7
        and "org/hot-rt" in body7
        and body7.index("## Latency") < body7.index("## Latest & popular models")
        and body7.index("## Local") < body7.index("## Latency")
    )
    status = (
        "OK"
        if ok_lat_slots and ok_lat_modes and ok_lat_body
        else "FAIL"
    )
    if not (ok_lat_slots and ok_lat_modes and ok_lat_body):
        failed += 1
    print(
        f"{status}: latency count={latency_count} "
        f"(min={MIN_LATENCY_PR_SLOTS}); modes={ok_lat_modes}"
    )

    # Conditioning: adapters + signals.
    ok_cond_route = (
        should_route_conditioning(
            "org/audio-controlnet",
            "Audio ControlNet conditioning adapter for controllable music generation",
            ["controlnet", "music"],
            ("Music", "Generation"),
        )
        == CONDITIONING_ADAPTERS_SECTION
        and should_route_conditioning(
            "org/chroma-cond",
            "Chroma conditioning and caption conditioning signals for speech models",
            ["conditioning", "speech"],
            ("Speech", "Synthesis"),
        )
        == CONDITIONING_SIGNALS_SECTION
        and should_route_conditioning(
            "org/plain-asr",
            "Robust speech recognition via large-scale weak supervision",
            ["asr"],
            ("Speech", "Recognition"),
        )
        is None
    )
    status = "OK" if ok_cond_route else "FAIL"
    if not ok_cond_route:
        failed += 1
    print(f"{status}: should_route_conditioning")

    stats8 = RunStats()
    cond_pool = [
        _fake_candidate(
            "org/hot-controlnet",
            CONDITIONING_ADAPTERS_SECTION,
            20,
            72,
            stars=400,
        ),
        _fake_candidate(
            "org/new-chroma",
            CONDITIONING_SIGNALS_SECTION,
            18,
            66,
            stars=45,
        ),
    ]
    cond_pool[0].description = (
        "Popular IP-Adapter style audio ControlNet for music control"
    )
    cond_pool[1].description = (
        "Emerging chroma and structure conditioning for audio models"
    )
    hot_pool8 = [
        _fake_candidate(f"org/tool-{i}", ("Speech", "Recognition"), 50 - i, 90 - i)
        for i in range(8)
    ]
    selected8 = select_for_pr(cond_pool + hot_pool8, stats8)
    cond_count = sum(
        1
        for c in selected8
        if c.category in {CONDITIONING_ADAPTERS_SECTION, CONDITIONING_SIGNALS_SECTION}
    )
    ok_cond_slots = cond_count >= min(MIN_CONDITIONING_PR_SLOTS, len(cond_pool))
    ok_cond_kinds = {
        CONDITIONING_ADAPTERS_SECTION,
        CONDITIONING_SIGNALS_SECTION,
    }.issubset({c.category for c in selected8})
    body8 = build_pr_body("2026-05-08", RunStats(scanned=1), selected8)
    ok_cond_body = (
        "Conditioning — adapters & control signals" in body8
        and "| Kind | Stars |" in body8
        and "org/hot-controlnet" in body8
        and body8.index("## Conditioning") < body8.index("## Latest & popular models")
        and body8.index("## Latency") < body8.index("## Conditioning")
    )
    status = (
        "OK" if ok_cond_slots and ok_cond_kinds and ok_cond_body else "FAIL"
    )
    if not (ok_cond_slots and ok_cond_kinds and ok_cond_body):
        failed += 1
    print(
        f"{status}: conditioning count={cond_count} "
        f"(min={MIN_CONDITIONING_PR_SLOTS}); kinds={ok_cond_kinds}"
    )

    # Model Types: diffusion / AR / flow / …
    arch, arch_score, _ = classify_model_arch(
        "org/audio-diff",
        "Latent diffusion model for text-to-music generation",
        ["diffusion", "music"],
    )
    from scout import MIN_MODEL_TYPE_SCORE

    ok_arch = arch == "Diffusion" and arch_score >= MIN_MODEL_TYPE_SCORE
    ok_mt_route = (
        should_route_model_type(
            "org/audio-diff",
            "Latent diffusion model for text-to-music generation",
            ["diffusion", "music"],
            ("Music", "Generation"),
        )
        == MODEL_TYPE_SECTIONS["Diffusion"]
        and should_route_model_type(
            "org/flow-tts",
            "Flow matching speech synthesis model",
            ["flow-matching", "tts"],
            ("Speech", "Synthesis"),
        )
        == MODEL_TYPE_SECTIONS["Flow"]
        and should_route_model_type(
            "org/plain-tool",
            "Generic audio utilities without architecture framing",
            ["audio"],
            ("Audio", "Framework"),
        )
        is None
    )
    status = "OK" if ok_arch and ok_mt_route else "FAIL"
    if not (ok_arch and ok_mt_route):
        failed += 1
    print(f"{status}: classify_model_arch + should_route_model_type")

    stats9 = RunStats()
    mt_pool = [
        _fake_candidate(
            "org/hot-diff",
            MODEL_TYPE_SECTIONS["Diffusion"],
            20,
            74,
            stars=600,
        ),
        _fake_candidate(
            "org/new-ar",
            MODEL_TYPE_SECTIONS["Autoregressive"],
            18,
            68,
            stars=55,
        ),
    ]
    mt_pool[0].description = "Popular diffusion model for audio generation"
    mt_pool[1].description = "Emerging autoregressive music language model"
    hot_pool9 = [
        _fake_candidate(f"org/tool-{i}", ("Speech", "Recognition"), 50 - i, 90 - i)
        for i in range(8)
    ]
    selected9 = select_for_pr(mt_pool + hot_pool9, stats9)
    mt_count = sum(1 for c in selected9 if c.category[0] == "Model Types")
    ok_mt_slots = mt_count >= min(MIN_MODEL_TYPE_PR_SLOTS, len(mt_pool))
    body9 = build_pr_body("2026-05-08", RunStats(scanned=1), selected9)
    ok_mt_body = (
        "Model Types — architecture families" in body9
        and "| Type | Stars |" in body9
        and "org/hot-diff" in body9
        and body9.index("## Model Types") < body9.index("## Latest & popular models")
        and body9.index("## Conditioning") < body9.index("## Model Types")
    )
    status = "OK" if ok_mt_slots and ok_mt_body else "FAIL"
    if not (ok_mt_slots and ok_mt_body):
        failed += 1
    print(
        f"{status}: model types count={mt_count} "
        f"(min={MIN_MODEL_TYPE_PR_SLOTS})"
    )

    total = len(CASES) + len(WEAK) + len(NEGATIVE_CASES) + 17
    print(f"\n{total - failed}/{total} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
