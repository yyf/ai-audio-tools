#!/usr/bin/env python3
"""Daily sound scout — rule-based GitHub search and PR proposal.

Behavior is defined in automation/SPEC.md (v1, script-only, GitHub Actions).
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path

# --- v1 locked config (keep in sync with automation/SPEC.md) ---

MAX_QUERIES = 18
MAX_RESULTS_PER_QUERY = 10
MAX_CANDIDATES = 30
MIN_STARS = 10
RECENCY_DAYS = 90
HIGH_QUALITY_THRESHOLD = 55
KEEP_THRESHOLD = 70  # PR body: Keep (≥70) vs Review (55–69)
PR_THRESHOLD = 1
MAX_PR_ENTRIES = 16
MAX_PER_SECTION = 3  # max entries per Domain > Subsection in one PR
# Reserve PR slots for Audio|Music|Speech > Model (latest open-source models task).
MIN_MODEL_PR_SLOTS = 2
# Reserve PR slots for Commercial OK > Model (featured demos; all licenses labeled).
MIN_COMMERCIAL_OK_PR_SLOTS = 2
# Reserve PR slots for Pipelines > Applications (AI audio pipelines).
MIN_PIPELINE_PR_SLOTS = 2
MIN_PIPELINE_SCORE = 8  # chain / multi-capability floor for Pipelines routing
# Reserve PR slots for LoRA > Applications (popular/emerging audio LoRAs).
MIN_LORA_PR_SLOTS = 2
MIN_LORA_SCORE = 6
# Reserve PR slots for Local > Model (on-device / macOS / resource-constrained).
MIN_LOCAL_PR_SLOTS = 2
MIN_LOCAL_SCORE = 8
# Reserve PR slots for Latency > Realtime|Non-realtime models.
MIN_LATENCY_PR_SLOTS = 2
MIN_LATENCY_SCORE = 8
# Reserve PR slots for Conditioning > Adapters|Signals.
MIN_CONDITIONING_PR_SLOTS = 2
MIN_CONDITIONING_SCORE = 8
# Reserve PR slots for Model Types (diffusion, AR, flow, …).
MIN_MODEL_TYPE_PR_SLOTS = 2
MIN_MODEL_TYPE_SCORE = 6
MIN_DESCRIPTION_LEN = 15  # skip empty / placeholder descriptions
BOT_BRANCH_PREFIX = "bot/daily-candidates-"
README_PATH = Path("README.md")
QUERIES_PATH = Path("automation/queries.json")
REJECTED_PATH = Path("automation/rejected.md")

# Featured demos / Commercial OK — repo SPDX from GitHub (weights may differ).
# All license tiers are eligible; tier is labeled (prefer MIT/Apache in ranking).
COMMERCIAL_OK_DOMAIN = "Commercial OK"
COMMERCIAL_OK_SECTION = (COMMERCIAL_OK_DOMAIN, "Model")

# Multi-model / end-to-end AI audio pipelines (speech, music, film, gaming, realtime).
PIPELINES_DOMAIN = "Pipelines"
PIPELINES_SECTION = (PIPELINES_DOMAIN, "Applications")
PIPELINE_CHAIN_SIGNALS: list[tuple[str, int]] = [
    ("voice agent", 6),
    ("audio pipeline", 6),
    ("speech pipeline", 6),
    ("music pipeline", 6),
    ("sound pipeline", 5),
    ("multi-model", 6),
    ("model pipeline", 5),
    ("chains models", 5),
    ("chain models", 5),
    ("orchestration", 5),
    ("end-to-end", 4),
    ("stt and tts", 5),
    ("asr and tts", 5),
    ("speech-to-speech", 4),
    ("meeting transcription", 5),
    ("meeting notes", 4),
    ("conversational ai", 4),
    ("conversational voice", 5),
    ("music production", 5),
    ("music creation", 5),
    ("sound production", 5),
    ("sound design", 5),
    ("post-production", 4),
    ("film audio", 5),
    ("game audio", 5),
    ("spatial audio", 5),
    ("immersive audio", 5),
    ("room acoustics", 5),
    ("virtual acoustics", 5),
    ("realtime", 4),
    ("real-time", 4),
    ("live audio", 4),
    ("automotive audio", 4),
    ("workflow", 3),
    ("real-world", 3),
    ("production-ready", 3),
    ("pipecat", 5),
    ("voice ai platform", 5),
    ("telephony", 3),
    ("daw", 3),
    ("studio", 3),
]
# Distinct capability families — hitting 2+ supports "chaining" intent.
PIPELINE_CAPABILITY_FAMILIES: list[tuple[str, tuple[str, ...]]] = [
    (
        "asr",
        (
            "whisper",
            "speech-to-text",
            "speech recognition",
            "speech-recognition",
            "automatic speech",
            "transcription",
            "asr",
            "stt",
        ),
    ),
    (
        "tts",
        (
            "text-to-speech",
            "text to speech",
            "speech synthesis",
            "voice cloning",
            "tts",
        ),
    ),
    (
        "diarization",
        ("diarization", "speaker diarization", "speaker identification"),
    ),
    ("llm", ("llm", "language model", "gpt", "agent")),
    (
        "music",
        (
            "music generation",
            "musicgen",
            "text-to-music",
            "text to music",
            "music production",
            "music creation",
        ),
    ),
    (
        "sfx",
        (
            "sound effect",
            "sound effects",
            "foley",
            "sound design",
            "text-to-audio",
            "text to audio",
        ),
    ),
    ("vad", ("vad", "voice activity")),
    ("codec", ("neural codec", "audio codec", "encodec")),
    ("realtime", ("realtime", "real-time", "streaming", "low-latency")),
]

# LoRA / PEFT adapters for AI audio applications.
LORA_DOMAIN = "LoRA"
LORA_SECTION = (LORA_DOMAIN, "Applications")
LORA_SIGNALS: list[tuple[str, int]] = [
    ("lora", 7),
    ("lo-ra", 6),
    ("peft", 6),
    ("low-rank adaptation", 7),
    ("low-rank", 4),
    ("adapter weight", 4),
    ("finetune", 3),
    ("fine-tune", 3),
    ("fine tuning", 3),
]
LORA_AUDIO_CONTEXT: list[tuple[str, int]] = [
    ("audio", 3),
    ("speech", 3),
    ("music", 3),
    ("voice", 3),
    ("tts", 4),
    ("asr", 4),
    ("text-to-speech", 4),
    ("speech-to-text", 4),
    ("sound effect", 4),
    ("foley", 4),
    ("singing", 3),
]

# Local / on-device models for resource-constrained hardware (macOS, MLX, laptop).
LOCAL_DOMAIN = "Local"
LOCAL_SECTION = (LOCAL_DOMAIN, "Model")
LOCAL_RUN_SIGNALS: list[tuple[str, int]] = [
    ("mlx", 7),
    ("apple silicon", 7),
    ("apple-silicon", 7),
    ("coreml", 6),
    ("apple metal", 5),
    ("metal gpu", 5),
    ("macos", 5),
    ("mac os", 5),
    ("on-device", 6),
    ("on device", 6),
    ("edge device", 5),
    ("run locally", 6),
    ("runs locally", 6),
    ("local inference", 6),
    ("local-first", 5),
    ("offline", 4),
    ("no gpu", 5),
    ("cpu-only", 5),
    ("cpu only", 5),
    ("consumer gpu", 5),
    ("laptop", 4),
    ("quantized", 4),
    ("gguf", 5),
    ("whisper.cpp", 6),
    ("llama.cpp", 3),
    ("ollama", 3),
]
LOCAL_MODALITY_SIGNALS: list[tuple[str, int]] = [
    ("audio", 3),
    ("speech", 3),
    ("music", 3),
    ("voice", 3),
    ("whisper", 4),
    ("tts", 4),
    ("asr", 4),
    ("text-to-speech", 4),
    ("speech-to-text", 4),
    ("multimodal", 5),
    ("audio-visual", 5),
    ("audiovisual", 5),
    ("video", 3),
    ("text-to-video", 4),
    ("speech + vision", 5),
    ("vision-language-audio", 5),
]

# Latency: real-time vs non-real-time open-source audio/music/speech models.
LATENCY_DOMAIN = "Latency"
LATENCY_REALTIME_SECTION = (LATENCY_DOMAIN, "Realtime")
LATENCY_NON_REALTIME_SECTION = (LATENCY_DOMAIN, "Non-realtime")
LATENCY_SECTIONS = {LATENCY_REALTIME_SECTION, LATENCY_NON_REALTIME_SECTION}
LATENCY_REALTIME_SIGNALS: list[tuple[str, int]] = [
    ("real-time", 7),
    ("realtime", 7),
    ("low-latency", 7),
    ("low latency", 7),
    ("streaming", 6),
    ("live inference", 6),
    ("live audio", 5),
    ("online inference", 5),
    ("interactive", 4),
    ("faster than realtime", 5),
    ("faster than real-time", 5),
]
LATENCY_NON_REALTIME_SIGNALS: list[tuple[str, int]] = [
    ("non-realtime", 7),
    ("non-real-time", 7),
    ("non realtime", 7),
    ("non real-time", 7),
    ("batch inference", 6),
    ("offline generation", 6),
    ("offline synthesis", 5),
    ("foundation model", 5),
    ("pretrained model", 4),
    ("full-song", 4),
    ("full song", 4),
    ("high-fidelity generation", 4),
    ("research model", 3),
]
LATENCY_MODALITY_SIGNALS: list[tuple[str, int]] = [
    ("audio", 3),
    ("speech", 3),
    ("music", 3),
    ("voice", 3),
    ("whisper", 4),
    ("tts", 4),
    ("asr", 4),
    ("text-to-speech", 4),
    ("speech-to-text", 4),
    ("music generation", 4),
    ("text-to-music", 4),
    ("sound effect", 3),
    ("foley", 3),
]

# Conditioning & control: adapters (ControlNet / IP-Adapter style) + signals.
CONDITIONING_DOMAIN = "Conditioning"
CONDITIONING_ADAPTERS_SECTION = (CONDITIONING_DOMAIN, "Adapters")
CONDITIONING_SIGNALS_SECTION = (CONDITIONING_DOMAIN, "Signals")
CONDITIONING_SECTIONS = {
    CONDITIONING_ADAPTERS_SECTION,
    CONDITIONING_SIGNALS_SECTION,
}
CONDITIONING_ADAPTER_SIGNALS: list[tuple[str, int]] = [
    ("controlnet", 8),
    ("control net", 7),
    ("t2i-adapter", 8),
    ("t2i adapter", 8),
    ("ip-adapter", 8),
    ("ip adapter", 8),
    ("audio controlnet", 8),
    ("audio-controlnet", 8),
    ("conditioning adapter", 7),
    ("control adapter", 7),
    ("controllable generation", 6),
    ("controlled generation", 5),
    ("structure adapter", 6),
    ("melody adapter", 6),
]
CONDITIONING_SIGNAL_SIGNALS: list[tuple[str, int]] = [
    ("chroma conditioning", 7),
    ("chroma", 4),
    ("structure conditioning", 7),
    ("structure control", 6),
    ("caption conditioning", 7),
    ("text conditioning", 6),
    ("caption", 3),
    ("melody conditioning", 7),
    ("midi conditioning", 6),
    ("clap conditioning", 6),
    ("reference audio", 6),
    ("conditioning signal", 6),
    ("conditioning", 4),
    ("controllable", 4),
]
CONDITIONING_MODALITY_SIGNALS: list[tuple[str, int]] = [
    ("audio", 3),
    ("speech", 3),
    ("music", 3),
    ("voice", 3),
    ("sound", 3),
    ("tts", 3),
    ("foley", 3),
]

# Model Types: organize open-source models by architecture family.
MODEL_TYPES_DOMAIN = "Model Types"
MODEL_TYPE_LABELS = (
    "Diffusion",
    "Autoregressive",
    "Flow",
    "GAN",
    "Codec",
    "Other",
)
MODEL_TYPE_SECTIONS: dict[str, tuple[str, str]] = {
    label: (MODEL_TYPES_DOMAIN, label) for label in MODEL_TYPE_LABELS
}
MODEL_TYPE_SECTION_SET = set(MODEL_TYPE_SECTIONS.values())
MODEL_TYPE_SIGNALS: dict[str, list[tuple[str, int]]] = {
    "Diffusion": [
        ("diffusion", 7),
        ("denoising diffusion", 8),
        ("latent diffusion", 8),
        ("ddpm", 6),
        ("ddim", 5),
        ("score-based", 5),
        ("stable audio", 5),
    ],
    "Autoregressive": [
        ("autoregressive", 8),
        ("auto-regressive", 8),
        ("next-token", 6),
        ("language model", 4),
        ("musicgen", 5),
        ("audiogen", 5),
        ("transformer lm", 5),
    ],
    "Flow": [
        ("flow matching", 8),
        ("flow-matching", 8),
        ("rectified flow", 7),
        ("continuous normalizing", 6),
        ("ot-cfm", 6),
        ("cfm", 4),
    ],
    "GAN": [
        ("gan", 5),
        ("generative adversarial", 8),
        ("hifi-gan", 7),
        ("hifigan", 7),
        ("melgan", 6),
        ("adversarial", 4),
    ],
    "Codec": [
        ("neural codec", 8),
        ("audio codec", 7),
        ("speech codec", 7),
        ("encodec", 7),
        ("soundstream", 6),
        ("rvq", 5),
        ("tokenizer", 4),
    ],
}

FRIENDLY_LICENSES = {
    "mit",
    "apache-2.0",
    "bsd-2-clause",
    "bsd-3-clause",
    "isc",
    "unlicense",
    "0bsd",
    "cc0-1.0",
}
# Preferred for Commercial OK ranking / scoring (subset of FRIENDLY_LICENSES).
PREFERRED_COMMERCIAL_LICENSES = {"mit", "apache-2.0"}
OK_WITH_CARE_LICENSES = {
    "cc-by-4.0",
    "mpl-2.0",
    "lgpl-2.0",
    "lgpl-2.1",
    "lgpl-3.0",
}
# Conference topic surface for Commercial OK discovery / routing.
# Source of truth for *which conferences* matter:
#   https://github.com/yyf/music-technology-conferences
# Sections below mirror that README; GitHub topic slugs are derived from each
# conference community so scout finds can be reviewed against your list.
CONFERENCE_TOPICS_SOURCE = (
    "https://github.com/yyf/music-technology-conferences"
)
AUDIO_INDUSTRY_CONFERENCE_TOPICS: set[str] = {
    # --- New Interfaces — NIME ---
    "nime",
    "new-interfaces",
    "musical-interfaces",
    "music-expression",
    "hci",
    "gesture",
    # --- Computer Music — ICMC, SMC, TENOR ---
    "icmc",
    "smc",
    "tenor",
    "computer-music",
    "sound-and-music-computing",
    "music-notation",
    "music-representation",
    "algorithmic-composition",
    # --- Audio Effects — DAFx ---
    "dafx",
    "digital-audio-effects",
    "audio-effects",
    "audio-dsp",
    "digital-signal-processing",
    "physical-modeling",
    "granular-synthesis",
    "audio-synthesis",
    # --- Machine Learning — ISMIR, DCASE, LLM4MA, AI4Music, AIMC, EAIM (+ ML venues) ---
    "ismir",
    "dcase",
    "music-information-retrieval",
    "mir",
    "acoustic-scene-classification",
    "sound-event-detection",
    "ai-music",
    "ai-audio",
    "audio-ai",
    "music-generation",
    "text-to-music",
    "text-to-audio",
    "audio-generation",
    "generative-audio",
    "generative-music",
    "audio-language-model",
    "music-llm",
    "machine-learning",
    "deep-learning",
    "neural-audio",
    "neural-audio-codec",
    "foundation-model",
    "clap",
    "source-separation",
    "beat-tracking",
    "audio-transcription",
    # --- Signal Processing — ICASSP, WASPAA, InterSpeech ---
    "icassp",
    "waspaa",
    "interspeech",
    "acoustics",
    "speech",
    "signal-processing",
    "psychoacoustics",
    "room-acoustics",
    "virtual-acoustics",
    "acoustic-modeling",
    "impulse-response",
    "reverberation",
    "text-to-speech",
    "speech-to-text",
    "speech-recognition",
    "automatic-speech-recognition",
    "speech-synthesis",
    "speech-to-speech",
    "speech-translation",
    "voice-cloning",
    "voice-conversion",
    "speaker-diarization",
    "diarization",
    "speaker-recognition",
    "asr",
    "stt",
    "tts",
    "singing-voice-synthesis",
    # --- OS-specific — LAC ---
    "lac",
    "linux-audio",
    # --- Web/Network Audio — WAC, IS2 ---
    "wac",
    "web-audio",
    "networked-audio",
    "internet-of-sounds",
    # --- Audio Plugin Development — ADC ---
    "adc",
    "audio-plugins",
    "vst",
    "juce",
    "realtime-audio",
    "real-time-audio",
    "low-latency",
    "game-audio",
    "embedded-audio",
    "procedural-audio",
    # --- Audio Engineering — AES ---
    "aes",
    "spatial-audio",
    "immersive-audio",
    "3d-audio",
    "ambisonics",
    "binaural",
    "surround-sound",
    "dolby-atmos",
    "vr-audio",
    "ar-audio",
    "hrtf",
    "head-related-transfer-function",
    "loudspeakers",
    "headphones",
    "microphones",
    "recording",
    "broadcast-audio",
    "live-sound",
    "sound-reinforcement",
    "high-resolution-audio",
    "audio-forensics",
    "automotive-audio",
    "hearables",
    "foley",
    "sound-design",
    "sound-effects",
    "sound-effect",
    "audio-watermark",
    "watermarking",
    "deepfake-detection",
}
# Commercial OK routing uses the conference-derived topic surface above.
COMMERCIAL_OK_TOPICS = set(AUDIO_INDUSTRY_CONFERENCE_TOPICS)

NOTABLE_ORGS = {
    "nvidia",
    "meta",
    "facebookresearch",
    "google",
    "google-deepmind",
    "microsoft",
    "openai",
    "huggingface",
    "pytorch",
    "alibaba-damo-academy",
    "apple",
    "amazon",
    "stability-ai",
    "spotify",
    "adobe-research",
    "bytedance",
    "deepmind",
}

# Domain-first categorization aligned with README ToC:
#   Commercial OK > Model        (featured demos; all licenses labeled)
#   Pipelines > Applications     (AI audio pipelines: speech/music/film/gaming/…)
#   LoRA > Applications          (popular/emerging audio LoRA / PEFT adapters)
#   Local > Model                (on-device / macOS / MLX / resource-constrained)
#   Latency > Realtime | Non-realtime  (stars → ★/day → forks ranking)
#   Conditioning > Adapters | Signals  (ControlNet/IP-Adapter + chroma/…)
#   Model Types > Diffusion | Autoregressive | Flow | GAN | Codec | Other
#   Audio  > Benchmark | Dataset | Annotation | Model | Security | Framework
#   Music  > Model | Benchmark | Analysis | Production | Generation
#   Speech > Model | Benchmark | Recognition | Production | Synthesis
#
# Matching is weighted + word-boundary aware for short tokens so generic
# repos do not dump into * > Model by substring accidents (e.g. "mir"
# in "mirror", "tts" in unrelated strings).
# * > Model is reserved for foundation / pretrained / language-model repos;
# task toolkits stay in Recognition, Synthesis, Generation, etc.

MIN_CATEGORY_SCORE = 7  # skip candidates that cannot map cleanly to the ToC
# Subsection score required before any Domain > Model assignment.
MIN_MODEL_SECTION_SCORE = 6

# Hard rejects: generic / off-list products that match loose search terms.
# Matched against name + description + topics (same blob as categorization).
# Note: gguf / ollama are allowed — Local band targets on-device inference.
NEGATIVE_KEYWORDS: list[str] = [
    "discord bot",
    "telegram bot",
    "music player",
    "music bot",
    "homelab",
    "agent framework",
    "typescript framework",
    "screen reader",
    "stable diffusion",
    "image generation",
    "vscode extension",
    "chrome extension",
    "clipboard",
    "party game",
    "music quiz",
    "home assistant",
    "media library",
    "jellyfin",
    "plex plugin",
    "spotify downloader",
    "youtube downloader",
]

# Bonus when GitHub topics include these (cleaner signal than free-text).
# Confidence bonus when GitHub topics match curated tags (includes industry
# conference surface + pipeline/LoRA/Local/Latency extras).
TOPIC_BONUS: set[str] = set(AUDIO_INDUSTRY_CONFERENCE_TOPICS) | {
    "pretrained-model",
    "voice-agent",
    "voice-ai",
    "audio-pipeline",
    "speech-pipeline",
    "pipecat",
    "lora",
    "peft",
    "mlx",
    "apple-silicon",
    "on-device",
    "gguf",
    "coreml",
    "realtime",
    "real-time",
    "streaming",
    "low-latency",
    "controlnet",
    "ip-adapter",
    "t2i-adapter",
    "conditioning",
    "diffusion",
    "flow-matching",
    "autoregressive",
}

# Ideal applications for the latest-models task (soft preference, not a hard filter).
# Prefer models with clear potential in music / film / gaming / new-media production.
PRODUCTION_APPLICATION_SIGNALS: list[tuple[str, int]] = [
    ("music production", 5),
    ("media production", 5),
    ("post-production", 5),
    ("sound design", 5),
    ("game audio", 5),
    ("video game", 4),
    ("new media", 4),
    ("interactive media", 4),
    ("film", 4),
    ("cinema", 4),
    ("cinematic", 4),
    ("soundtrack", 4),
    ("foley", 5),
    ("gaming", 3),
    ("game", 2),
    ("movie", 3),
    ("broadcast", 3),
    ("podcast production", 3),
    ("virtual production", 4),
    ("creative production", 3),
]

# (phrase, weight). Phrases with word chars only and len <= 4 use \b matching.
DOMAIN_SIGNALS: dict[str, list[tuple[str, int]]] = {
    "Speech": [
        ("text-to-speech", 6),
        ("speech-to-text", 6),
        ("speech recognition", 6),
        ("speech synthesis", 6),
        ("voice cloning", 6),
        ("voice conversion", 5),
        ("automatic speech", 5),
        ("speaker verification", 4),
        ("speaker identification", 4),
        ("diarization", 5),
        ("transcription", 4),
        ("audio codec", 5),
        ("neural codec", 5),
        ("speech", 3),
        ("whisper", 3),
        ("vocoder", 4),
        ("encodec", 4),
        ("tts", 5),
        ("asr", 5),
        ("stt", 5),
        ("funasr", 4),
        ("kaldi", 3),
        ("espnet", 3),
        ("coqui", 3),
        ("piper", 3),
        ("codec", 2),
    ],
    "Music": [
        ("text-to-music", 6),
        ("music generation", 6),
        ("audio generation", 5),
        ("text-to-audio", 5),
        ("symbolic music", 5),
        ("music information", 5),
        ("music analysis", 5),
        ("source separation", 5),
        ("musicgen", 5),
        ("musiccaps", 4),
        ("music", 4),
        ("midi", 4),
        ("song", 3),
        ("mir", 3),
        ("daw", 3),
        ("riffusion", 4),
        ("jukebox", 3),
        ("essentia", 3),
        ("librosa", 3),
        ("demucs", 4),
        ("spleeter", 4),
    ],
    "Audio": [
        ("audio language model", 5),
        ("audio-language", 5),
        ("audio llm", 5),
        ("audio foundation", 4),
        ("audio model", 4),
        ("sound event", 4),
        ("audio tagging", 4),
        ("audio watermark", 5),
        ("steganography", 4),
        ("deepfake", 5),
        ("synthetic voice", 5),
        ("synthesized voice", 5),
        ("voice detection", 5),
        ("clap", 4),
        ("hear benchmark", 4),
        ("audio dataset", 4),
        ("audio", 2),
        ("sound", 2),
        ("foley", 3),
        ("forensic", 3),
        ("watermark", 4),
    ],
}

# Subsection signals are scored only after a domain is chosen.
SUBSECTION_SIGNALS: dict[tuple[str, str], list[tuple[str, int]]] = {
    ("Audio", "Benchmark"): [
        ("leaderboard", 5),
        ("benchmark", 4),
        ("evaluation", 3),
        ("hear", 3),
        ("sota", 2),
    ],
    ("Audio", "Dataset"): [
        ("dataset", 5),
        ("corpus", 4),
        ("collections of audio", 3),
    ],
    ("Audio", "Annotation"): [
        ("annotation", 5),
        ("labeling", 4),
        ("labelling", 4),
        ("label tool", 4),
        ("data augmentation", 3),
        ("audiomentations", 4),
    ],
    ("Audio", "Model"): [
        ("audio language model", 7),
        ("audio-language model", 7),
        ("audio-language", 5),
        ("audio llm", 6),
        ("audio foundation model", 7),
        ("audio foundation", 5),
        ("pretrained audio model", 6),
        ("foundation model", 4),
        ("audio model", 3),
        ("clap", 5),
    ],
    ("Audio", "Security"): [
        ("watermark", 6),
        ("steganography", 6),
        ("deepfake", 5),
        ("synthetic voice", 5),
        ("synthesized voice", 5),
        ("voice detection", 5),
        ("forensic", 4),
        ("authenticity", 3),
        ("spoofing", 4),
    ],
    ("Audio", "Framework"): [
        ("audio framework", 6),
        ("realtime audio", 5),
        ("real-time audio", 5),
        ("gpu-native", 4),
        ("creative software", 3),
        ("audio engine", 4),
    ],
    ("Music", "Model"): [
        ("music foundation model", 8),
        ("music language model", 7),
        ("music llm", 6),
        ("pretrained music model", 7),
        ("music foundation", 6),
        ("foundation model", 6),
        ("pretrained model", 5),
        ("music model", 3),
    ],
    ("Music", "Benchmark"): [
        ("musiccaps", 6),
        ("music benchmark", 6),
        ("music eval", 5),
        ("leaderboard", 3),
        ("benchmark", 3),
        ("evaluation", 2),
    ],
    ("Music", "Analysis"): [
        ("music analysis", 6),
        ("music information", 6),
        ("audio analysis", 4),
        ("feature extraction", 4),
        ("pitch detection", 4),
        ("audio-to-midi", 5),
        ("mir", 4),
        ("tagging", 3),
        ("librosa", 4),
        ("essentia", 4),
        ("madmom", 3),
        ("understanding", 2),
    ],
    ("Music", "Production"): [
        ("source separation", 6),
        ("mastering", 5),
        ("audio effect", 5),
        ("stem separation", 5),
        ("demucs", 5),
        ("spleeter", 5),
        ("mixing", 3),
        ("daw", 4),
        ("foley", 4),
        ("room impulse", 4),
        ("audacity", 3),
    ],
    ("Music", "Generation"): [
        ("music generation", 6),
        ("text-to-music", 6),
        ("midi generation", 5),
        ("symbolic music", 5),
        ("audio generation", 4),
        ("text-to-audio", 4),
        ("musicgen", 5),
        ("song generation", 5),
        ("riffusion", 4),
        ("generate music", 5),
        ("generative music", 5),
    ],
    ("Speech", "Model"): [
        ("speech foundation model", 8),
        ("speech language model", 7),
        ("speech llm", 6),
        ("pretrained speech model", 7),
        ("large audio language", 6),
        ("speech foundation", 6),
        ("foundation model", 6),
        ("pretrained model", 5),
        ("speech model", 3),
    ],
    ("Speech", "Benchmark"): [
        ("speech benchmark", 6),
        ("asr benchmark", 6),
        ("tts benchmark", 6),
        ("leaderboard", 4),
        ("benchmark", 3),
        ("evaluation", 2),
    ],
    ("Speech", "Recognition"): [
        ("speech recognition", 6),
        ("speech-to-text", 6),
        ("automatic speech", 5),
        ("transcription", 5),
        ("diarization", 5),
        ("whisper", 4),
        ("funasr", 4),
        ("kaldi", 4),
        ("asr", 5),
        ("stt", 5),
        ("dictation", 4),
        ("keyword spotting", 4),
    ],
    ("Speech", "Production"): [
        ("voice agent", 6),
        ("conversational ai", 5),
        ("speech pipeline", 5),
        ("audio codec", 5),
        ("neural codec", 5),
        ("encodec", 5),
        ("pipecat", 5),
        ("webrtc", 3),
        ("voice ai platform", 5),
        ("codec", 3),
    ],
    ("Speech", "Synthesis"): [
        ("text-to-speech", 6),
        ("speech synthesis", 6),
        ("voice cloning", 6),
        ("voice conversion", 5),
        ("singing voice", 5),
        ("talking head", 4),
        ("vocoder", 4),
        ("tts", 5),
        ("bark", 3),
        ("so-vits", 4),
        ("openvoice", 4),
    ],
}

# Soft negatives: reduce a domain score when these dominate (cross-domain noise).
DOMAIN_NEGATIVES: dict[str, list[tuple[str, int]]] = {
    "Speech": [
        ("music generation", 4),
        ("text-to-music", 4),
        ("midi", 2),
        ("watermark", 4),
        ("steganography", 4),
        ("deepfake", 5),
        ("voice detection", 5),
        ("forensic", 4),
        ("synthetic voice", 3),
        ("synthesized voice", 3),
    ],
    "Music": [
        ("text-to-speech", 4),
        ("speech-to-text", 4),
        ("voice cloning", 3),
        ("asr", 3),
        ("tts", 2),
        ("watermark", 3),
        ("deepfake", 3),
    ],
    "Audio": [
        ("text-to-speech", 3),
        ("speech-to-text", 3),
        ("music generation", 3),
        ("text-to-music", 3),
        ("audio generation", 3),
    ],
}

DOMAIN_DEFAULT_SUBSECTION: dict[str, str] = {
    # Never default into Model — Model requires MIN_MODEL_SECTION_SCORE.
    "Audio": "Framework",
    "Music": "Analysis",
    "Speech": "Recognition",
}


@dataclass
class Candidate:
    full_name: str
    html_url: str
    description: str
    stars: int
    pushed_at: datetime
    category: tuple[str, str]
    category_score: int
    confidence: int
    rationale: str
    dedupe_note: str = "not in README"
    license_spdx: str | None = None
    license_tier: str = "restricted"  # friendly | ok_with_care | restricted
    forks: int = 0
    created_at: datetime | None = None
    model_arch: str = "unknown"  # Diffusion | Autoregressive | Flow | …


@dataclass
class RunStats:
    scanned: int = 0
    skipped: list[str] = field(default_factory=list)


def log(msg: str) -> None:
    print(msg, flush=True)


def github_request(path: str, method: str = "GET", body: dict | None = None) -> dict | list:
    token = os.environ["GITHUB_TOKEN"]
    repo = os.environ.get("GITHUB_REPOSITORY", "")
    url = f"https://api.github.com{path}"
    data = json.dumps(body).encode() if body else None
    req = urllib.request.Request(
        url,
        data=data,
        method=method,
        headers={
            "Authorization": f"Bearer {token}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "ai-audio-tools-scout",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            payload = resp.read().decode()
            return json.loads(payload) if payload else {}
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode(errors="replace")
        raise RuntimeError(f"GitHub API {method} {path} failed ({exc.code}): {detail}") from exc


def normalize_github_repo_url(url: str) -> str | None:
    match = re.search(r"github\.com/([^/\s?#]+/[^/\s?#]+)", url, re.I)
    if not match:
        return None
    owner_repo = match.group(1).lower().removesuffix(".git")
    return f"https://github.com/{owner_repo}"


def load_existing_repo_keys(readme: str) -> set[str]:
    keys: set[str] = set()
    for raw in re.findall(r"https?://[^\s)>]+", readme):
        gh = normalize_github_repo_url(raw)
        if gh:
            keys.add(gh)
            keys.add(gh.split("github.com/", 1)[1])
    return keys


def load_rejected_keys() -> set[str]:
    if not REJECTED_PATH.exists():
        return set()
    return load_existing_repo_keys(REJECTED_PATH.read_text(encoding="utf-8"))


def parse_queries() -> list[str]:
    templates = json.loads(QUERIES_PATH.read_text(encoding="utf-8"))
    return [q.replace("{date}", "") for q in templates[:MAX_QUERIES]]


def repo_license_spdx(repo: dict) -> str | None:
    """Return normalized SPDX id from a GitHub repo payload, or None if unknown."""
    lic = repo.get("license") or {}
    raw = (lic.get("spdx_id") or lic.get("key") or "").strip()
    if not raw or raw.upper() in {"NOASSERTION", "NONE", "OTHER"}:
        return None
    return raw


def license_tier(spdx: str | None) -> str:
    """Classify license for labeling (Commercial OK includes all tiers).

    friendly: MIT, Apache-2.0, BSD-2/3, ISC, Unlicense, 0BSD, CC0
    ok_with_care: CC-BY-4.0, MPL-2.0, LGPL
    restricted: GPL/AGPL, CC-BY-NC, CC-BY-SA, RAIL/research-only, unknown
    """
    if not spdx:
        return "restricted"
    key = spdx.lower().replace("_", "-")
    if key in FRIENDLY_LICENSES:
        return "friendly"
    if key in OK_WITH_CARE_LICENSES:
        return "ok_with_care"
    if (
        "nc" in key
        or key.startswith("gpl")
        or key.startswith("agpl")
        or "cc-by-sa" in key
        or "rail" in key
    ):
        return "restricted"
    return "restricted"


def license_tier_label(tier: str) -> str:
    """Human-readable license tier for README / PR labels."""
    return {
        "friendly": "Commercial OK",
        "ok_with_care": "OK with care",
        "restricted": "Restricted",
        # Back-compat if older fixtures still use "skip".
        "skip": "Restricted",
    }.get(tier, "Unknown")


def format_license_annotation(spdx: str | None, tier: str) -> str:
    """e.g. 'MIT · Commercial OK' or 'GPL-3.0 · Restricted'."""
    tier_label = license_tier_label(tier)
    if spdx:
        return f"{spdx} · {tier_label}"
    return f"unknown · {tier_label}"


_FEATURED_DOMAINS = {
    COMMERCIAL_OK_DOMAIN,
    PIPELINES_DOMAIN,
    LORA_DOMAIN,
    LOCAL_DOMAIN,
    LATENCY_DOMAIN,
    CONDITIONING_DOMAIN,
    MODEL_TYPES_DOMAIN,
}


def should_route_commercial_ok(
    category: tuple[str, str],
    topics: list[str] | set[str],
    tier: str,
) -> bool:
    """Route model / commercial-topic hits into Commercial OK > Model.

    All license tiers are eligible; prefer MIT/Apache via ranking/scoring.
    `tier` is kept for call-site compatibility and labeling.
    """
    del tier  # labeling only — do not filter Commercial OK by license
    if category[0] in _FEATURED_DOMAINS:
        return False
    if category[1] == "Model":
        return True
    topic_set = {t.lower() for t in topics}
    return bool(topic_set & COMMERCIAL_OK_TOPICS)


def pipeline_chain_score(
    full_name: str,
    description: str,
    topics: list[str] | set[str],
) -> tuple[int, list[str]]:
    """Score multi-model chaining / real-world pipeline signals."""
    topic_str = " ".join(topics)
    blob = f"{full_name} {description} {topic_str}".lower()
    score, _ = _weighted_score(blob, PIPELINE_CHAIN_SIGNALS)
    labels: list[str] = [
        phrase
        for phrase, _weight in PIPELINE_CHAIN_SIGNALS
        if _phrase_matches(blob, phrase)
    ]
    families_hit = [
        name
        for name, phrases in PIPELINE_CAPABILITY_FAMILIES
        if any(_phrase_matches(blob, p.strip()) for p in phrases)
    ]
    if len(families_hit) >= 2:
        score += 4 + min(4, len(families_hit) - 2)
        labels.append(f"capabilities ({', '.join(families_hit[:4])})")
    return score, labels


def should_route_pipeline(
    full_name: str,
    description: str,
    topics: list[str] | set[str],
    category: tuple[str, str],
) -> bool:
    """Route AI audio pipeline apps into Pipelines > Applications."""
    if category[0] in _FEATURED_DOMAINS:
        return False
    # Single foundation/pretrained models stay in Model / Commercial OK bands.
    if category[1] == "Model" and category[0] in {"Audio", "Music", "Speech"}:
        chain, _ = pipeline_chain_score(full_name, description, topics)
        # Only steal Model entries when chaining evidence is strong.
        return chain >= MIN_PIPELINE_SCORE + 4
    score, _ = pipeline_chain_score(full_name, description, topics)
    return score >= MIN_PIPELINE_SCORE


def lora_score(
    full_name: str,
    description: str,
    topics: list[str] | set[str],
) -> tuple[int, list[str]]:
    """Score LoRA / PEFT signals in an AI audio context."""
    topic_str = " ".join(topics)
    blob = f"{full_name} {description} {topic_str}".lower()
    lora_pts, _ = _weighted_score(blob, LORA_SIGNALS)
    audio_pts, _ = _weighted_score(blob, LORA_AUDIO_CONTEXT)
    labels: list[str] = [
        phrase
        for phrase, _weight in LORA_SIGNALS
        if _phrase_matches(blob, phrase)
    ]
    if audio_pts > 0:
        labels.append("audio context")
    # Require some audio/speech/music context so generic LLM LoRAs stay out.
    if lora_pts <= 0 or audio_pts <= 0:
        return 0, labels
    return lora_pts + min(6, audio_pts), labels


def should_route_lora(
    full_name: str,
    description: str,
    topics: list[str] | set[str],
    category: tuple[str, str],
) -> bool:
    """Route audio LoRA / PEFT adapters into LoRA > Applications."""
    if category[0] in _FEATURED_DOMAINS:
        return False
    score, _ = lora_score(full_name, description, topics)
    return score >= MIN_LORA_SCORE


def local_run_score(
    full_name: str,
    description: str,
    topics: list[str] | set[str],
) -> tuple[int, list[str]]:
    """Score on-device / local / resource-constrained run signals + modality."""
    topic_str = " ".join(topics)
    blob = f"{full_name} {description} {topic_str}".lower()
    run_pts, _ = _weighted_score(blob, LOCAL_RUN_SIGNALS)
    mod_pts, _ = _weighted_score(blob, LOCAL_MODALITY_SIGNALS)
    labels: list[str] = [
        phrase
        for phrase, _weight in LOCAL_RUN_SIGNALS
        if _phrase_matches(blob, phrase)
    ]
    if mod_pts > 0:
        labels.append("A/V modality")
    # Require both local-run intent and audio/video/multimodal context.
    if run_pts <= 0 or mod_pts <= 0:
        return 0, labels
    return run_pts + min(6, mod_pts), labels


def should_route_local(
    full_name: str,
    description: str,
    topics: list[str] | set[str],
    category: tuple[str, str],
) -> bool:
    """Route on-device / macOS / MLX-friendly models into Local > Model."""
    if category[0] in _FEATURED_DOMAINS:
        return False
    score, _ = local_run_score(full_name, description, topics)
    return score >= MIN_LOCAL_SCORE


def latency_mode_score(
    full_name: str,
    description: str,
    topics: list[str] | set[str],
) -> tuple[str | None, int, list[str]]:
    """Classify realtime vs non-realtime; require audio/music/speech modality.

    Returns (mode, score, labels) where mode is 'realtime', 'non-realtime',
    or None when signals are too weak.
    """
    topic_str = " ".join(topics)
    blob = f"{full_name} {description} {topic_str}".lower()
    rt_pts, _ = _weighted_score(blob, LATENCY_REALTIME_SIGNALS)
    nrt_pts, _ = _weighted_score(blob, LATENCY_NON_REALTIME_SIGNALS)
    mod_pts, _ = _weighted_score(blob, LATENCY_MODALITY_SIGNALS)
    if mod_pts <= 0:
        return None, 0, []
    labels: list[str] = []
    # Prefer realtime when both fire.
    if rt_pts > 0 and rt_pts >= nrt_pts:
        labels = [
            phrase
            for phrase, _w in LATENCY_REALTIME_SIGNALS
            if _phrase_matches(blob, phrase)
        ]
        labels.append("A/V modality")
        return "realtime", rt_pts + min(6, mod_pts), labels
    if nrt_pts > 0:
        labels = [
            phrase
            for phrase, _w in LATENCY_NON_REALTIME_SIGNALS
            if _phrase_matches(blob, phrase)
        ]
        labels.append("A/V modality")
        return "non-realtime", nrt_pts + min(6, mod_pts), labels
    return None, 0, []


def should_route_latency(
    full_name: str,
    description: str,
    topics: list[str] | set[str],
    category: tuple[str, str],
) -> tuple[str, str] | None:
    """Route into Latency > Realtime or Latency > Non-realtime when scored."""
    if category[0] in _FEATURED_DOMAINS:
        return None
    mode, score, _ = latency_mode_score(full_name, description, topics)
    if mode is None or score < MIN_LATENCY_SCORE:
        return None
    if mode == "realtime":
        return LATENCY_REALTIME_SECTION
    return LATENCY_NON_REALTIME_SECTION


def conditioning_score(
    full_name: str,
    description: str,
    topics: list[str] | set[str],
) -> tuple[str | None, int, list[str]]:
    """Score conditioning adapters vs conditioning signals (+ A/V modality).

    Returns (kind, score, labels) where kind is 'Adapters', 'Signals', or None.
    """
    topic_str = " ".join(topics)
    blob = f"{full_name} {description} {topic_str}".lower()
    adapter_pts, _ = _weighted_score(blob, CONDITIONING_ADAPTER_SIGNALS)
    signal_pts, _ = _weighted_score(blob, CONDITIONING_SIGNAL_SIGNALS)
    mod_pts, _ = _weighted_score(blob, CONDITIONING_MODALITY_SIGNALS)
    if mod_pts <= 0:
        return None, 0, []
    # Prefer explicit adapters when both fire.
    if adapter_pts > 0 and adapter_pts >= signal_pts:
        labels = [
            phrase
            for phrase, _w in CONDITIONING_ADAPTER_SIGNALS
            if _phrase_matches(blob, phrase)
        ]
        labels.append("A/V modality")
        return "Adapters", adapter_pts + min(6, mod_pts), labels
    if signal_pts > 0:
        labels = [
            phrase
            for phrase, _w in CONDITIONING_SIGNAL_SIGNALS
            if _phrase_matches(blob, phrase)
        ]
        labels.append("A/V modality")
        return "Signals", signal_pts + min(6, mod_pts), labels
    return None, 0, []


def should_route_conditioning(
    full_name: str,
    description: str,
    topics: list[str] | set[str],
    category: tuple[str, str],
) -> tuple[str, str] | None:
    """Route into Conditioning > Adapters or Conditioning > Signals."""
    if category[0] in _FEATURED_DOMAINS:
        return None
    kind, score, _ = conditioning_score(full_name, description, topics)
    if kind is None or score < MIN_CONDITIONING_SCORE:
        return None
    if kind == "Adapters":
        return CONDITIONING_ADAPTERS_SECTION
    return CONDITIONING_SIGNALS_SECTION


def classify_model_arch(
    full_name: str,
    description: str,
    topics: list[str] | set[str],
) -> tuple[str, int, list[str]]:
    """Best-effort architecture label for open-source audio/music/speech models."""
    topic_str = " ".join(topics)
    blob = f"{full_name} {description} {topic_str}".lower()
    best_label = "Other"
    best_score = 0
    best_labels: list[str] = []
    for label, signals in MODEL_TYPE_SIGNALS.items():
        score, _ = _weighted_score(blob, signals)
        if score > best_score:
            best_score = score
            best_label = label
            best_labels = [
                phrase for phrase, _w in signals if _phrase_matches(blob, phrase)
            ]
    # Require audio/music/speech context so generic vision GANs stay out.
    mod_pts, _ = _weighted_score(blob, LATENCY_MODALITY_SIGNALS)
    if mod_pts <= 0:
        return "unknown", 0, []
    if best_score <= 0:
        return "unknown", 0, []
    return best_label, best_score + min(4, mod_pts), best_labels + ["A/V modality"]


def should_route_model_type(
    full_name: str,
    description: str,
    topics: list[str] | set[str],
    category: tuple[str, str],
) -> tuple[str, str] | None:
    """Route architecture-clear models into Model Types > {arch}."""
    if category[0] in _FEATURED_DOMAINS:
        return None
    # Prefer models / generation-like sections; avoid pure toolkits unless strong.
    label, score, _ = classify_model_arch(full_name, description, topics)
    if label == "unknown" or score < MIN_MODEL_TYPE_SCORE:
        return None
    if category[1] not in {
        "Model",
        "Generation",
        "Synthesis",
        "Production",
    } and score < MIN_MODEL_TYPE_SCORE + 4:
        return None
    return MODEL_TYPE_SECTIONS.get(label, MODEL_TYPE_SECTIONS["Other"])


def star_velocity(stars: int, created_at: datetime | None, now: datetime | None = None) -> float:
    """Stars per day since GitHub repo creation (release proxy)."""
    if not created_at:
        return 0.0
    now = now or datetime.now(timezone.utc)
    created = created_at if created_at.tzinfo else created_at.replace(tzinfo=timezone.utc)
    days = max(1, (now - created).days)
    return stars / days


def infer_accel_label(
    full_name: str,
    description: str,
    topics: list[str] | set[str] | None = None,
) -> str:
    """CUDA only vs MLX-compatible (heuristic from description/topics)."""
    hw = infer_local_hw(full_name, description, topics)
    accel = hw["accel"]
    if accel == "MLX":
        return "MLX-compatible"
    if accel == "MLX + CUDA":
        return "MLX + CUDA"
    if accel == "CUDA":
        return "CUDA only"
    if accel in {"CPU", "CPU/quantized"}:
        return accel
    return "unknown"


def infer_local_hw(
    full_name: str,
    description: str,
    topics: list[str] | set[str] | None = None,
) -> dict[str, str]:
    """Heuristic HW/OS/accel hints from name + description + topics.

    Rule-based only (no README fetch). Unknown fields stay explicit so
    maintainers verify against the repo README.
    """
    topic_str = " ".join(topics or [])
    blob = f"{full_name} {description} {topic_str}".lower()

    has_mlx = any(
        _phrase_matches(blob, p)
        for p in (
            "mlx",
            "apple silicon",
            "apple-silicon",
            "apple metal",
            "metal gpu",
            "coreml",
        )
    )
    has_cuda = any(
        _phrase_matches(blob, p) for p in ("cuda", "nvidia", "gpu required")
    )
    has_cpu = any(
        _phrase_matches(blob, p) for p in ("cpu-only", "cpu only", "no gpu")
    )
    if has_mlx and has_cuda:
        accel = "MLX + CUDA"
    elif has_mlx:
        accel = "MLX"
    elif has_cuda and not has_cpu:
        accel = "CUDA"
    elif has_cpu:
        accel = "CPU"
    elif _phrase_matches(blob, "gguf") or _phrase_matches(blob, "quantized"):
        accel = "CPU/quantized"
    else:
        accel = "unknown"

    os_bits: list[str] = []
    if any(
        _phrase_matches(blob, p)
        for p in ("macos", "mac os", "osx", "apple silicon", "apple-silicon", "mlx")
    ):
        os_bits.append("macOS")
    if _phrase_matches(blob, "linux") or _phrase_matches(blob, "ubuntu"):
        os_bits.append("Linux")
    if _phrase_matches(blob, "windows"):
        os_bits.append("Windows")
    if _phrase_matches(blob, "cross-platform") or _phrase_matches(
        blob, "cross platform"
    ):
        os_compat = "cross-platform"
    elif os_bits:
        os_compat = " / ".join(os_bits)
    else:
        os_compat = "unknown"

    ram = "unknown"
    ram_match = re.search(
        r"(\d+)\s*gb(?:\s*(?:of\s+)?)?(?:ram|memory|vram|unified)?",
        blob,
    )
    if ram_match:
        ram = f"{ram_match.group(1)}GB+"

    disk = "unknown"
    disk_match = re.search(
        r"(\d+)\s*gb(?:\s*(?:of\s+)?)?(?:disk|storage|download|weights?|model size)",
        blob,
    )
    if disk_match:
        disk = f"~{disk_match.group(1)}GB"

    min_bits: list[str] = []
    if has_mlx or _phrase_matches(blob, "apple silicon"):
        min_bits.append("Apple Silicon")
    if has_cuda:
        min_bits.append("NVIDIA GPU")
    if has_cpu or accel.startswith("CPU"):
        min_bits.append("CPU OK")
    if ram != "unknown":
        min_bits.append(ram)
    if _phrase_matches(blob, "laptop") or _phrase_matches(blob, "consumer gpu"):
        min_bits.append("laptop/consumer")
    min_hw = ", ".join(min_bits) if min_bits else "see README"

    return {
        "accel": accel,
        "os": os_compat,
        "min_hw": min_hw,
        "ram": ram,
        "disk": disk,
    }


def search_repositories(query: str) -> list[dict]:
    params = urllib.parse.urlencode(
        {
            "q": query,
            "sort": "updated",
            "order": "desc",
            "per_page": str(MAX_RESULTS_PER_QUERY),
        }
    )
    result = github_request(f"/search/repositories?{params}")
    return result.get("items", [])


def _phrase_matches(blob: str, phrase: str) -> bool:
    """Match phrase in blob; use word boundaries for short alphanumeric tokens."""
    phrase = phrase.lower()
    if " " in phrase or "-" in phrase or len(phrase) > 4:
        return phrase in blob
    return re.search(rf"\b{re.escape(phrase)}\b", blob) is not None


def negative_hit(full_name: str, description: str, topics: list[str]) -> str | None:
    """Return the first negative keyword matched, else None."""
    blob = " ".join([full_name, description or "", " ".join(topics)]).lower()
    for phrase in NEGATIVE_KEYWORDS:
        if _phrase_matches(blob, phrase):
            return phrase
    return None


def _weighted_score(blob: str, signals: list[tuple[str, int]]) -> tuple[int, int]:
    """Return (total_weight, number_of_matching_phrases)."""
    total = 0
    hits = 0
    for phrase, weight in signals:
        if _phrase_matches(blob, phrase):
            total += weight
            hits += 1
    return total, hits


def categorize(full_name: str, description: str, topics: list[str]) -> tuple[tuple[str, str], int]:
    """Assign README ToC category via domain-first weighted matching.

    Returns ((Domain, Subsection), category_score). category_score is used both
    as a placement quality signal and for confidence scoring.

    Domain > Model is gated: only repos with a strong model-section score
    (foundation / pretrained / language-model signals) may land there.
    """
    blob = " ".join([full_name, description or "", " ".join(topics)]).lower()

    domain_scores: dict[str, int] = {}
    for domain, signals in DOMAIN_SIGNALS.items():
        score, _ = _weighted_score(blob, signals)
        neg, _ = _weighted_score(blob, DOMAIN_NEGATIVES.get(domain, []))
        domain_scores[domain] = max(0, score - neg)

    # Prefer Speech > Music > Audio on ties — speech signals are more specific.
    domain = max(
        ("Speech", "Music", "Audio"),
        key=lambda d: (domain_scores[d], {"Speech": 3, "Music": 2, "Audio": 1}[d]),
    )
    domain_score = domain_scores[domain]

    scored: list[tuple[str, int, int]] = []
    for (dom, subsection), signals in SUBSECTION_SIGNALS.items():
        if dom != domain:
            continue
        sub_score, sub_hits = _weighted_score(blob, signals)
        scored.append((subsection, sub_score, sub_hits))

    scored.sort(key=lambda row: (row[1], row[2]), reverse=True)

    if scored and scored[0][1] > 0:
        best_sub, best_sub_score, _ = scored[0]
    else:
        best_sub = DOMAIN_DEFAULT_SUBSECTION[domain]
        best_sub_score = 0

    # Gate Model: task toolkits must not dump into Audio/Music/Speech > Model.
    if best_sub == "Model" and best_sub_score < MIN_MODEL_SECTION_SCORE:
        fallback = next(
            ((sub, score) for sub, score, _ in scored if sub != "Model" and score > 0),
            None,
        )
        if fallback:
            best_sub, best_sub_score = fallback
        else:
            best_sub = DOMAIN_DEFAULT_SUBSECTION[domain]
            best_sub_score = 0

    # Prefer Model over task sections when foundation/LLM framing is present
    # and Model cleared the gate (e.g. "music generation foundation model").
    model_row = next((row for row in scored if row[0] == "Model"), None)
    foundationish = (
        _phrase_matches(blob, "foundation model")
        or _phrase_matches(blob, "language model")
        or _phrase_matches(blob, "audio llm")
        or _phrase_matches(blob, "speech llm")
        or _phrase_matches(blob, "music llm")
        or _phrase_matches(blob, "pretrained model")
        or _phrase_matches(blob, "pretrained speech model")
        or _phrase_matches(blob, "pretrained music model")
        or _phrase_matches(blob, "pretrained audio model")
    )
    if (
        model_row
        and model_row[1] >= MIN_MODEL_SECTION_SCORE
        and best_sub in {"Generation", "Recognition", "Synthesis", "Analysis", "Production"}
        and foundationish
    ):
        best_sub, best_sub_score = model_row[0], model_row[1]

    category_score = domain_score + best_sub_score
    return (domain, best_sub), category_score


def score_repo(
    repo: dict,
    category: tuple[str, str],
    category_score: int,
) -> tuple[int, str]:
    """Score a repo with ToC fit weighted above popularity proxies."""
    stars = repo.get("stargazers_count", 0)
    description = (repo.get("description") or "").strip()
    topics = {t.lower() for t in (repo.get("topics") or [])}
    owner = repo.get("owner", {}).get("login", "").lower()
    pushed_raw = repo.get("pushed_at") or ""
    pushed_at = datetime.fromisoformat(pushed_raw.replace("Z", "+00:00"))
    recency_cutoff = datetime.now(timezone.utc) - timedelta(days=RECENCY_DAYS)

    score = 0
    reasons: list[str] = []

    # Popularity (capped lower so stars alone cannot dominate).
    if stars > MIN_STARS:
        score += 8
        reasons.append(f"{stars} stars")
    if stars >= 30:
        score += 4
    if stars >= 100:
        score += 3
    if stars >= 500:
        score += 3

    if pushed_at >= recency_cutoff:
        score += 10
        reasons.append(f"pushed in last {RECENCY_DAYS} days")

    if len(description) >= MIN_DESCRIPTION_LEN:
        score += 8
        reasons.append("has description")
    if len(description) >= 40:
        score += 4

    # ToC fit is the primary relevance signal.
    if category_score >= MIN_CATEGORY_SCORE:
        score += 12
        reasons.append(f"topic fit ({category[0]} > {category[1]})")
    if category_score >= MIN_CATEGORY_SCORE + 4:
        score += 6
    if category_score >= MIN_CATEGORY_SCORE + 8:
        score += 6
    if category_score >= MIN_CATEGORY_SCORE + 12:
        score += 4

    topic_hits = sorted(topics & TOPIC_BONUS)
    if topic_hits:
        score += 6
        reasons.append(f"github topics ({', '.join(topic_hits[:3])})")

    if owner in NOTABLE_ORGS:
        score += 4
        reasons.append(f"notable org ({owner})")

    # Latest-models task: prefer foundation/pretrained models with production upside.
    if category[1] == "Model":
        blob = " ".join(
            [
                repo.get("full_name") or "",
                description,
                " ".join(topics),
            ]
        ).lower()
        prod_score = 0
        prod_labels: list[str] = []
        for phrase, weight in PRODUCTION_APPLICATION_SIGNALS:
            if _phrase_matches(blob, phrase):
                prod_score += weight
                prod_labels.append(phrase)
        if prod_score >= 3:
            score += min(8, 3 + prod_score // 2)
            reasons.append(f"production upside ({', '.join(prod_labels[:3])})")

    # Commercial OK: prefer MIT / Apache-2.0 (repo license; weights may differ).
    spdx = repo_license_spdx(repo)
    tier = license_tier(spdx)
    if tier == "friendly" and spdx:
        key = spdx.lower().replace("_", "-")
        if key in PREFERRED_COMMERCIAL_LICENSES:
            score += 6
            reasons.append(f"preferred license ({spdx})")
        else:
            score += 3
            reasons.append(f"friendly license ({spdx})")
        if category == COMMERCIAL_OK_SECTION:
            score += 2

    # Pipelines: emerging + popular AI audio pipelines (speech/music/film/gaming/…).
    if category == PIPELINES_SECTION:
        chain, chain_labels = pipeline_chain_score(
            repo.get("full_name") or "",
            description,
            topics,
        )
        if chain >= MIN_PIPELINE_SCORE:
            score += min(10, 4 + chain // 3)
            reasons.append(
                f"audio pipeline ({', '.join(chain_labels[:3]) or 'signals'})"
            )
        if stars >= 30 and pushed_at >= recency_cutoff:
            score += 3
            reasons.append("emerging + popular")

    # LoRA: popular + emerging adapters for AI audio applications.
    if category == LORA_SECTION:
        lora_pts, lora_labels = lora_score(
            repo.get("full_name") or "",
            description,
            topics,
        )
        if lora_pts >= MIN_LORA_SCORE:
            score += min(10, 4 + lora_pts // 2)
            reasons.append(
                f"audio LoRA ({', '.join(lora_labels[:3]) or 'signals'})"
            )
        if stars >= 30 and pushed_at >= recency_cutoff:
            score += 3
            reasons.append("emerging + popular")

    # Local: on-device / macOS / MLX / resource-constrained A/V models.
    if category == LOCAL_SECTION:
        local_pts, local_labels = local_run_score(
            repo.get("full_name") or "",
            description,
            topics,
        )
        if local_pts >= MIN_LOCAL_SCORE:
            score += min(10, 4 + local_pts // 2)
            reasons.append(
                f"local/on-device ({', '.join(local_labels[:3]) or 'signals'})"
            )
        hw = infer_local_hw(repo.get("full_name") or "", description, topics)
        if hw["accel"] in {"MLX", "MLX + CUDA", "CPU", "CPU/quantized"}:
            score += 3
            reasons.append(f"accel ({hw['accel']})")
        if "macOS" in hw["os"]:
            score += 2
            reasons.append("macOS signal")
        if stars >= 30 and pushed_at >= recency_cutoff:
            score += 3
            reasons.append("emerging + popular")

    # Latency: realtime vs non-realtime models (stars / ★/day / forks).
    if category in LATENCY_SECTIONS:
        mode, lat_pts, lat_labels = latency_mode_score(
            repo.get("full_name") or "",
            description,
            topics,
        )
        if lat_pts >= MIN_LATENCY_SCORE:
            score += min(10, 4 + lat_pts // 2)
            reasons.append(
                f"latency {mode or 'model'} "
                f"({', '.join(lat_labels[:3]) or 'signals'})"
            )
        forks = int(repo.get("forks_count") or 0)
        created_raw = repo.get("created_at")
        created_at = None
        if created_raw:
            created_at = datetime.fromisoformat(created_raw.replace("Z", "+00:00"))
        vel = star_velocity(stars, created_at)
        if stars >= 50:
            score += 3
            reasons.append(f"stars ({stars})")
        if vel >= 1.0:
            score += 3
            reasons.append(f"★/day ({vel:.2f})")
        elif vel >= 0.2:
            score += 1
            reasons.append(f"★/day ({vel:.2f})")
        if forks >= 20:
            score += 2
            reasons.append(f"forks ({forks})")
        accel = infer_accel_label(repo.get("full_name") or "", description, topics)
        if accel != "unknown":
            score += 2
            reasons.append(f"accel ({accel})")

    # Conditioning: adapters (ControlNet/IP-Adapter) and control signals.
    if category in CONDITIONING_SECTIONS:
        kind, cond_pts, cond_labels = conditioning_score(
            repo.get("full_name") or "",
            description,
            topics,
        )
        if cond_pts >= MIN_CONDITIONING_SCORE:
            score += min(10, 4 + cond_pts // 2)
            reasons.append(
                f"conditioning {kind or 'control'} "
                f"({', '.join(cond_labels[:3]) or 'signals'})"
            )
        if stars >= 30 and pushed_at >= recency_cutoff:
            score += 3
            reasons.append("emerging + popular")

    # Model Types: diffusion / AR / flow / GAN / codec organization.
    if category in MODEL_TYPE_SECTION_SET:
        arch, arch_pts, arch_labels = classify_model_arch(
            repo.get("full_name") or "",
            description,
            topics,
        )
        if arch_pts >= MIN_MODEL_TYPE_SCORE:
            score += min(10, 4 + arch_pts // 2)
            reasons.append(
                f"model type {arch} "
                f"({', '.join(arch_labels[:3]) or 'signals'})"
            )
        if stars >= 30 and pushed_at >= recency_cutoff:
            score += 3
            reasons.append("emerging + popular")

    score = min(score, 100)
    rationale = "; ".join(reasons) if reasons else "matched search filters"
    return score, rationale


def is_duplicate(full_name: str, html_url: str, existing: set[str]) -> bool:
    key = html_url.lower().rstrip("/")
    short = full_name.lower()
    return key in existing or short in existing


def _is_commercial_ok_candidate(c: Candidate) -> bool:
    return c.category == COMMERCIAL_OK_SECTION


def _is_pipeline_candidate(c: Candidate) -> bool:
    return c.category == PIPELINES_SECTION


def _is_model_candidate(c: Candidate) -> bool:
    """Audio|Music|Speech > Model (excludes featured bands)."""
    return c.category[1] == "Model" and c.category[0] not in _FEATURED_DOMAINS


def _is_local_candidate(c: Candidate) -> bool:
    return c.category == LOCAL_SECTION


def _local_rank_score(c: Candidate) -> int:
    score, _ = local_run_score(c.full_name, c.description, [])
    return score


def _is_latency_candidate(c: Candidate) -> bool:
    return c.category in LATENCY_SECTIONS


def _latency_rank_key(c: Candidate) -> tuple[float, float, float]:
    """Rank Latency band: stars > stars/days-since-release > forks."""
    return (
        float(c.stars),
        star_velocity(c.stars, c.created_at),
        float(c.forks),
    )


def _is_conditioning_candidate(c: Candidate) -> bool:
    return c.category in CONDITIONING_SECTIONS


def _is_model_type_candidate(c: Candidate) -> bool:
    return c.category in MODEL_TYPE_SECTION_SET


def _production_app_score(c: Candidate) -> int:
    blob = " ".join([c.full_name, c.description]).lower()
    score, _ = _weighted_score(blob, PRODUCTION_APPLICATION_SIGNALS)
    return score


def _pipeline_rank_score(c: Candidate) -> int:
    score, _ = pipeline_chain_score(c.full_name, c.description, [])
    return score


def _preferred_license_rank(c: Candidate) -> int:
    """Lower is better: MIT/Apache, then other friendly, then ok_with_care, then restricted."""
    if not c.license_spdx:
        return 3
    key = c.license_spdx.lower().replace("_", "-")
    if key in PREFERRED_COMMERCIAL_LICENSES:
        return 0
    if c.license_tier == "friendly":
        return 1
    if c.license_tier == "ok_with_care":
        return 2
    return 3


def _is_lora_candidate(c: Candidate) -> bool:
    return c.category == LORA_SECTION


def _lora_rank_score(c: Candidate) -> int:
    score, _ = lora_score(c.full_name, c.description, [])
    return score


def select_for_pr(candidates: list[Candidate], stats: RunStats) -> list[Candidate]:
    """Rank by ToC fit, then confidence; cap per README section.

    Reserves Commercial OK, Pipelines, LoRA, Local, Latency, Conditioning,
    Model Types, then Audio|Music|Speech > Model.
    """
    ranked = sorted(
        candidates,
        key=lambda c: (-c.category_score, -c.confidence, -c.stars),
    )
    commercial = sorted(
        [c for c in ranked if _is_commercial_ok_candidate(c)],
        key=lambda c: (
            _preferred_license_rank(c),
            -c.stars,
            -c.pushed_at.timestamp(),
            -c.confidence,
        ),
    )
    pipelines = sorted(
        [c for c in ranked if _is_pipeline_candidate(c)],
        key=lambda c: (
            -c.stars,
            -c.pushed_at.timestamp(),
            -_pipeline_rank_score(c),
            -c.confidence,
        ),
    )
    loras = sorted(
        [c for c in ranked if _is_lora_candidate(c)],
        key=lambda c: (
            -c.stars,
            -c.pushed_at.timestamp(),
            -_lora_rank_score(c),
            -c.confidence,
        ),
    )
    locals_ = sorted(
        [c for c in ranked if _is_local_candidate(c)],
        key=lambda c: (
            -c.stars,
            -c.pushed_at.timestamp(),
            -_local_rank_score(c),
            -c.confidence,
        ),
    )
    latency = sorted(
        [c for c in ranked if _is_latency_candidate(c)],
        key=lambda c: (
            -_latency_rank_key(c)[0],
            -_latency_rank_key(c)[1],
            -_latency_rank_key(c)[2],
            -c.confidence,
        ),
    )
    conditioning = sorted(
        [c for c in ranked if _is_conditioning_candidate(c)],
        key=lambda c: (-c.stars, -c.pushed_at.timestamp(), -c.confidence),
    )
    model_types = sorted(
        [c for c in ranked if _is_model_type_candidate(c)],
        key=lambda c: (-c.stars, -c.pushed_at.timestamp(), -c.confidence),
    )
    models = sorted(
        [c for c in ranked if _is_model_candidate(c)],
        key=lambda c: (
            -c.stars,
            -c.pushed_at.timestamp(),
            -_production_app_score(c),
            -c.category_score,
            -c.confidence,
        ),
    )

    selected: list[Candidate] = []
    per_section: dict[tuple[str, str], int] = {}
    selected_names: set[str] = set()

    def try_add(c: Candidate) -> bool:
        if c.full_name in selected_names:
            return False
        if len(selected) >= MAX_PR_ENTRIES:
            return False
        count = per_section.get(c.category, 0)
        if count >= MAX_PER_SECTION:
            stats.skipped.append(
                f"{c.full_name} — section cap "
                f"({c.category[0]} > {c.category[1]} already has {MAX_PER_SECTION})"
            )
            return False
        per_section[c.category] = count + 1
        selected.append(c)
        selected_names.add(c.full_name)
        return True

    # 1) Seed Commercial OK (featured demos; all licenses labeled).
    commercial_added = 0
    for c in commercial:
        if commercial_added >= MIN_COMMERCIAL_OK_PR_SLOTS:
            break
        if try_add(c):
            commercial_added += 1

    # 2) Seed Pipelines (emerging + popular AI audio pipelines).
    pipeline_added = 0
    for c in pipelines:
        if pipeline_added >= MIN_PIPELINE_PR_SLOTS:
            break
        if try_add(c):
            pipeline_added += 1

    # 3) Seed LoRA (popular + emerging audio LoRA / PEFT).
    lora_added = 0
    for c in loras:
        if lora_added >= MIN_LORA_PR_SLOTS:
            break
        if try_add(c):
            lora_added += 1

    # 4) Seed Local (on-device / macOS / MLX / resource-constrained).
    local_added = 0
    for c in locals_:
        if local_added >= MIN_LOCAL_PR_SLOTS:
            break
        if try_add(c):
            local_added += 1

    # 5) Seed Latency (realtime vs non-realtime); prefer both modes.
    latency_added = 0
    realtime_pool = [c for c in latency if c.category == LATENCY_REALTIME_SECTION]
    non_realtime_pool = [
        c for c in latency if c.category == LATENCY_NON_REALTIME_SECTION
    ]
    for pool in (realtime_pool, non_realtime_pool):
        if latency_added >= MIN_LATENCY_PR_SLOTS:
            break
        for c in pool:
            if try_add(c):
                latency_added += 1
                break
    for c in latency:
        if latency_added >= MIN_LATENCY_PR_SLOTS:
            break
        if try_add(c):
            latency_added += 1

    # 6) Seed Conditioning (adapters + signals); prefer both kinds.
    conditioning_added = 0
    adapter_pool = [
        c for c in conditioning if c.category == CONDITIONING_ADAPTERS_SECTION
    ]
    signal_pool = [
        c for c in conditioning if c.category == CONDITIONING_SIGNALS_SECTION
    ]
    for pool in (adapter_pool, signal_pool):
        if conditioning_added >= MIN_CONDITIONING_PR_SLOTS:
            break
        for c in pool:
            if try_add(c):
                conditioning_added += 1
                break
    for c in conditioning:
        if conditioning_added >= MIN_CONDITIONING_PR_SLOTS:
            break
        if try_add(c):
            conditioning_added += 1

    # 7) Seed Model Types (diffusion / AR / flow / …).
    model_type_added = 0
    for c in model_types:
        if model_type_added >= MIN_MODEL_TYPE_PR_SLOTS:
            break
        if try_add(c):
            model_type_added += 1

    # 8) Seed Audio|Music|Speech > Model band.
    model_added = 0
    for c in models:
        if model_added >= MIN_MODEL_PR_SLOTS:
            break
        if try_add(c):
            model_added += 1

    # 9) Fill remaining slots with the overall ranked list.
    for c in ranked:
        if len(selected) >= MAX_PR_ENTRIES:
            break
        try_add(c)

    # Order: Commercial OK → Pipelines → LoRA → Local → Latency →
    # Conditioning → Model Types → models → others.
    def _band(c: Candidate) -> int:
        if _is_commercial_ok_candidate(c):
            return 0
        if _is_pipeline_candidate(c):
            return 1
        if _is_lora_candidate(c):
            return 2
        if _is_local_candidate(c):
            return 3
        if _is_latency_candidate(c):
            return 4
        if _is_conditioning_candidate(c):
            return 5
        if _is_model_type_candidate(c):
            return 6
        if _is_model_candidate(c):
            return 7
        return 8

    selected.sort(
        key=lambda c: (
            _band(c),
            _preferred_license_rank(c) if _is_commercial_ok_candidate(c) else 0,
            (-_latency_rank_key(c)[0], -_latency_rank_key(c)[1], -_latency_rank_key(c)[2])
            if _is_latency_candidate(c)
            else (0.0, 0.0, 0.0),
            -c.stars if _band(c) in {0, 1, 2, 3, 5, 6, 7} else 0,
            -c.pushed_at.timestamp() if _band(c) in {0, 1, 2, 3, 5, 6, 7} else 0,
            -c.category_score,
            -c.confidence,
            -c.stars,
        )
    )
    return selected


def collect_candidates(existing: set[str], rejected: set[str], stats: RunStats) -> list[Candidate]:
    seen: set[str] = set()
    candidates: list[Candidate] = []

    for query in parse_queries():
        log(f"Search query: {query}")
        try:
            items = search_repositories(query)
        except RuntimeError as exc:
            stats.skipped.append(f"query failed — {exc}")
            continue

        if not items:
            stats.skipped.append(f"query returned 0 results — {query[:60]}")
            continue

        for repo in items:
            if len(seen) >= MAX_CANDIDATES:
                break
            if repo.get("fork"):
                stats.skipped.append(f"{repo.get('full_name')} — fork")
                continue
            if repo.get("archived"):
                stats.skipped.append(f"{repo.get('full_name')} — archived")
                continue

            full_name = repo["full_name"]
            html_url = repo["html_url"].rstrip("/")
            if full_name in seen:
                continue
            seen.add(full_name)
            stats.scanned += 1

            if is_duplicate(full_name, html_url, existing):
                stats.skipped.append(f"{full_name} — duplicate of README entry")
                continue
            if is_duplicate(full_name, html_url, rejected):
                stats.skipped.append(f"{full_name} — rejected list")
                continue

            description = (repo.get("description") or "").strip()
            topics = repo.get("topics") or []
            if len(description) < MIN_DESCRIPTION_LEN:
                stats.skipped.append(
                    f"{full_name} — description too short "
                    f"({len(description)} < {MIN_DESCRIPTION_LEN})"
                )
                continue

            bad = negative_hit(full_name, description, topics)
            if bad:
                stats.skipped.append(f"{full_name} — negative keyword ({bad})")
                continue

            category, category_score = categorize(
                full_name,
                description,
                topics,
            )
            if category_score < MIN_CATEGORY_SCORE:
                stats.skipped.append(
                    f"{full_name} — weak ToC fit "
                    f"({category[0]} > {category[1]}, score {category_score} "
                    f"< {MIN_CATEGORY_SCORE})"
                )
                continue

            spdx = repo_license_spdx(repo)
            tier = license_tier(spdx)
            arch, _, _ = classify_model_arch(full_name, description, topics)
            # Featured bands: Pipelines → LoRA → Local → Latency →
            # Conditioning → Model Types → Commercial OK.
            if should_route_pipeline(full_name, description, topics, category):
                category = PIPELINES_SECTION
                category_score = max(category_score, MIN_CATEGORY_SCORE)
            elif should_route_lora(full_name, description, topics, category):
                category = LORA_SECTION
                category_score = max(category_score, MIN_CATEGORY_SCORE)
            elif should_route_local(full_name, description, topics, category):
                category = LOCAL_SECTION
                category_score = max(category_score, MIN_CATEGORY_SCORE)
            else:
                latency_section = should_route_latency(
                    full_name, description, topics, category
                )
                conditioning_section = should_route_conditioning(
                    full_name, description, topics, category
                )
                model_type_section = should_route_model_type(
                    full_name, description, topics, category
                )
                if latency_section:
                    category = latency_section
                    category_score = max(category_score, MIN_CATEGORY_SCORE)
                elif conditioning_section:
                    category = conditioning_section
                    category_score = max(category_score, MIN_CATEGORY_SCORE)
                elif model_type_section:
                    category = model_type_section
                    category_score = max(category_score, MIN_CATEGORY_SCORE)
                elif should_route_commercial_ok(category, topics, tier):
                    category = COMMERCIAL_OK_SECTION
                    category_score = max(category_score, MIN_CATEGORY_SCORE)

            confidence, rationale = score_repo(repo, category, category_score)

            if confidence < HIGH_QUALITY_THRESHOLD:
                stats.skipped.append(
                    f"{full_name} — confidence {confidence} (< {HIGH_QUALITY_THRESHOLD})"
                )
                continue

            created_raw = repo.get("created_at")
            created_at = None
            if created_raw:
                created_at = datetime.fromisoformat(
                    created_raw.replace("Z", "+00:00")
                )

            candidates.append(
                Candidate(
                    full_name=full_name,
                    html_url=html_url,
                    description=description,
                    stars=repo.get("stargazers_count", 0),
                    pushed_at=datetime.fromisoformat(
                        (repo.get("pushed_at") or datetime.now(timezone.utc).isoformat()).replace(
                            "Z", "+00:00"
                        )
                    ),
                    category=category,
                    category_score=category_score,
                    confidence=confidence,
                    rationale=rationale,
                    license_spdx=spdx,
                    license_tier=tier,
                    forks=int(repo.get("forks_count") or 0),
                    created_at=created_at,
                    model_arch=arch if arch != "unknown" else "unknown",
                )
            )

        if len(seen) >= MAX_CANDIDATES:
            break

    return select_for_pr(candidates, stats)


def format_readme_line(candidate: Candidate) -> str:
    name = candidate.full_name.split("/")[-1]
    desc = candidate.description.rstrip(".")
    if _is_commercial_ok_candidate(candidate):
        ann = format_license_annotation(
            candidate.license_spdx, candidate.license_tier
        )
        return f"- [{name}]({candidate.html_url}) ({ann}): {desc}"
    if _is_local_candidate(candidate):
        hw = infer_local_hw(candidate.full_name, candidate.description)
        bits = [hw["accel"], hw["os"]]
        if hw["ram"] != "unknown":
            bits.append(hw["ram"])
        ann = " · ".join(bits)
        return f"- [{name}]({candidate.html_url}) ({ann}): {desc}"
    if _is_latency_candidate(candidate):
        mode = candidate.category[1]
        accel = infer_accel_label(candidate.full_name, candidate.description)
        vel = star_velocity(candidate.stars, candidate.created_at)
        ann = (
            f"{mode} · {accel} · ★{candidate.stars} · "
            f"{vel:.2f}★/d · ƒ{candidate.forks}"
        )
        return f"- [{name}]({candidate.html_url}) ({ann}): {desc}"
    if _is_conditioning_candidate(candidate):
        kind = candidate.category[1]
        return f"- [{name}]({candidate.html_url}) ({kind}): {desc}"
    if _is_model_type_candidate(candidate):
        arch = candidate.category[1]
        return f"- [{name}]({candidate.html_url}) ({arch}): {desc}"
    return f"- [{name}]({candidate.html_url}): {desc}"


def insert_readme_entries(readme: str, entries: list[tuple[tuple[str, str], str]]) -> str:
    lines = readme.splitlines(keepends=True)
    output = list(lines)

    # Insert from bottom to top so indices stay valid.
    grouped: dict[tuple[str, str], list[str]] = {}
    for category, line in entries:
        grouped.setdefault(category, []).append(line)

    for category in sorted(grouped.keys(), key=lambda c: (c[0], c[1]), reverse=True):
        domain, subsection = category
        new_lines = [ln + "\n" for ln in grouped[category]]
        insert_at = find_section_insert_index(output, domain, subsection)
        output[insert_at:insert_at] = new_lines

    return "".join(output)


def find_section_insert_index(lines: list[str], domain: str, subsection: str) -> int:
    in_domain = False
    in_section = False
    for i, line in enumerate(lines):
        stripped = line.rstrip("\n")
        if stripped == f"# {domain}":
            in_domain = True
            in_section = False
            continue
        if not in_domain:
            continue
        if stripped == f"## {subsection}":
            in_section = True
            continue
        if in_section and (stripped.startswith("## ") or stripped.startswith("# ")):
            return i
    if in_section:
        return len(lines)
    raise ValueError(f"README section not found: {domain} > {subsection}")


def close_open_bot_prs() -> None:
    owner, repo = os.environ["GITHUB_REPOSITORY"].split("/")
    pulls = github_request(f"/repos/{owner}/{repo}/pulls?state=open&per_page=100")
    for pr in pulls:
        head = pr.get("head", {}).get("ref", "")
        if head.startswith(BOT_BRANCH_PREFIX):
            num = pr["number"]
            log(f"Closing open bot PR #{num} ({head})")
            github_request(
                f"/repos/{owner}/{repo}/pulls/{num}",
                method="PATCH",
                body={"state": "closed"},
            )


def _md_cell(text: str, max_len: int = 160) -> str:
    """Sanitize text for a single markdown table cell."""
    cleaned = " ".join((text or "").split())
    if len(cleaned) > max_len:
        cleaned = cleaned[: max_len - 1].rstrip() + "…"
    return cleaned.replace("|", "\\|")


def _sort_models_latest_popular(models: list[Candidate]) -> list[Candidate]:
    """Order models for the dedicated PR section: popular, then recently pushed."""
    return sorted(
        models,
        key=lambda c: (
            -c.stars,
            -c.pushed_at.timestamp(),
            -_production_app_score(c),
            -c.confidence,
        ),
    )


def build_pr_body(run_date: str, stats: RunStats, candidates: list[Candidate]) -> str:
    commercial = sorted(
        [c for c in candidates if _is_commercial_ok_candidate(c)],
        key=lambda c: (
            _preferred_license_rank(c),
            -c.stars,
            -c.pushed_at.timestamp(),
        ),
    )
    pipelines = sorted(
        [c for c in candidates if _is_pipeline_candidate(c)],
        key=lambda c: (
            -c.stars,
            -c.pushed_at.timestamp(),
            -_pipeline_rank_score(c),
        ),
    )
    loras = sorted(
        [c for c in candidates if _is_lora_candidate(c)],
        key=lambda c: (
            -c.stars,
            -c.pushed_at.timestamp(),
            -_lora_rank_score(c),
        ),
    )
    locals_ = sorted(
        [c for c in candidates if _is_local_candidate(c)],
        key=lambda c: (
            -c.stars,
            -c.pushed_at.timestamp(),
            -_local_rank_score(c),
        ),
    )
    latency = sorted(
        [c for c in candidates if _is_latency_candidate(c)],
        key=lambda c: (
            -_latency_rank_key(c)[0],
            -_latency_rank_key(c)[1],
            -_latency_rank_key(c)[2],
        ),
    )
    conditioning = sorted(
        [c for c in candidates if _is_conditioning_candidate(c)],
        key=lambda c: (-c.stars, -c.pushed_at.timestamp()),
    )
    model_types = sorted(
        [c for c in candidates if _is_model_type_candidate(c)],
        key=lambda c: (-c.stars, -c.pushed_at.timestamp()),
    )
    models = _sort_models_latest_popular(
        [c for c in candidates if _is_model_candidate(c)]
    )
    # Keep/Review: everything else (excludes featured bands).
    others = [
        c
        for c in candidates
        if not _is_commercial_ok_candidate(c)
        and not _is_pipeline_candidate(c)
        and not _is_lora_candidate(c)
        and not _is_local_candidate(c)
        and not _is_latency_candidate(c)
        and not _is_conditioning_candidate(c)
        and not _is_model_type_candidate(c)
        and not _is_model_candidate(c)
    ]
    keep = [c for c in others if c.confidence >= KEEP_THRESHOLD]
    review = [c for c in others if c.confidence < KEEP_THRESHOLD]

    lines = [
        "## Summary",
        f"- Run date: {run_date}",
        f"- Candidates scanned: {stats.scanned}",
        f"- High-quality (≥{HIGH_QUALITY_THRESHOLD}): {len(candidates)}",
        f"- Commercial OK (featured demos, licenses labeled): {len(commercial)} "
        f"(reserved up to {MIN_COMMERCIAL_OK_PR_SLOTS})",
        f"- Pipelines (AI audio pipelines): {len(pipelines)} "
        f"(reserved up to {MIN_PIPELINE_PR_SLOTS})",
        f"- LoRA (audio adapters): {len(loras)} "
        f"(reserved up to {MIN_LORA_PR_SLOTS})",
        f"- Local (on-device / macOS / MLX): {len(locals_)} "
        f"(reserved up to {MIN_LOCAL_PR_SLOTS})",
        f"- Latency (realtime vs non-realtime): {len(latency)} "
        f"(reserved up to {MIN_LATENCY_PR_SLOTS})",
        f"- Conditioning (adapters / signals): {len(conditioning)} "
        f"(reserved up to {MIN_CONDITIONING_PR_SLOTS})",
        f"- Model Types (diffusion / AR / flow / …): {len(model_types)} "
        f"(reserved up to {MIN_MODEL_TYPE_PR_SLOTS})",
        f"- Latest & popular models (Audio|Music|Speech > Model): {len(models)} "
        f"(reserved up to {MIN_MODEL_PR_SLOTS})",
        f"- Keep (≥{KEEP_THRESHOLD}): {len(keep)} · Review ({HIGH_QUALITY_THRESHOLD}–{KEEP_THRESHOLD - 1}): {len(review)}",
        f"- PR opened because {len(candidates)} ≥ {PR_THRESHOLD}",
        f"- Section cap: ≤{MAX_PER_SECTION} per Domain > Subsection",
        "",
        "**This PR is proposal-only. Do not auto-merge.**",
        "",
    ]

    def append_table(title: str, rows: list[Candidate]) -> None:
        lines.extend([f"## {title}", ""])
        if not rows:
            lines.extend(["_None._", ""])
            return
        lines.extend(
            [
                "| Repo | Conf | ToC | Category | Description | Rationale |",
                "|------|------|-----|----------|-------------|-----------|",
            ]
        )
        for c in rows:
            cat = f"{c.category[0]} > {c.category[1]}"
            lines.append(
                f"| [{c.full_name}]({c.html_url}) | {c.confidence} | {c.category_score} | "
                f"{cat} | {_md_cell(c.description)} | {_md_cell(c.rationale, 120)} |"
            )
        lines.append("")

    lines.extend(
        [
            "## Commercial OK — featured demos",
            "",
            "Models for featured demos. **All licenses included** and labeled: "
            "Commercial OK (MIT/Apache/BSD/…), OK with care (CC-BY/MPL/LGPL), "
            "Restricted (GPL/AGPL/NC/SA/unknown). Prefer **MIT / Apache-2.0** in "
            "ranking. Repo license ≠ weights — verify weight terms. Ordered by "
            "license preference, then stars.",
            "",
        ]
    )
    if not commercial:
        lines.extend(["_None in this run._", ""])
    else:
        lines.extend(
            [
                "| Repo | License | Tier | Stars | Updated | Conf | Description |",
                "|------|---------|------|------:|---------|------|-------------|",
            ]
        )
        for c in commercial:
            lines.append(
                f"| [{c.full_name}]({c.html_url}) | {c.license_spdx or '—'} | "
                f"{license_tier_label(c.license_tier)} | {c.stars} | "
                f"{c.pushed_at.date().isoformat()} | {c.confidence} | "
                f"{_md_cell(c.description)} |"
            )
        lines.append("")

    lines.extend(
        [
            "## Pipelines — AI audio pipelines",
            "",
            "Emerging and popular repos that chain or orchestrate AI audio models "
            "for real-world use: speech agents, **music creation**, **sound "
            "production**, **film**, **gaming**, **realtime**, meeting tools, and "
            "end-to-end studios. Ordered by **stars** then **last push**.",
            "",
        ]
    )
    if not pipelines:
        lines.extend(["_None in this run._", ""])
    else:
        lines.extend(
            [
                "| Repo | Stars | Updated | Conf | Description |",
                "|------|------:|---------|------|-------------|",
            ]
        )
        for c in pipelines:
            lines.append(
                f"| [{c.full_name}]({c.html_url}) | {c.stars} | "
                f"{c.pushed_at.date().isoformat()} | {c.confidence} | "
                f"{_md_cell(c.description)} |"
            )
        lines.append("")

    lines.extend(
        [
            "## LoRA — AI audio adapters",
            "",
            "Popular and emerging **LoRA / PEFT** adapters and fine-tunes for AI "
            "audio, speech, and music applications. Ordered by **stars** then "
            "**last push**.",
            "",
        ]
    )
    if not loras:
        lines.extend(["_None in this run._", ""])
    else:
        lines.extend(
            [
                "| Repo | Stars | Updated | Conf | Description |",
                "|------|------:|---------|------|-------------|",
            ]
        )
        for c in loras:
            lines.append(
                f"| [{c.full_name}]({c.html_url}) | {c.stars} | "
                f"{c.pushed_at.date().isoformat()} | {c.confidence} | "
                f"{_md_cell(c.description)} |"
            )
        lines.append("")

    lines.extend(
        [
            "## Local — on-device / macOS / resource-constrained",
            "",
            "AI **audio / video / multimodal** models and runtimes feasible on "
            "**local** hardware (no cloud farm): macOS, Apple Silicon / **MLX**, "
            "CPU/quantized, consumer GPU. HW fields are **heuristic** from the "
            "GitHub description/topics — verify against each repo README. Ordered "
            "by **stars** then **last push**.",
            "",
        ]
    )
    if not locals_:
        lines.extend(["_None in this run._", ""])
    else:
        lines.extend(
            [
                "| Repo | Stars | Accel | OS | Min HW | RAM | Disk | Description |",
                "|------|------:|-------|----|--------|-----|------|-------------|",
            ]
        )
        for c in locals_:
            hw = infer_local_hw(c.full_name, c.description)
            lines.append(
                f"| [{c.full_name}]({c.html_url}) | {c.stars} | "
                f"{hw['accel']} | {hw['os']} | {_md_cell(hw['min_hw'], 40)} | "
                f"{hw['ram']} | {hw['disk']} | {_md_cell(c.description)} |"
            )
        lines.append("")

    lines.extend(
        [
            "## Latency — realtime vs non-realtime models",
            "",
            "Open-source **audio / music / speech** models labeled **Realtime** or "
            "**Non-realtime**. Ranked by **stars → stars/days-since-release (★/day) → "
            "forks**. Accel is heuristic (**CUDA only** vs **MLX-compatible**) from "
            "description/topics — verify each README.",
            "",
        ]
    )
    if not latency:
        lines.extend(["_None in this run._", ""])
    else:
        lines.extend(
            [
                "| Repo | Mode | Stars | ★/day | Forks | Accel | Description |",
                "|------|------|------:|------:|------:|-------|-------------|",
            ]
        )
        for c in latency:
            vel = star_velocity(c.stars, c.created_at)
            accel = infer_accel_label(c.full_name, c.description)
            lines.append(
                f"| [{c.full_name}]({c.html_url}) | {c.category[1]} | {c.stars} | "
                f"{vel:.2f} | {c.forks} | {accel} | {_md_cell(c.description)} |"
            )
        lines.append("")

    lines.extend(
        [
            "## Conditioning — adapters & control signals",
            "",
            "Conditioning / control for audio-music-speech models: **Adapters** "
            "(ControlNet, T2I-Adapter, IP-Adapter, or audio counterparts) and "
            "**Signals** (chroma, structure, captions, melody/MIDI, reference audio). "
            "Ordered by **stars** then **last push**.",
            "",
        ]
    )
    if not conditioning:
        lines.extend(["_None in this run._", ""])
    else:
        lines.extend(
            [
                "| Repo | Kind | Stars | Updated | Description |",
                "|------|------|------:|---------|-------------|",
            ]
        )
        for c in conditioning:
            lines.append(
                f"| [{c.full_name}]({c.html_url}) | {c.category[1]} | {c.stars} | "
                f"{c.pushed_at.date().isoformat()} | {_md_cell(c.description)} |"
            )
        lines.append("")

    lines.extend(
        [
            "## Model Types — architecture families",
            "",
            "Open-source audio/music/speech models organized by architecture: "
            "**Diffusion**, **Autoregressive**, **Flow**, **GAN**, **Codec**, "
            "**Other**. Ordered by **stars** then **last push**.",
            "",
        ]
    )
    if not model_types:
        lines.extend(["_None in this run._", ""])
    else:
        lines.extend(
            [
                "| Repo | Type | Stars | Updated | Description |",
                "|------|------|------:|---------|-------------|",
            ]
        )
        for c in model_types:
            lines.append(
                f"| [{c.full_name}]({c.html_url}) | {c.category[1]} | {c.stars} | "
                f"{c.pushed_at.date().isoformat()} | {_md_cell(c.description)} |"
            )
        lines.append("")

    # Dedicated latest + popular models band (stars + recency called out).
    lines.extend(
        [
            "## Latest & popular models (Audio / Music / Speech)",
            "",
            "Open-source **Audio**, **Music**, and **Speech** foundation / pretrained "
            "models from this run, ordered by **stars** then **last push**. Soft "
            "preference for music / film / gaming / new media production upside.",
            "",
        ]
    )
    if not models:
        lines.extend(["_None in this run._", ""])
    else:
        lines.extend(
            [
                "| Repo | Stars | Updated | Conf | Category | Description |",
                "|------|------:|---------|------|----------|-------------|",
            ]
        )
        for c in models:
            cat = f"{c.category[0]} > {c.category[1]}"
            lines.append(
                f"| [{c.full_name}]({c.html_url}) | {c.stars} | "
                f"{c.pushed_at.date().isoformat()} | {c.confidence} | {cat} | "
                f"{_md_cell(c.description)} |"
            )
        lines.append("")

    append_table(f"Keep (confidence ≥{KEEP_THRESHOLD})", keep)
    append_table(
        f"Review (confidence {HIGH_QUALITY_THRESHOLD}–{KEEP_THRESHOLD - 1})",
        review,
    )

    lines.extend(["### Entry details", ""])
    for i, c in enumerate(candidates, 1):
        cat = f"{c.category[0]} > {c.category[1]}"
        band = "Keep" if c.confidence >= KEEP_THRESHOLD else "Review"
        license_line = (
            f"- **License:** "
            f"{format_license_annotation(c.license_spdx, c.license_tier)}"
        )
        lines.extend(
            [
                f"#### {i}. [{c.full_name}]({c.html_url}) — **{c.confidence}** ({band}) — `{cat}`",
                f"- **Description:** {c.description}",
                f"- **Why:** {c.rationale}",
                license_line,
                f"- **ToC score:** {c.category_score}",
                f"- **Impact:** {c.stars} stars; updated {c.pushed_at.date().isoformat()}",
                f"- **Dedupe:** {c.dedupe_note}",
                "",
            ]
        )
    if stats.skipped:
        lines.extend(["## Skipped", ""])
        lines.extend(f"- {item}" for item in stats.skipped[:50])
    return "\n".join(lines)


def git(*args: str) -> None:
    subprocess.run(["git", *args], check=True)


def create_pr(branch: str, title: str, body: str) -> None:
    owner, repo = os.environ["GITHUB_REPOSITORY"].split("/")
    try:
        result = github_request(
            f"/repos/{owner}/{repo}/pulls",
            method="POST",
            body={
                "title": title,
                "head": branch,
                "base": "main",
                "body": body,
            },
        )
        log(f"Opened PR #{result['number']}: {result['html_url']}")
    except RuntimeError as exc:
        if "403" not in str(exc):
            raise
        compare = f"https://github.com/{owner}/{repo}/compare/main...{branch}?expand=1"
        log("ERROR: GitHub Actions is not permitted to create pull requests.")
        log("Enable: Settings → Actions → General → Workflow permissions")
        log("      → Allow GitHub Actions to create and approve pull requests")
        log(f"Branch pushed — open a PR manually: {compare}")
        raise SystemExit(1) from exc


def write_pr_artifacts(branch: str, title: str, body: str) -> None:
    """Write PR metadata for a follow-up workflow step (survives on runner)."""
    temp = Path(os.environ.get("RUNNER_TEMP", "."))
    temp.mkdir(parents=True, exist_ok=True)
    (temp / "scout-pr-body.md").write_text(body, encoding="utf-8")
    (temp / "scout-pr-branch.txt").write_text(branch, encoding="utf-8")
    (temp / "scout-pr-title.txt").write_text(title, encoding="utf-8")
    log(f"PR artifacts written to {temp}")


def main() -> int:
    if not README_PATH.exists():
        log("README.md not found")
        return 1

    readme = README_PATH.read_text(encoding="utf-8")
    existing = load_existing_repo_keys(readme)
    rejected = load_rejected_keys()
    stats = RunStats()
    candidates = collect_candidates(existing, rejected, stats)

    log(f"Candidates scanned: {stats.scanned}")
    log(f"High-quality candidates: {len(candidates)}")
    if len(candidates) < PR_THRESHOLD:
        log("Threshold not met — exiting without PR")
        if stats.skipped:
            log("Skipped summary:")
            for item in stats.skipped[:30]:
                log(f"  - {item}")
        return 0

    run_date = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    branch = f"{BOT_BRANCH_PREFIX}{run_date}"

    close_open_bot_prs()

    entries = [(c.category, format_readme_line(c)) for c in candidates]
    updated_readme = insert_readme_entries(readme, entries)
    README_PATH.write_text(updated_readme, encoding="utf-8")

    git("config", "user.name", "github-actions[bot]")
    git("config", "user.email", "41898282+github-actions[bot]@users.noreply.github.com")
    git("checkout", "-B", branch)
    git("add", str(README_PATH))
    git(
        "commit",
        "-m",
        f"Daily candidates: {run_date} ({len(candidates)} entries, conf >={HIGH_QUALITY_THRESHOLD})",
    )
    git("push", "--force", "origin", branch)

    title = f"Daily candidates: {run_date} ({len(candidates)} entries, conf ≥{HIGH_QUALITY_THRESHOLD})"
    body = build_pr_body(run_date, stats, candidates)
    write_pr_artifacts(branch, title, body)

    if os.environ.get("SCOUT_SKIP_PR") == "1":
        log("SCOUT_SKIP_PR=1 — branch pushed; PR step runs in workflow")
        return 0

    create_pr(branch, title, body)
    return 0


if __name__ == "__main__":
    sys.exit(main())
