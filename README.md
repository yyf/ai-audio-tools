# ai-audio-tools

Community list of **open-source** AI tools, models, and datasets for audio, music, and speech.

## Table of Contents

- [Contribute](#contribute)
- [Pipelines](#pipelines)
  - [Applications](#applications)
- [LoRA](#lora)
  - [Applications](#applications-1)
- [Local](#local)
  - [Model](#model)
  - [MacBook Pro M1](#macbook-pro-m1)
  - [MacBook Pro M5 Pro / M5 Max](#macbook-pro-m5-pro--m5-max)
  - [Mac mini (M1, 2020)](#mac-mini-m1-2020)
  - [Mac mini M6 / M5 Pro](#mac-mini-m6--m5-pro)
- [Latency](#latency)
  - [Realtime](#realtime)
  - [Non-realtime](#non-realtime)
- [Conditioning](#conditioning)
  - [Adapters](#adapters)
  - [Signals](#signals)
- [Model Types](#model-types)
  - [Diffusion](#diffusion)
  - [Autoregressive](#autoregressive)
  - [Flow](#flow)
  - [GAN](#gan)
  - [Codec](#codec)
  - [Other](#other)
- [Audio](#audio)
  - [Benchmark](#benchmark)
  - [Dataset](#dataset)
  - [Annotation](#annotation)
  - [Model](#model-1)
  - [Security](#security)
  - [Framework](#framework)
- [Music](#music)
  - [Model](#model-2)
  - [Benchmark](#benchmark-1)
  - [Analysis](#analysis)
  - [Production](#production)
  - [Generation](#generation)
- [Speech](#speech)
  - [Model](#model-3)
  - [Benchmark](#benchmark-2)
  - [Recognition](#recognition)
  - [Production](#production-1)
  - [Synthesis](#synthesis)

# Contribute

Edit this README and open a pull request. Prefer open-source projects with a clear license and a short, concrete description.

# Pipelines

Emerging and popular AI audio pipelines that chain or orchestrate models for real-world use — voice agents, music creation, sound production, film, gaming, realtime, meeting tools, and end-to-end studios.

## Applications

- [dograh](https://github.com/dograh-hq/dograh): Open source voice AI platform. Self-hosted alternative to Vapi and Retell. On Prem, BYOK across Speech to Speech or LLM/STT/TTS, with a visual workflow builder, MCP native and telephony support
- [OpenVoiceUI](https://github.com/MCERQUA/OpenVoiceUI): Voice-powered AI assistant platform — connect any LLM, any TTS, with a live web canvas, music generation, and agent orchestration using openclaw. Install: npx openvoiceui setup
- [pipecat](https://github.com/pipecat-ai/pipecat): Open Source framework for voice and multimodal conversational AI
- [sglang-omni](https://github.com/sgl-project/sglang-omni): SGLang-Omni is a high-performance serving framework for audio models (TTS, ASR) and unified multimodal models
- [voice-ai](https://github.com/rapidaai/voice-ai): Rapida is an open-source, end-to-end voice AI orchestration platform for building real-time conversational voice agents with audio streaming, STT, TTS, VAD, multi-channel integration, agent state management, and observability
- [voiceblender](https://github.com/VoiceBlender/voiceblender): A programmable Voice AI platform: SIP and WebRTC call control, multi-party mixing, recording, TTS/STT, and pluggable AI agents (ElevenLabs, VAPI, Pipecat, Deepgram) — all driven through a REST API, webhooks, and a WebSocket event stream

- [skills](https://github.com/scenario-labs/skills): Skills that teach AI agents to make production-ready images, video, audio, and 3D through the Scenario MCP: pick the right model, price before spending, keep characters and brands consistent. Plus expert tools that drive Blender, Maya, ZBrush, 3ds Max, Photoshop, After Effects, Unreal, Unity, Godot, and Roblox Studio
# LoRA

Popular and emerging LoRA / PEFT adapters and fine-tunes for AI audio, speech, and music applications. Daily scout fills this section when matches appear.

## Applications

- [ACE-Step-1.5](https://github.com/ace-step/ACE-Step-1.5): open-source music foundation model with built-in Gradio LoRA / LoKR training (~8 songs, ~12 GB VRAM) and runtime DiT/planner adapter loading (MIT)
- [acestep-mlx-trainer](https://github.com/itsuzef/acestep-mlx-trainer): third-party LoRA and LoKr training for ACE-Step 1.5 Base 2B and XL Base using MLX on Apple Silicon; preprocessing still uses PyTorch (MIT code)
- [audio.cpp](https://github.com/0xShug0/audio.cpp): pure C++ ggml audio inference runtime supporting PEFT LoRA adapters with per-session scaling for Audio Flamingo, Qwen3-TTS/ASR, Fish Audio S2 Pro, CosyVoice3, and F5-TTS
- [chatterbox-finetuning](https://github.com/gokhaneraslan/chatterbox-finetuning): modular LoRA and full fine-tuning toolkit for Resemble AI Chatterbox (Nano, Turbo, Standard) across 23 languages with tokenizer extension and audio-sample checkpoints (Apache-2.0)
- [Fish-Audio](https://github.com/fishaudio/fish-speech): official LoRA fine-tuning (`text2semantic`) and weight merging for voice/style adaptation (check Fish Audio Research License)
- [GPT-SoVITS](https://github.com/RVC-Boss/GPT-SoVITS): few-shot TTS and voice cloning with LoRA fine-tuning support (including v3/v4 CFM LoRA)
- [HOT-Step-CPP](https://github.com/scragnog/HOT-Step-CPP): C++/GGML local music studio with native LoRA / LoKr adapter training and runtime stacking (ACE-Step 1.5, YuE2, HeartMuLa, Stable Audio 3 DoRA)
- [index-tts-lora](https://github.com/asr-pub/index-tts-lora): LoRA fine-tuning for IndexTTS supporting single- and multi-speaker prosody and naturalness adaptation (Apache-2.0)
- [LoRAW](https://github.com/NeuralNotW0rk/LoRAW): experimental LoRA and ReLoRA implementation for `stable-audio-tools` / Stable Audio Open (MIT)
- [mlx-tune](https://github.com/ARahim3/mlx-tune): Apple Silicon MLX LoRA/PEFT fine-tuning (Unsloth-compatible API) supporting TTS (Orpheus, OuteTTS, Spark-TTS, Sesame CSM, Qwen3-TTS), STT (Whisper, Moonshine, Qwen3-ASR, Canary, Voxtral, Parakeet TDT), and Gemma 4 Audio (Apache-2.0)
- [musicgen-dreamboothing](https://github.com/ylacombe/musicgen-dreamboothing): lightweight PEFT LoRA / DreamBooth fine-tuning for MusicGen and MusicGen-Melody on consumer GPUs (Apache-2.0 code; base MusicGen weights CC-BY-NC 4.0)
- [Orpheus-TTS](https://github.com/canopyai/Orpheus-TTS): Llama-3B open-source TTS with built-in PEFT rsLoRA fine-tuning and adapter merging (Apache-2.0)
- [qwen3-tts-lora-finetuning](https://github.com/instavar/qwen3-tts-lora-finetuning): companion LoRA fine-tuning scripts and upstream bug fixes for Qwen3-TTS custom voice adaptation (Apache-2.0)
- [remiqora](https://github.com/inikolax/remiqora): local AI music studio (ACE-Step 1.5, YuE2-3B) with built-in LoRA fine-tuning
- [SimpleTuner](https://github.com/bghira/SimpleTuner): fine-tuning kit for image, video, and audio diffusion models with PEFT LoRA and LyCORIS support for ACE-Step and HeartMuLa (AGPL-3.0)
- [stable-audio-3](https://github.com/Stability-AI/stable-audio-3): Stability AI audio/music generation platform with built-in stackable LoRA/DoRA (`dora-rows`, `lora-xs`) fine-tuning (MIT code; Stability AI Community License weights)
- [VibeVoiceFusion](https://github.com/zhao-kun/VibeVoiceFusion): multi-speaker VibeVoice web app with dataset management, LoRA fine-tuning, and adjustable adapter weights (MIT software; check VibeVoice model terms)
- [Voice-Clone-Studio](https://github.com/FranckyB/Voice-Clone-Studio): Gradio voice cloning studio with built-in VibeVoice LoRA fine-tuning and adjustable adapter strength, plus Qwen3-TTS, Chatterbox, and Fish Speech (Apache-2.0)
- [voicehub](https://github.com/kadirnar/voicehub): unified speech inference and training API with native LoRA support for Qwen3-TTS and Chatterbox (Apache-2.0)
- [Whisper-Finetune](https://github.com/yeyupiaoling/Whisper-Finetune): PEFT LoRA and AdaLoRA fine-tuning for Whisper ASR (tiny through large-v3-turbo) with adapter merging and CTranslate2/GGML export (Apache-2.0)

- [yeufonic](https://github.com/yeufonic/yeufonic): Make songs, covers and music videos on your own PC with YuE2. Editable scores, stems, voices and LoRA training. Windows, macOS, Linux and Docker
- [Cantonese-TTS-Skill](https://github.com/AFewWordsFromLeo/Cantonese-TTS-Skill): Cross-platform local & self-hosted Hong Kong Cantonese narration and subtitling Agent Skill (Apple Silicon MLX + OpenAI-compatible backends, HK-ASR QA, 25s single-cue patching, and pure-MLX personal LoRA)
# Local

AI audio, video, and multimodal models and runtimes that run **locally** on resource-constrained hardware (macOS, Apple Silicon / MLX, CPU or quantized, consumer GPU, edge devices) — not cloud server farms. Prefer on-device / offline tools; verify accelerator, OS, and RAM/disk requirements in each README.

## Model

- [ACE-Step-Studio](https://github.com/timoncool/ACE-Step-Studio): Portable AI music generator — full songs with vocals, covers, music videos. One-click install, 100% offline, NVIDIA GPU
- [ACE-Step-Studio-pinokio](https://github.com/timoncool/ACE-Step-Studio-pinokio): One-click Pinokio launcher for ACE-Step Studio — local AI music generation (Suno at home). Cross-platform: Win/Linux/macOS
- [akou](https://github.com/GeiserX/akou): Open-source local-first call/meeting recorder and transcription for Apple Silicon Macs (on-device diarization); also runs as a self-hosted transcription server
- [audio.cpp](https://github.com/0xShug0/audio.cpp): An all-in-one, pure C++ inference engine for audio models, powered by ggml. Supports TTS, STT, VAD, voice conversion, music generation, and more, with highly optimized performance. No Python dependency
- [CrispASR](https://github.com/CrispStrobe/CrispASR): C++ ggml runtime hub for multilingual ASR and TTS models: Cohere Transcribe, Parakeet TDT, Voxtral, Canary 1B v2, etc, plus universal forced alignment, and more
- [dictus-ios](https://github.com/getdictus/dictus-ios): Open-source iOS voice dictation keyboard — fully offline, private, no subscription required for core features
- [FluidAudio](https://github.com/FluidInference/FluidAudio): Frontier CoreML audio models in your apps — text-to-speech, speech-to-text, voice activity detection, and speaker diarization. In Swift, powered by SOTA open source
- [franken_tts](https://github.com/Dicklesworthstone/franken_tts): Pure-Rust, CPU-hyper-optimized runtime for Qwen3-TTS zero-shot voice cloning — turns the model's hidden 15-step residual-code microdecoder from its largest CPU liability into its largest optimization advantage
- [HoldSpeak](https://github.com/karolswdev/HoldSpeak): Cross-platform local voice typing and meeting transcription for macOS and Linux
- [HOT-Step-CPP](https://github.com/scragnog/HOT-Step-CPP): Turn dials. Summon bangers! NOW WITH MORE C++! Local AI music generation powered by GGML
- [Ito](https://github.com/lokutor-ai/ito): Streaming on-device TTS for ESP32-S3 (TinyML, no cloud); GPLv3 code, non-commercial voice weights
- [izwi](https://github.com/izwi-ai/izwi): Voice AI runtime. Local first transcription, speaker diarization, TTS, and voice cloning with an OpenAI compatible API
- [KittenTTS](https://github.com/KittenML/KittenTTS): State-of-the-art TTS model under 25MB
- [LocalAI](https://github.com/mudler/LocalAI): LocalAI is the open-source AI engine. Run any model - LLMs, vision, voice, image, video - on any hardware. No GPU required
- [localvoxtral](https://github.com/T0mSIlver/localvoxtral): Talk to your coding agents by voice. Realtime, fully local macOS dictation that streams words as you speak and grounds LLM polishing in the exact Claude Code session under your cursor — Ghostty, iTerm2, Terminal.app, even a herdr pane. 100% on-device on Apple Silicon
- [lokalbot](https://github.com/stevyhacker/lokalbot): A local LLM workhorse that keeps a memory of your workday. On-device meeting notes, dictation, autocomplete, and recall for macOS. GPLv3
- [macparakeet](https://github.com/moona3k/macparakeet): Fast, private, local-first voice app for Apple Silicon Macs — dictation, file/media transcription, meeting recording, Transforms, and a public automation CLI. Free and open-source
- [matrix-live-diarizer](https://github.com/lgy1027/matrix-live-diarizer): Local-first meeting transcription — audio & transcripts never leave your machine. Live captions + upload diarization + voice matching
- [mila](https://github.com/island-io/mila): Mila — native macOS local transcription app (whisper.cpp) with optional speaker diarization. Apache-2.0
- [mlx-audio](https://github.com/Blaizzy/mlx-audio): A text-to-speech (TTS), speech-to-text (STT) and speech-to-speech (STS) library built on Apple's MLX framework, providing efficient speech analysis on Apple Silicon
- [murmur](https://github.com/janisbelozerovs-dev/murmur): Private, on-device voice dictation for macOS
- [MusicGPT](https://github.com/gabotechs/MusicGPT): Generate music based on natural language prompts using LLMs running locally
- [OGAM](https://github.com/off-grid-ai/OGAM): The Swiss Army Knife of Offline AI. Chat, see, speak, and generate images on your phone or Mac — GGUF LLMs, vision, Whisper speech-to-text, Stable Diffusion, tool calling, and local-network servers. Runs on your CPU, GPU, or NPU. No account, no API key, zero data leaves your device
- [openwhispr](https://github.com/OpenWhispr/openwhispr): Voice-to-text dictation app with local (Nvidia Parakeet/Whisper) and cloud models (BYOK). Privacy-first and available cross-platform
- [petal](https://github.com/Aayush9029/petal): Petal is a native macOS menu bar app for fast, local-first audio transcription
- [Picovoice](https://github.com/Picovoice/picovoice): On-device voice assistant platform powered by deep learning (wake word, NLU, speech recognition)
- [piper](https://github.com/rhasspy/piper): A fast, local neural text to speech system
- [remiqora](https://github.com/inikolax/remiqora): Local AI music studio unifying ACE-Step 1.5 and YuE2-3B in one Vue interface — text-to-music generation, stem separation, MIDI transcription, and LoRA fine-tuning, with a built-in multitrack DAW
- [Sotto](https://github.com/stofll/Sotto): Free, open-source, local-first voice dictation for Windows and macOS. Offline speech-to-text with Whisper, Parakeet and GigaAM. Dictate into any app with a hotkey
- [speech-android](https://github.com/soniqo/speech-android): On-device speech SDK for Android — ASR, TTS, VAD, and noise cancellation powered by ONNX Runtime with Qualcomm NNAPI acceleration
- [stem-fission](https://github.com/facebookresearch/stem-fission): Meta FAIR four-stem music source separation (vocals, drums, bass, other) plus vocal dereverb; CUDA when available, otherwise CPU, with `--device mps` on Apple Silicon (MIT)
- [typewhisper-win](https://github.com/TypeWhisper/typewhisper-win): TypeWhisper for Windows - Local speech-to-text with translation
- [vernacula](https://github.com/christopherthompson81/vernacula): ONNX speech pipeline library for ASR (diarization, VAD), and TTS
- [vocalinux](https://github.com/VocaHQ/vocalinux): Free, open-source, 100% offline voice dictation for Linux. Speak and type anywhere via whisper.cpp, Whisper & VOSK engines, GPU-accelerated, works on X11 + Wayland!
- [Vocello](https://github.com/PowerBeef/Vocello): Vocello: a local, private voice studio for Apple Silicon. Write a script, pick or describe a voice, and generate speech on-device, faster than realtime on an 8 GB M2 Mac mini. Native Swift + MLX, no Python. Mac app out now, iPhone beta on TestFlight. (Formerly QwenVoice.)
- [VoiceStudio](https://github.com/debpalash/VoiceStudio): VoiceStudio is the open-source, fully-local ElevenLabs alternative — voice cloning, voice design, video dubbing, dictation, transcription & audiobook creation in 646 languages
- [yovoice](https://github.com/leemysw/yovoice): Open-source local AI audio & music studio for macOS and Windows — TTS, voice cloning, songs with lyrics, and multi-track scores, 100% offline
- [YuE2-Studio](https://github.com/timoncool/YuE2-Studio): Local AI song generator with an editable score — YuE2 on your GPU: full songs with vocals, sheet music, covers, exact replay. Native Windows app, no Python, installer with auto-update

- [unsloth](https://github.com/unslothai/unsloth) (MLX · macOS): Run and train LLMs and diffusion models locally. Supports GGUF, MLX, Qwen4, DeepSeek-V4.1, Gemma 4, FLUX and more
- [ACE-Music-V1-Flash](https://github.com/ACE-Music/ACE-Music-V1-Flash) (MLX · macOS): ACE Music V1 Flash: text to whole songs on your own computer, streamed faster than they play. A looped 2B language model, a DiT and an audio decoder for MLX, PyTorch/vLLM and C++
- [multimodal.cpp](https://github.com/KittenML/multimodal.cpp) (CUDA · unknown): Run speech, transcription, image and video models locally in native C++: one CLI and an OpenAI-compatible server for CPUs, NVIDIA, AMD, Mac, Android and iPhone
## MacBook Pro M1

Open-source models and runtimes that run **locally** on a MacBook Pro with the original **M1** (Apple Silicon). Use Metal, MLX, Core ML, MPS, or CPU. Target **8–16 GB** unified memory: 8 GB covers Whisper-class ASR and small TTS; 16 GB is the practical floor for song generation and larger TTS. Entries below are drawn from this README plus GitHub projects with a documented Apple Silicon, macOS, or CPU path that fits that RAM budget. Verify quantized weights, disk, and license on each repo.

- [ACE-Step-1.5](https://github.com/ace-step/ACE-Step-1.5): music foundation model with official macOS MLX scripts and a portable Apple Silicon package; on 16 GB M1 use turbo/sft DiT plus the 0.6B LM planner (MIT)
- [akou](https://github.com/GeiserX/akou): local-first call/meeting recorder and transcription for Apple Silicon Macs
- [Applio](https://github.com/IAHispano/Applio): RVC-based voice conversion with a macOS install script and Apple Silicon desktop builds (MIT)
- [Argmax OSS](https://github.com/argmaxinc/argmax-oss-swift): on-device WhisperKit STT, SpeakerKit diarization, and TTSKit for Apple Silicon via Core ML (MIT; formerly WhisperKit)
- [audio.cpp](https://github.com/0xShug0/audio.cpp): C++ ggml audio inference engine (TTS, STT, VAD, music); Metal on Apple Silicon
- [AudioCraft](https://github.com/facebookresearch/audiocraft): MusicGen / AudioGen; MusicGen-small runs on M1 via CPU (small ~2 GB; medium prefers 16 GB) (MIT code; MusicGen weights CC-BY-NC 4.0)
- [Bark](https://github.com/suno-ai/bark): Suno text-to-audio / TTS; CPU on Mac, small models with `SUNO_USE_SMALL_MODELS` fit ~8 GB (MIT)
- [basic-pitch](https://github.com/spotify/basic-pitch): lightweight audio-to-MIDI transcription on CPU / Apple Silicon
- [chatterbox](https://github.com/resemble-ai/chatterbox): Resemble TTS / cloning; official `device="cpu"` / `"mps"` path; Nano (110M) is the 8 GB-friendly size (MIT; archived)
- [ChatTTS](https://github.com/2noise/ChatTTS): conversational TTS (~4 GB); practical M1 path is CPU (AGPL-3.0)
- [Coqui TTS](https://github.com/coqui-ai/TTS): XTTS and other TTS models; XTTS-v2 inference on M1 CPU (~4 GB) (MPL-2.0)
- [CrispASR](https://github.com/CrispStrobe/CrispASR): C++ ggml hub for Parakeet, Whisper-class ASR, TTS, and forced alignment
- [csm](https://github.com/SesameAILabs/csm): Sesame CSM-1B conversational speech model; ~3 GB fp16 / ~1–4 GB quantized, fits 8–16 GB M1 (Apache-2.0 weights; gated HF access)
- [csm-mlx](https://github.com/senstella/csm-mlx): CSM-1B on Apple Silicon via MLX (Apache-2.0)
- [Deep Speech](https://github.com/mozilla/DeepSpeech): Mozilla offline STT; archived, still runs on M1 CPU (MPL-2.0)
- [demucs](https://github.com/adefossez/demucs): Hybrid Transformer Demucs stem separation; Apple Silicon uses MPS automatically, with CPU fallback (MIT)
- [demucs-mlx](https://github.com/ssmall256/demucs-mlx): native Apple Silicon MLX Demucs (~160 MB `htdemucs`) (MIT)
- [Descript audio codec](https://github.com/descriptinc/descript-audio-codec): 44.1 kHz neural codec; small enough for M1 CPU/MPS (MIT)
- [EfficientAT](https://github.com/fschmid56/EfficientAT): efficient CNN AudioSet tagging models for M1 CPU/MPS
- [f5-tts-mlx](https://github.com/lucasnewman/f5-tts-mlx): F5-TTS (~0.3B) on Apple Silicon MLX; 4/8-bit options for lower memory (MIT)
- [faster-whisper](https://github.com/SYSTRAN/faster-whisper): CTranslate2 Whisper; CPU + int8 on Mac, lower RAM than stock Whisper (MIT)
- [FastSpeech2](https://github.com/ming024/FastSpeech2): non-autoregressive transformer TTS; small enough for M1 CPU (MIT)
- [fish-speech-mlx](https://github.com/gafiatulin/fish-speech-mlx): Fish Audio S2 Pro (4.5B) on Apple Silicon MLX; int4 ~8.7 GB peak, int8 ~10.5 GB, so 16 GB M1 (MIT code; Fish Audio Research License weights)
- [FluidAudio](https://github.com/FluidInference/FluidAudio): Core ML TTS, STT, VAD, and diarization for Apple Silicon
- [franken_tts](https://github.com/Dicklesworthstone/franken_tts): CPU-optimized Rust runtime for Qwen3-TTS voice cloning
- [FunASR](https://github.com/modelscope/FunASR): end-to-end ASR toolkit; SenseVoiceSmall and related models run on M1 CPU
- [GPT-SoVITS](https://github.com/RVC-Boss/GPT-SoVITS): few-shot TTS / cloning; official Apple Silicon install uses CPU inference
- [HoldSpeak](https://github.com/karolswdev/HoldSpeak): local voice typing and meeting transcription for macOS
- [HOT-Step-CPP](https://github.com/scragnog/HOT-Step-CPP): local GGML music studio with a macOS Apple Silicon Metal build; on 16 GB use ACE-Step Minimal/Quick Start or YuE2 Compact/Recommended packs
- [ianiv/YuE2](https://github.com/ianiv/YuE2): YuE2-3B local song studio on Apple Silicon MLX; **16 GB** M1 with low-memory mode (~5–10 GiB peak) (MIT)
- [izwi](https://github.com/izwi-ai/izwi): local voice runtime (STT, TTS, cloning, dictation); Apple Silicon DMG, **8 GB min / 16 GB recommended**
- [julius](https://github.com/julius-speech/julius): classical large-vocabulary continuous speech recognition; CPU on M1
- [KittenTTS](https://github.com/KittenML/KittenTTS): compact TTS model under 25 MB; CPU-friendly on 8 GB M1
- [kokoro](https://github.com/hexgrad/kokoro): 82M-parameter TTS (~330 MB); 8 GB M1 via CPU/MPS or MLX
- [LocalAI](https://github.com/mudler/LocalAI): local AI engine for voice and other models on CPU
- [localvoxtral](https://github.com/T0mSIlver/localvoxtral): fully local macOS dictation on Apple Silicon
- [lokalbot](https://github.com/stevyhacker/lokalbot): on-device meeting notes and dictation for macOS (GPLv3)
- [macparakeet](https://github.com/moona3k/macparakeet): local-first Apple Silicon dictation, transcription, and meeting recording
- [MagentaRT](https://github.com/magenta/magenta-realtime): live music model with MLX on Apple Silicon; `mrt2_small` (230M) streams in real time on M1, larger models run offline
- [matrix-live-diarizer](https://github.com/lgy1027/matrix-live-diarizer): local-first meeting transcription and diarization
- [Meta encodec](https://github.com/facebookresearch/encodec): 24/48 kHz neural audio codec; small enough for M1 CPU (MIT)
- [mila](https://github.com/island-io/mila): native macOS transcription app built on whisper.cpp (Apache-2.0)
- [mlx-audio](https://github.com/Neywa-Labs/mlx-audio): Apple Silicon MLX runtime for Kokoro, Chatterbox, Qwen3-TTS/ASR, Whisper, Moshi, and music models; M1+ (MIT)
- [mlx-examples](https://github.com/ml-explore/mlx-examples): Apple MLX examples including Whisper (`mlx-whisper`), EnCodec, and MusicGen for M-series Macs (MIT)
- [mlx-tune](https://github.com/ARahim3/mlx-tune): Apple Silicon MLX LoRA fine-tuning for TTS, STT, and audio models (Apache-2.0)
- [mlx-Yue](https://github.com/vanch007/mlx-Yue): native MLX port of the YuE2 pipeline for Apple Silicon
- [moonshine](https://github.com/moonshine-ai/moonshine): on-device low-latency STT/TTS; tiny models fit 8 GB M1 (MIT code; some legacy non-English models Community License)
- [moshi](https://github.com/kyutai-labs/moshi): full-duplex speech-text model with official MLX (`moshi_mlx`); q4 ~8 GB, q8 ~16 GB on M1 (Apache-2.0 code; CC-BY 4.0 weights)
- [murmur](https://github.com/janisbelozerovs-dev/murmur): private on-device voice dictation for macOS
- [MusicGPT](https://github.com/gabotechs/MusicGPT): local text-to-music using LLMs on-device
- [OGAM](https://github.com/off-grid-ai/OGAM): offline Mac toolkit including Whisper STT on CPU/GPU/NPU
- [OpenVoice](https://github.com/myshell-ai/OpenVoice): instant voice cloning; OpenVoice v2 runs on M1 MPS/CPU (MIT)
- [openwhispr](https://github.com/OpenWhispr/openwhispr): local Whisper / Parakeet dictation, including macOS
- [parakeet-mlx](https://github.com/senstella/parakeet-mlx): NVIDIA Parakeet ASR on Apple Silicon via MLX; ~0.6B, fits 8–16 GB M1 (Apache-2.0)
- [petal](https://github.com/Aayush9029/petal): native macOS menu-bar local transcription
- [Picovoice](https://github.com/Picovoice/picovoice): on-device wake word, NLU, and speech recognition with macOS/Apple Silicon SDKs
- [piper](https://github.com/rhasspy/piper): fast local neural TTS; ARM64 / ONNX on Apple Silicon, tiny RAM
- [pocketsphinx](https://github.com/cmusphinx/pocketsphinx): compact HMM speech recognizer; CPU on M1
- [Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS): Alibaba TTS / voice design / cloning; official experimental MLX path on Apple Silicon; 0.6B fits 8 GB, 1.7B prefers 16 GB (Apache-2.0)
- [RAVE](https://github.com/acids-ircam/RAVE): realtime variational autoencoder for audio; designed for local/laptop inference
- [Real-Time-Voice-Cloning](https://github.com/CorentinJ/Real-Time-Voice-Cloning): few-shot voice cloning (encoder + synthesizer + vocoder) on M1 CPU
- [RealTimeSTT](https://github.com/KoljaB/RealtimeSTT): low-latency local STT with VAD; CPU/MPS on Mac
- [remiqora](https://github.com/inikolax/remiqora): local ACE-Step 1.5 + YuE2-3B music studio with an Apple Silicon DMG and Metal/MPS backends; ACE-Step on 16 GB, YuE2 `q4_0` for tighter RAM (YuE2 weights CC BY-NC 4.0)
- [Retrieval-based-Voice-Conversion-WebUI](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI): RVC voice conversion; M1 inference typically on CPU (MPS fallbacks) (MIT)
- [SenseVoice](https://github.com/QwenAudio/SenseVoice): SenseVoiceSmall ASR / LID / emotion / events; ~256 MB Q8 CPU CLI on Apple Silicon (MIT)
- [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx): offline ASR, TTS, VAD, and diarization via ONNX Runtime on macOS CPU (Apache-2.0)
- [Silero VAD](https://github.com/snakers4/silero-vad): compact voice activity detector; CPU on M1 (MIT)
- [Sotto](https://github.com/stofll/Sotto): local-first dictation with an Apple Silicon macOS build; Whisper, Parakeet, Moonshine, SenseVoice, and related models (MIT)
- [Spleeter](https://github.com/deezer/spleeter): 2/4/5-stem source separation; U-Net models run on M1 CPU
- [StableAudio](https://github.com/Stability-AI/stable-audio-tools): Stable Audio Open on Apple MPS; **16 GB** M1 recommended
- [stem-fission](https://github.com/facebookresearch/stem-fission): Meta FAIR four-stem source separation; `v1-Small` (~4 GB bf16) for 8–16 GB, `v1-Large` (~7 GB bf16) prefers 16 GB. Pass `--device mps` on Apple Silicon; CLI defaults to CPU without CUDA (MIT)
- [vernacula](https://github.com/christopherthompson81/vernacula): local ONNX speech pipeline (Parakeet, Whisper, Qwen3-ASR, diarization); macOS desktop/CLI with CPU inference
- [Vocello](https://github.com/PowerBeef/Vocello): Apple Silicon on-device TTS; faster-than-realtime on an 8 GB Mac
- [VoiceStudio](https://github.com/debpalash/VoiceStudio): fully local voice studio (clone, TTS, dictation, dubbing) with an Apple Silicon macOS build and Metal/MPS
- [Vosk](https://github.com/alphacep/vosk-api): offline Kaldi-based STT; small models, CPU on M1 (Apache-2.0)
- [Whisper](https://github.com/openai/whisper): OpenAI Whisper ASR; tiny/base/small/medium and large-v3-turbo fit M1 (MIT)
- [whisper.cpp](https://github.com/ggml-org/whisper.cpp): C/C++ Whisper with first-class Apple Silicon support (NEON, Accelerate, Metal, Core ML) (MIT)
- [yovoice](https://github.com/leemysw/yovoice): local AI audio and music studio for macOS (TTS, cloning, songs), offline

## MacBook Pro M5 Pro / M5 Max

Open-source models and runtimes that run **locally** on a 2026 14- or 16-inch MacBook Pro with **M5 Pro** (24–64 GB unified memory) or **M5 Max** (36–128 GB). Every [MacBook Pro M1](#macbook-pro-m1) entry also runs here, typically at higher precision, longer clips, and larger checkpoints. The list below covers those higher-RAM configs plus additional models that fit this unified-memory range via Metal, MLX, Core ML, MPS, or CPU. M5 chips need **macOS 26.2+** for some MLX runtimes such as mlx-Yue. Verify quantized weights, disk, and license on each repo.

- [ACE-Step-1.5](https://github.com/ace-step/ACE-Step-1.5): music foundation model with official macOS MLX scripts; the ≥24 GB tier runs XL DiT plus the 4B LM planner without offload (MIT)
- [Audio-Flamingo-3](https://huggingface.co/nvidia/audio-flamingo-3): 8B audio-language model for speech, sound, and music; Transformers inference on Apple MPS, ~16.6 GB BF16 weights, so 24 GB+ (NVIDIA non-commercial weights)
- [AudioCraft](https://github.com/facebookresearch/audiocraft): MusicGen / AudioGen; MusicGen-large (~10 GB required memory) fits 24 GB+ M5 Pro / Max (MIT code; MusicGen weights CC-BY-NC 4.0)
- [CosyVoice-MPS](https://github.com/ZoneTwelve/CosyVoice-MPS): Fun-CosyVoice 3.0 0.5B TTS / cloning fork with first-class Apple Silicon MPS inference
- [fish-speech-mlx](https://github.com/gafiatulin/fish-speech-mlx): Fish Audio S2 Pro on Apple Silicon MLX; bf16 peak ~14.4 GB, comfortable on 24 GB+ M5 Pro / Max (MIT code; Fish Audio Research License weights)
- [heartlib](https://github.com/HeartMuLa/heartlib): official HeartMuLa-oss-3B song model; PyTorch MPS inference on Apple Silicon, with lazy load for tighter unified memory (Apache-2.0)
- [heartlib-mlx](https://github.com/Acelogic/heartlib-mlx): HeartMuLa MLX port for Apple Silicon; ~11 GB for a 1-minute song at bf16, 24 GB covers ~3–4 minutes (Apache-2.0)
- [HOT-Step-CPP](https://github.com/scragnog/HOT-Step-CPP): local GGML music studio with a macOS Metal build for ACE-Step 1.5, MiniMax-Music3, YuE2, Stable Audio 3, and HeartMuLa
- [ianiv/YuE2](https://github.com/ianiv/YuE2): YuE2-3B local song studio on Apple Silicon MLX; 24 GB uses auto low-memory mode, 32 GB+ runs full speed (MIT; macOS 26.2+ on M5)
- [MagentaRT](https://github.com/magenta/magenta-realtime): live music model with MLX on Apple Silicon; Magenta lists M5 Max for real-time `mrt2_base` (2.4B) and `mrt3_base`, and Pro/Max-class chips for those larger models
- [milimomusic](https://github.com/mainza-ai/milimomusic): MiniMax Music 3 music studio with native Apple Silicon MLX; 32 GB recommended for full neural generation (Apache-2.0)
- [mlx-audio](https://github.com/Neywa-Labs/mlx-audio): Apple Silicon MLX runtime with MiniMax Music 3 (BF16 / 8-bit / 4-bit / MXFP), Stable Audio 3, VibeVoice-ASR, and Orpheus (MIT)
- [mlx-heartmula-swift](https://github.com/xocialize/mlx-heartmula-swift): HeartMuLa-oss-3B Swift-MLX port; default 8-bit LM + fp16 codec fits a 24 GB Mac, measured on M5 Max (MIT code; Apache-2.0 weights)
- [mlx-indextts2](https://github.com/vanch007/mlx-indextts2): IndexTTS 2.0 / 2.5 on Apple Silicon MLX with voice cloning and emotion control; 8-bit defaults tuned on M3 Max (MIT)
- [mlx-minimax-music3](https://github.com/vanch007/mlx-minimax-music3): native MLX MiniMax Music 3; ~13 GiB weights, ~23 GiB peak on a short clip; 32 GB can be tight, 36 GB+ is more comfortable (MiniMax-Music3 Community License)
- [MMAudio](https://github.com/hkchengrex/MMAudio): video-to-audio / text-to-audio flow model; ~6 GB fp16, with a community Apple Silicon MPS path (MIT code; checkpoints CC-BY-NC 4.0)
- [moshi](https://github.com/kyutai-labs/moshi): full-duplex speech-text model with official MLX; bf16 weights are available alongside q4/q8, and 24 GB+ holds the larger checkpoints (Apache-2.0 code; CC-BY 4.0 weights)
- [remiqora](https://github.com/inikolax/remiqora): local ACE-Step 1.5 + YuE2-3B music studio with an Apple Silicon DMG; 24 GB runs YuE2 `q8_0` (~9 GB), ACE Music V1 Flash MLX 4-bit, and optional ACE-Step XL (~20 GB)
- [stable-audio-3](https://github.com/Stability-AI/stable-audio-3): Stable Audio 3 on Apple Silicon MLX, including Small-Music / Small-SFX (~2 GB peak) and Medium (~4–5 GB peak) (Stability AI Community License)
- [stem-fission](https://github.com/facebookresearch/stem-fission): Meta FAIR four-stem source separation and vocal dereverb; `v1-Large` / `dereverb-v1-Large` (~7 GB bf16) fit 24 GB+ M5 Pro / Max. Pass `--device mps`; set bf16 in Python for Apple GPU (MIT)
- [VibeVoice](https://github.com/microsoft/VibeVoice): Microsoft long-form ASR; official Gradio path auto-detects Apple MPS, and 7B FP16/BF16 uses ~17 GB so 32 GB is the comfortable floor (MIT)
- [vibevoice-mlx](https://github.com/gafiatulin/vibevoice-mlx): VibeVoice 1.5B / 7B TTS on Apple Silicon MLX; 7B fp16 peak ~21.7 GB, int8 ~14.9 GB, so 24 GB+ for fp16 (MIT code; MIT weights)
- [Whisper](https://github.com/openai/whisper): OpenAI Whisper ASR; `large` needs ~10 GB and `large-v3` fits 24 GB+ M5 Pro / Max (MIT)
- [Woosh](https://github.com/SonyResearch/Woosh): Sony AI sound-effect foundation model; official test scripts auto-select Apple MPS (MIT code; CC-BY-NC weights)

## Mac mini (M1, 2020)

Open-source models and runtimes that run **locally** on the 2020 Mac mini with the original **M1**. Apple ships this machine with **8 GB** unified memory, configurable to **16 GB**. Use Metal, MLX, Core ML, MPS, or CPU. 8 GB covers Whisper-class ASR and small TTS; 16 GB is the practical floor for song generation and larger TTS. The same 8–16 GB M1 budget as the [MacBook Pro M1](#macbook-pro-m1) applies here. Entries below are drawn from this README plus GitHub projects with a documented Apple Silicon, macOS, or CPU path that fits that RAM budget. Verify quantized weights, disk, and license on each repo.

- [ACE-Step-1.5](https://github.com/ace-step/ACE-Step-1.5): music foundation model with official macOS MLX scripts and a portable Apple Silicon package; on 16 GB M1 use turbo/sft DiT plus the 0.6B LM planner (MIT)
- [akou](https://github.com/GeiserX/akou): local-first call/meeting recorder and transcription for Apple Silicon Macs
- [Applio](https://github.com/IAHispano/Applio): RVC-based voice conversion with a macOS install script and Apple Silicon desktop builds (MIT)
- [Argmax OSS](https://github.com/argmaxinc/argmax-oss-swift): on-device WhisperKit STT, SpeakerKit diarization, and TTSKit for Apple Silicon via Core ML (MIT; formerly WhisperKit)
- [audio.cpp](https://github.com/0xShug0/audio.cpp): C++ ggml audio inference engine (TTS, STT, VAD, music); Metal on Apple Silicon
- [AudioCraft](https://github.com/facebookresearch/audiocraft): MusicGen / AudioGen; MusicGen-small runs on M1 via CPU (small ~2 GB; medium prefers 16 GB) (MIT code; MusicGen weights CC-BY-NC 4.0)
- [Bark](https://github.com/suno-ai/bark): Suno text-to-audio / TTS; CPU on Mac, small models with `SUNO_USE_SMALL_MODELS` fit ~8 GB (MIT)
- [basic-pitch](https://github.com/spotify/basic-pitch): lightweight audio-to-MIDI transcription on CPU / Apple Silicon
- [chatterbox](https://github.com/resemble-ai/chatterbox): Resemble TTS / cloning; official `device="cpu"` / `"mps"` path; Nano (110M) is the 8 GB-friendly size (MIT; archived)
- [ChatTTS](https://github.com/2noise/ChatTTS): conversational TTS (~4 GB); practical M1 path is CPU (AGPL-3.0)
- [Coqui TTS](https://github.com/coqui-ai/TTS): XTTS and other TTS models; XTTS-v2 inference on M1 CPU (~4 GB) (MPL-2.0)
- [CrispASR](https://github.com/CrispStrobe/CrispASR): C++ ggml hub for Parakeet, Whisper-class ASR, TTS, and forced alignment
- [csm](https://github.com/SesameAILabs/csm): Sesame CSM-1B conversational speech model; ~3 GB fp16 / ~1–4 GB quantized, fits 8–16 GB M1 (Apache-2.0 weights; gated HF access)
- [csm-mlx](https://github.com/senstella/csm-mlx): CSM-1B on Apple Silicon via MLX (Apache-2.0)
- [Deep Speech](https://github.com/mozilla/DeepSpeech): Mozilla offline STT; archived, still runs on M1 CPU (MPL-2.0)
- [demucs](https://github.com/adefossez/demucs): Hybrid Transformer Demucs stem separation; Apple Silicon uses MPS automatically, with CPU fallback (MIT)
- [demucs-mlx](https://github.com/ssmall256/demucs-mlx): native Apple Silicon MLX Demucs (~160 MB `htdemucs`) (MIT)
- [Descript audio codec](https://github.com/descriptinc/descript-audio-codec): 44.1 kHz neural codec; small enough for M1 CPU/MPS (MIT)
- [EfficientAT](https://github.com/fschmid56/EfficientAT): efficient CNN AudioSet tagging models for M1 CPU/MPS
- [f5-tts-mlx](https://github.com/lucasnewman/f5-tts-mlx): F5-TTS (~0.3B) on Apple Silicon MLX; 4/8-bit options for lower memory (MIT)
- [faster-whisper](https://github.com/SYSTRAN/faster-whisper): CTranslate2 Whisper; CPU + int8 on Mac, lower RAM than stock Whisper (MIT)
- [FastSpeech2](https://github.com/ming024/FastSpeech2): non-autoregressive transformer TTS; small enough for M1 CPU (MIT)
- [fish-speech-mlx](https://github.com/gafiatulin/fish-speech-mlx): Fish Audio S2 Pro (4.5B) on Apple Silicon MLX; int4 ~8.7 GB peak, int8 ~10.5 GB, so 16 GB M1 (MIT code; Fish Audio Research License weights)
- [FluidAudio](https://github.com/FluidInference/FluidAudio): Core ML TTS, STT, VAD, and diarization for Apple Silicon
- [franken_tts](https://github.com/Dicklesworthstone/franken_tts): CPU-optimized Rust runtime for Qwen3-TTS voice cloning
- [FunASR](https://github.com/modelscope/FunASR): end-to-end ASR toolkit; SenseVoiceSmall and related models run on M1 CPU
- [GPT-SoVITS](https://github.com/RVC-Boss/GPT-SoVITS): few-shot TTS / cloning; official Apple Silicon install uses CPU inference
- [HoldSpeak](https://github.com/karolswdev/HoldSpeak): local voice typing and meeting transcription for macOS
- [HOT-Step-CPP](https://github.com/scragnog/HOT-Step-CPP): local GGML music studio with a macOS Apple Silicon Metal build; on 16 GB use ACE-Step Minimal/Quick Start or YuE2 Compact/Recommended packs
- [ianiv/YuE2](https://github.com/ianiv/YuE2): YuE2-3B local song studio on Apple Silicon MLX; **16 GB** M1 with low-memory mode (~5–10 GiB peak) (MIT)
- [izwi](https://github.com/izwi-ai/izwi): local voice runtime (STT, TTS, cloning, dictation); Apple Silicon DMG, **8 GB min / 16 GB recommended**
- [julius](https://github.com/julius-speech/julius): classical large-vocabulary continuous speech recognition; CPU on M1
- [KittenTTS](https://github.com/KittenML/KittenTTS): compact TTS model under 25 MB; CPU-friendly on 8 GB M1
- [kokoro](https://github.com/hexgrad/kokoro): 82M-parameter TTS (~330 MB); 8 GB M1 via CPU/MPS or MLX
- [LocalAI](https://github.com/mudler/LocalAI): local AI engine for voice and other models on CPU
- [localvoxtral](https://github.com/T0mSIlver/localvoxtral): fully local macOS dictation on Apple Silicon
- [lokalbot](https://github.com/stevyhacker/lokalbot): on-device meeting notes and dictation for macOS (GPLv3)
- [macparakeet](https://github.com/moona3k/macparakeet): local-first Apple Silicon dictation, transcription, and meeting recording
- [MagentaRT](https://github.com/magenta/magenta-realtime): live music model with MLX on Apple Silicon; `mrt2_small` (230M) streams in real time on M1, larger models run offline
- [matrix-live-diarizer](https://github.com/lgy1027/matrix-live-diarizer): local-first meeting transcription and diarization
- [Meta encodec](https://github.com/facebookresearch/encodec): 24/48 kHz neural audio codec; small enough for M1 CPU (MIT)
- [mila](https://github.com/island-io/mila): native macOS transcription app built on whisper.cpp (Apache-2.0)
- [mlx-audio](https://github.com/Neywa-Labs/mlx-audio): Apple Silicon MLX runtime for Kokoro, Chatterbox, Qwen3-TTS/ASR, Whisper, Moshi, and music models; M1+ (MIT)
- [mlx-examples](https://github.com/ml-explore/mlx-examples): Apple MLX examples including Whisper (`mlx-whisper`), EnCodec, and MusicGen for M-series Macs (MIT)
- [mlx-tune](https://github.com/ARahim3/mlx-tune): Apple Silicon MLX LoRA fine-tuning for TTS, STT, and audio models (Apache-2.0)
- [mlx-Yue](https://github.com/vanch007/mlx-Yue): native MLX port of the YuE2 pipeline for Apple Silicon
- [moonshine](https://github.com/moonshine-ai/moonshine): on-device low-latency STT/TTS; tiny models fit 8 GB M1 (MIT code; some legacy non-English models Community License)
- [moshi](https://github.com/kyutai-labs/moshi): full-duplex speech-text model with official MLX (`moshi_mlx`); q4 ~8 GB, q8 ~16 GB on M1 (Apache-2.0 code; CC-BY 4.0 weights)
- [murmur](https://github.com/janisbelozerovs-dev/murmur): private on-device voice dictation for macOS
- [MusicGPT](https://github.com/gabotechs/MusicGPT): local text-to-music using LLMs on-device
- [OGAM](https://github.com/off-grid-ai/OGAM): offline Mac toolkit including Whisper STT on CPU/GPU/NPU
- [OpenVoice](https://github.com/myshell-ai/OpenVoice): instant voice cloning; OpenVoice v2 runs on M1 MPS/CPU (MIT)
- [openwhispr](https://github.com/OpenWhispr/openwhispr): local Whisper / Parakeet dictation, including macOS
- [parakeet-mlx](https://github.com/senstella/parakeet-mlx): NVIDIA Parakeet ASR on Apple Silicon via MLX; ~0.6B, fits 8–16 GB M1 (Apache-2.0)
- [petal](https://github.com/Aayush9029/petal): native macOS menu-bar local transcription
- [Picovoice](https://github.com/Picovoice/picovoice): on-device wake word, NLU, and speech recognition with macOS/Apple Silicon SDKs
- [piper](https://github.com/rhasspy/piper): fast local neural TTS; ARM64 / ONNX on Apple Silicon, tiny RAM
- [pocketsphinx](https://github.com/cmusphinx/pocketsphinx): compact HMM speech recognizer; CPU on M1
- [Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS): Alibaba TTS / voice design / cloning; official experimental MLX path on Apple Silicon; 0.6B fits 8 GB, 1.7B prefers 16 GB (Apache-2.0)
- [RAVE](https://github.com/acids-ircam/RAVE): realtime variational autoencoder for audio; designed for local/laptop inference
- [Real-Time-Voice-Cloning](https://github.com/CorentinJ/Real-Time-Voice-Cloning): few-shot voice cloning (encoder + synthesizer + vocoder) on M1 CPU
- [RealTimeSTT](https://github.com/KoljaB/RealtimeSTT): low-latency local STT with VAD; CPU/MPS on Mac
- [remiqora](https://github.com/inikolax/remiqora): local ACE-Step 1.5 + YuE2-3B music studio with an Apple Silicon DMG and Metal/MPS backends; ACE-Step on 16 GB, YuE2 `q4_0` for tighter RAM (YuE2 weights CC BY-NC 4.0)
- [Retrieval-based-Voice-Conversion-WebUI](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI): RVC voice conversion; M1 inference typically on CPU (MPS fallbacks) (MIT)
- [SenseVoice](https://github.com/QwenAudio/SenseVoice): SenseVoiceSmall ASR / LID / emotion / events; ~256 MB Q8 CPU CLI on Apple Silicon (MIT)
- [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx): offline ASR, TTS, VAD, and diarization via ONNX Runtime on macOS CPU (Apache-2.0)
- [Silero VAD](https://github.com/snakers4/silero-vad): compact voice activity detector; CPU on M1 (MIT)
- [Sotto](https://github.com/stofll/Sotto): local-first dictation with an Apple Silicon macOS build; Whisper, Parakeet, Moonshine, SenseVoice, and related models (MIT)
- [Spleeter](https://github.com/deezer/spleeter): 2/4/5-stem source separation; U-Net models run on M1 CPU
- [StableAudio](https://github.com/Stability-AI/stable-audio-tools): Stable Audio Open on Apple MPS; **16 GB** M1 recommended
- [stem-fission](https://github.com/facebookresearch/stem-fission): Meta FAIR four-stem source separation; `v1-Small` (~4 GB bf16) for 8–16 GB, `v1-Large` (~7 GB bf16) prefers 16 GB. Pass `--device mps` on Apple Silicon; CLI defaults to CPU without CUDA (MIT)
- [vernacula](https://github.com/christopherthompson81/vernacula): local ONNX speech pipeline (Parakeet, Whisper, Qwen3-ASR, diarization); macOS desktop/CLI with CPU inference
- [Vocello](https://github.com/PowerBeef/Vocello): Apple Silicon on-device TTS; faster-than-realtime on an 8 GB Mac
- [VoiceStudio](https://github.com/debpalash/VoiceStudio): fully local voice studio (clone, TTS, dictation, dubbing) with an Apple Silicon macOS build and Metal/MPS
- [Vosk](https://github.com/alphacep/vosk-api): offline Kaldi-based STT; small models, CPU on M1 (Apache-2.0)
- [Whisper](https://github.com/openai/whisper): OpenAI Whisper ASR; tiny/base/small/medium and large-v3-turbo fit M1 (MIT)
- [whisper.cpp](https://github.com/ggml-org/whisper.cpp): C/C++ Whisper with first-class Apple Silicon support (NEON, Accelerate, Metal, Core ML) (MIT)
- [yovoice](https://github.com/leemysw/yovoice): local AI audio and music studio for macOS (TTS, cloning, songs), offline

## Mac mini M6 / M5 Pro

Open-source models and runtimes that run **locally** on the 2026 Mac mini. Apple ships this generation with **M6** (16 GB unified memory, configurable to 24 GB or 32 GB) or **M5 Pro** (24 GB, configurable to 48 GB or 64 GB). Every [Mac mini (M1, 2020)](#mac-mini-m1-2020) entry also runs here. On **16 GB M6**, use that 8–16 GB list; 24 GB+ M6 and every M5 Pro config unlock the higher-RAM models below. M5-class MLX runtimes such as mlx-Yue need **macOS 26.2+**. Verify quantized weights, disk, and license on each repo.

- [ACE-Step-1.5](https://github.com/ace-step/ACE-Step-1.5): music foundation model with official macOS MLX scripts; the ≥24 GB tier runs XL DiT plus the 4B LM planner without offload (MIT)
- [Audio-Flamingo-3](https://huggingface.co/nvidia/audio-flamingo-3): 8B audio-language model for speech, sound, and music; Transformers inference on Apple MPS, ~16.6 GB BF16 weights, so 24 GB+ M6 or M5 Pro (NVIDIA non-commercial weights)
- [AudioCraft](https://github.com/facebookresearch/audiocraft): MusicGen / AudioGen; MusicGen-large (~10 GB required memory) fits 16 GB M6 and is more comfortable on 24 GB+ (MIT code; MusicGen weights CC-BY-NC 4.0)
- [CosyVoice-MPS](https://github.com/ZoneTwelve/CosyVoice-MPS): Fun-CosyVoice 3.0 0.5B TTS / cloning fork with first-class Apple Silicon MPS inference
- [fish-speech-mlx](https://github.com/gafiatulin/fish-speech-mlx): Fish Audio S2 Pro on Apple Silicon MLX; bf16 peak ~14.4 GB, comfortable on 24 GB+ M6 / M5 Pro (MIT code; Fish Audio Research License weights)
- [heartlib](https://github.com/HeartMuLa/heartlib): official HeartMuLa-oss-3B song model; PyTorch MPS inference on Apple Silicon, with lazy load for tighter unified memory (Apache-2.0)
- [heartlib-mlx](https://github.com/Acelogic/heartlib-mlx): HeartMuLa MLX port for Apple Silicon; ~11 GB for a 1-minute song at bf16, 24 GB covers ~3–4 minutes (Apache-2.0)
- [HOT-Step-CPP](https://github.com/scragnog/HOT-Step-CPP): local GGML music studio with a macOS Metal build for ACE-Step 1.5, MiniMax-Music3, YuE2, Stable Audio 3, and HeartMuLa
- [ianiv/YuE2](https://github.com/ianiv/YuE2): YuE2-3B local song studio on Apple Silicon MLX; 16 GB uses low-memory mode, 24 GB uses auto low-memory mode, 32 GB+ runs full speed (MIT; macOS 26.2+ on M5)
- [MagentaRT](https://github.com/magenta/magenta-realtime): live music model with MLX on Apple Silicon; `mrt2_small` streams in real time on M6 and M5 Pro; `mrt2_base` / `mrt3_base` need Pro/Max-class bandwidth, Magenta lists M4 Pro for those larger models, and they also run offline
- [milimomusic](https://github.com/mainza-ai/milimomusic): MiniMax Music 3 music studio with native Apple Silicon MLX; 32 GB recommended for full neural generation (Apache-2.0)
- [mlx-audio](https://github.com/Neywa-Labs/mlx-audio): Apple Silicon MLX runtime with MiniMax Music 3 (BF16 / 8-bit / 4-bit / MXFP), Stable Audio 3, VibeVoice-ASR, and Orpheus (MIT)
- [mlx-heartmula-swift](https://github.com/xocialize/mlx-heartmula-swift): HeartMuLa-oss-3B Swift-MLX port; default 8-bit LM + fp16 codec fits a 24 GB Mac (MIT code; Apache-2.0 weights)
- [mlx-indextts2](https://github.com/vanch007/mlx-indextts2): IndexTTS 2.0 / 2.5 on Apple Silicon MLX with voice cloning and emotion control; 8-bit defaults, comfortable on 24 GB+ (MIT)
- [mlx-minimax-music3](https://github.com/vanch007/mlx-minimax-music3): native MLX MiniMax Music 3; ~13 GiB weights, ~23 GiB peak on a short clip; 32 GB M6 or 48 GB+ M5 Pro is more comfortable (MiniMax-Music3 Community License)
- [MMAudio](https://github.com/hkchengrex/MMAudio): video-to-audio / text-to-audio flow model; ~6 GB fp16, with a community Apple Silicon MPS path (MIT code; checkpoints CC-BY-NC 4.0)
- [moshi](https://github.com/kyutai-labs/moshi): full-duplex speech-text model with official MLX; q4/q8 fit 16 GB M6, bf16 weights fit 24 GB+ (Apache-2.0 code; CC-BY 4.0 weights)
- [remiqora](https://github.com/inikolax/remiqora): local ACE-Step 1.5 + YuE2-3B music studio with an Apple Silicon DMG; 24 GB runs YuE2 `q8_0` (~9 GB), ACE Music V1 Flash MLX 4-bit, and optional ACE-Step XL (~20 GB)
- [stable-audio-3](https://github.com/Stability-AI/stable-audio-3): Stable Audio 3 on Apple Silicon MLX, including Small-Music / Small-SFX (~2 GB peak) and Medium (~4–5 GB peak) (Stability AI Community License)
- [stem-fission](https://github.com/facebookresearch/stem-fission): Meta FAIR four-stem source separation and vocal dereverb; `v1-Large` / `dereverb-v1-Large` (~7 GB bf16) fit 24 GB+ M6 or M5 Pro. Pass `--device mps`; set bf16 in Python for Apple GPU (MIT)
- [VibeVoice](https://github.com/microsoft/VibeVoice): Microsoft long-form ASR; official Gradio path auto-detects Apple MPS, and 7B FP16/BF16 uses ~17 GB so 32 GB M6 or M5 Pro is the comfortable floor (MIT)
- [vibevoice-mlx](https://github.com/gafiatulin/vibevoice-mlx): VibeVoice 1.5B / 7B TTS on Apple Silicon MLX; 7B fp16 peak ~21.7 GB, int8 ~14.9 GB, so 16 GB M6 for int8 and 24 GB+ for fp16 (MIT code; MIT weights)
- [Whisper](https://github.com/openai/whisper): OpenAI Whisper ASR; `large` needs ~10 GB and fits 16 GB M6; `large-v3` is comfortable on 24 GB+ (MIT)
- [Woosh](https://github.com/SonyResearch/Woosh): Sony AI sound-effect foundation model; official test scripts auto-select Apple MPS (MIT code; CC-BY-NC weights)

# Latency

Open-source **audio / music / speech** models split by latency class. Ranked in daily scout by **stars → stars/days-since-release → forks**. Entries note **CUDA only** vs **MLX-compatible** when discoverable from the repo description (verify README). Daily scout fills Realtime / Non-realtime when matches appear.

## Realtime

## Non-realtime

# Conditioning

Conditioning and control for open-source audio / music / speech models — how adapters and signals shape what a model responds to. Daily scout fills Adapters / Signals when matches appear.

## Adapters

ControlNet, T2I-Adapter, IP-Adapter, and audio counterparts / controllable-generation adapters.

## Signals

New or structured conditioning signals (chroma, structure, captions, melody/MIDI, reference audio, CLAP, and related).

# Model Types

Open-source audio / music / speech models organized by architecture family. Daily scout fills these subsections when matches appear.

## Diffusion

- [AudioLDM](https://audioldm.github.io/): latent diffusion text-to-audio / text-to-music generation
- [AudioX](https://github.com/ZeyueT/AudioX): unified anything-to-audio generation with a diffusion transformer (DiT)
- [DiffSinger](https://github.com/MoonInTheRiver/DiffSinger): singing voice synthesis via shallow diffusion
- [FoleyCrafter](https://foleycrafter.github.io/): video-to-audio foley generation on a frozen text-to-audio latent diffusion model
- [Magenta](https://github.com/magenta/symbolic-music-diffusion): symbolic music generation with diffusion models
- [Make-An-Audio](https://github.com/Text-to-Audio/Make-An-Audio): conditional diffusion model for high-fidelity text-to-audio
- [riffusion](https://github.com/riffusion/riffusion): Stable Diffusion fine-tuned for spectrogram music generation
- [riffusion-hobby](https://github.com/riffusion/riffusion-hobby): Stable Diffusion for real-time music generation
- [StableAudio](https://github.com/Stability-AI/stable-audio-tools): latent diffusion / DiT generative models for conditional audio (Stable Audio Open)

## Autoregressive

- [Audio-Flamingo-2](https://github.com/NVIDIA/audio-flamingo): audio-language model with a Qwen decoder-only backbone and gated audio cross-attention
- [Audio-Flamingo-3](https://huggingface.co/nvidia/audio-flamingo-3): large audio-language model for speech, sound, and music reasoning
- [AudioCraft](https://github.com/facebookresearch/audiocraft): MusicGen / AudioGen autoregressive transformers over EnCodec tokens
- [Bark](https://github.com/suno-ai/bark): GPT-style autoregressive text-prompted generative audio / TTS
- [ChatTTS](https://github.com/2noise/ChatTTS): LLaMA-style GPT that autoregressively emits VQ speech codes
- [chatterbox](https://github.com/resemble-ai/chatterbox): Llama T3 autoregressive speech-token LM with a flow-matching decoder
- [Covo-Audio](https://github.com/Tencent/Covo-Audio): 7B end-to-end audio language model (Whisper encoder + Qwen LLM)
- [csm](https://github.com/SesameAILabs/csm): dual Llama-style autoregressive transformers over Mimi RVQ tokens
- [Fish-Audio](https://github.com/fishaudio/fish-speech): Dual-AR TTS (slow LLM + fast residual codebook transformer)
- [GPT-SoVITS](https://github.com/RVC-Boss/GPT-SoVITS): GPT autoregressive text-to-semantic stage plus SoVITS acoustic stage
- [heartlib](https://github.com/HeartMuLa/heartlib): HeartMuLa hierarchical music language model over HeartCodec RVQ tokens
- [InspireMusic](https://github.com/FunAudioLLM/InspireMusic): Qwen-style autoregressive music LM plus super-resolution flow matching
- [Jukebox](https://github.com/openai/jukebox): hierarchical VQ-VAE plus sparse autoregressive transformers
- [MagentaRT](https://github.com/magenta/magenta-realtime): codec language model for live music (SpectroStream tokens + transformer)
- [metavoice-src](https://github.com/metavoiceio/metavoice-src): causal GPT over EnCodec tokens with diffusion waveform decoding
- [midi-lm](https://github.com/jeremyjordan/midi-lm): generative language modeling of MIDI files
- [MidiLLM](https://github.com/slSeanWU/MIDI-LLM): LLM for multitrack MIDI from free-form text
- [MusicLM](https://google-research.github.io/seanet/musiclm/examples/): hierarchical autoregressive music generation from text
- [tortoise-tts](https://github.com/neonbjb/tortoise-tts): multi-voice TTS; autoregressive prior plus a diffusion decoder
- [UniAudio](https://github.com/yangdongchao/UniAudio): multi-scale causal transformer over neural audio codec tokens
- [wavenet](https://github.com/ibab/tensorflow-wavenet): WaveNet dilated causal convolution speech / audio model
- [YuE](https://github.com/multimodal-art-projection/YuE): two-stage LLaMA-style autoregressive lyrics-to-song foundation model

- [ai-music-studio](https://github.com/pierrecinema/ai-music-studio) (Autoregressive): Free, open-source AI music studio and DAW for Windows. Make songs, seamless loops and stems with AI on your own PC (ACE-Step, MusicGen, Demucs), then arrange them in a full studio with mixer, piano roll and automation. Runs on CPU, NVIDIA, AMD and Intel. No account, no subscription
## Flow

- [ACE-Step-1.5](https://github.com/ace-step/ACE-Step-1.5): hybrid LM planner + DiT synthesizer trained with flow matching
- [audiobox](https://audiobox.metademolab.com/): Meta unified audio generation with conditional flow matching
- [MMAudio](https://github.com/hkchengrex/MMAudio): video-to-audio synthesis via conditional flow matching
- [OmniAudio](https://github.com/liuhuadai/OmniAudio): 360° video to spatial audio with a flow-matching diffusion transformer
- [Woosh](https://github.com/SonyResearch/Woosh): Sony AI sound-effect foundation model; latent DiT trained with flow matching

## GAN

- [hifi-gan](https://github.com/jik876/hifi-gan): GAN vocoder for high-fidelity speech synthesis
- [KittenTTS](https://github.com/KittenML/KittenTTS): compact StyleTTS-style TTS with an iSTFT / HiFi-GAN-like decoder
- [kokoro](https://github.com/hexgrad/kokoro): StyleTTS 2 inference graph with an iSTFTNet GAN vocoder
- [MelGAN](http://swpark.me/melgan/): non-autoregressive GAN vocoder
- [MuseGAN](https://github.com/salu133445/musegan): multi-track symbolic music generation with GANs
- [WaveGAN](https://github.com/chrisdonahue/wavegan): GAN for raw audio waveform synthesis

## Codec

- [AudioDec](https://github.com/facebookresearch/AudioDec): streaming high-fidelity neural audio codec
- [Descript audio codec](https://github.com/descriptinc/descript-audio-codec): RVQ neural codec for 16/24/44.1 kHz mono and stereo
- [Meta encodec](https://github.com/facebookresearch/encodec): deep-learning audio codec for mono 24 kHz and stereo 48 kHz

## Other

- [basic-pitch](https://github.com/spotify/basic-pitch): CNN audio-to-MIDI transcription with pitch-bend detection
- [Deep Speech](https://github.com/mozilla/DeepSpeech): RNN/CTC speech-to-text engine
- [EfficientAT](https://github.com/fschmid56/EfficientAT): efficient CNNs for AudioSet audio tagging
- [FastSpeech2](https://github.com/ming024/FastSpeech2): non-autoregressive transformer TTS
- [FAST-RIR](https://github.com/anton-jeran/FAST-RIR): neural diffuse room impulse response generator
- [Ito](https://github.com/lokutor-ai/ito): streaming TinyML on-device TTS for ESP32-S3
- [julius](https://github.com/julius-speech/julius): classical large-vocabulary continuous speech recognition
- [LibriSeVoc](https://github.com/csun22/Synthetic-Voice-Detection-Vocoder-Artifacts): vocoder-artifact detector for AI-synthesized voice
- [MIDI-DDSP](https://github.com/magenta/midi-ddsp?tab=readme-ov-file): hierarchical DDSP model for MIDI-to-audio synthesis
- [midi2voice](https://github.com/mathigatti/midi2voice): singing synthesis from MIDI
- [MusicGPT](https://github.com/gabotechs/MusicGPT): local LLM-based text-to-music generation
- [MusicVAE](https://github.com/magenta/magenta/blob/main/magenta/models/music_vae/README.md): hierarchical recurrent variational autoencoder for music
- [OpenVoice](https://github.com/myshell-ai/OpenVoice): VITS-style base TTS plus normalizing-flow tone-color conversion
- [piper](https://github.com/rhasspy/piper): fast local VITS-style neural TTS
- [pocketsphinx](https://github.com/cmusphinx/pocketsphinx): compact HMM speech recognizer
- [RAVE](https://github.com/acids-ircam/RAVE): realtime variational autoencoder for audio
- [Real-Time-Voice-Cloning](https://github.com/CorentinJ/Real-Time-Voice-Cloning): few-shot voice cloning (encoder + synthesizer + vocoder)
- [Retrieval-based-Voice-Conversion-WebUI](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI): retrieval-based singing / speech voice conversion
- [Sci-Phi](https://sci-phi-audio.github.io/demo/): LLM spatial-audio descriptor
- [Spleeter](https://github.com/deezer/spleeter): U-Net music source separation
- [stem-fission](https://github.com/facebookresearch/stem-fission): Mel-Band RoFormer music source separation conditioned on frozen PupuM2D embeddings
- [USS](https://github.com/bytedance/uss): universal source separation with weakly labelled data
- [Wavmark](https://github.com/wavmark/wavmark): neural audio watermarking model
- [Whisper](https://github.com/openai/whisper): encoder-decoder transformer for ASR, translation, and language ID

# Audio

## Benchmark

- [audio-ai-hub](https://github.com/BinWang28/audio-ai-hub): The hub for audio AI research: papers, open models, benchmarks & datasets across audio LLMs, speech recognition, TTS, music & audio generation
- [HEAR](https://hearbenchmark.com/hear-leaderboard.html): Holistic Evaluation of Audio Representations
- [MSEB](https://research.google/blog/from-waveforms-to-wisdom-the-new-benchmark-for-auditory-intelligence/): The Massive Sound Embedding Benchmark (MSEB) from Google Research
- [PaperWithCode](https://paperswithcode.com/area/audio): SoTA audio benchmarks on Paper with Code
- [PaperWithCode](https://paperswithcode.com/area/music): SoTA music benchmarks on Paper with Code
- [SAILResearch](https://github.com/SAILResearch/awesome-foundation-model-leaderboards?tab=readme-ov-file#audio): A list of audio model ranking from Sail Research
- [state-of-open-audio](https://huggingface.co/spaces/eustlb/state-of-open-audio): The State of Open Source Audio — open audio models across 7 tasks, and who ships them

## Dataset

- [HuggingFace](https://huggingface.co/datasets?modality=modality:audio): datasets with tag "audio" on Hugging Face
- [Kaggle](https://www.kaggle.com/datasets?search=audio): datasets with tag "audio" on Kaggle
- [PaperWithCode](https://paperswithcode.com/datasets?mod=audio&page=1): datasets with tag "audio" on Paper with Code

## Annotation

- [audino](https://github.com/midas-research/audino): Open source audio annotation tool for humans

## Model

- [HuggingFace](https://huggingface.co/models?other=audio): models with tag "audio" on Hugging Face
- [Kaggle](https://www.kaggle.com/models?query=audio): models with tag "audio" on Kaggle
- [Audio-Flamingo-2](https://github.com/NVIDIA/audio-flamingo): Audio Flamingo 2: An Audio-Language Model with Long-Audio Understanding and Expert Reasoning Abilities
- [Audio-Flamingo-3](https://huggingface.co/nvidia/audio-flamingo-3): Audio Flamingo 3 (AF3) is a fully open, state-of-the-art Large Audio-Language Model (LALM) that advances reasoning and understanding across speech, sounds, and music
- [Covo-Audio](https://github.com/Tencent/Covo-Audio): Covo-Audio is a 7B-parameter end-to-end large audio language model that directly processes continuous audio inputs and generates audio outputs within a single unified architecture
- [Sci-Phi](https://sci-phi-audio.github.io/demo/): A Large Language Model Spatial Audio Descriptor

## Security

- [audio-steganography-algorithms](https://github.com/ktekeli/audio-steganography-algorithms): A Library of Audio Steganography & Watermarking Algorithms
- [LibriSeVoc](https://github.com/csun22/Synthetic-Voice-Detection-Vocoder-Artifacts): AI-Synthesized Voice Detection Using Neural Vocoder Artifacts, CVPR Workshop on Media Forensic 2023
- [SynthID](https://github.com/google-deepmind/synthid-text): This repository provides a reference implementation of the SynthID Text watermarking and detection capabilities for the research paper published in Nature. It is not intended for production use
- [Wavmark](https://github.com/wavmark/wavmark): AI-based Audio Watermarking Tool

## Framework

- [yup](https://github.com/kunitoki/yup): The modern framework optimized for realtime audio and GPU-native creative software

# Music

## Model

- [HuggingFace](https://huggingface.co/models?other=music): models with tag "music" on Hugging Face
- [HuggingFace](https://huggingface.co/models?pipeline_tag=text-to-audio): text-to-audio models on Hugging Face
- [ACE-Step-1.5](https://github.com/ace-step/ACE-Step-1.5): a highly efficient open-source music foundation model that brings commercial-grade generation to consumer hardware
- [heartlib](https://github.com/HeartMuLa/heartlib): HeartMuLa Official Repo: The Most Powerful Open-Source Music Generation Model of 2026
- [YuE](https://github.com/multimodal-art-projection/YuE): Open Full-song Music Generation Foundation Model, something similar to Suno.ai but open

## Benchmark

- [PaperWithCode](https://paperswithcode.com/sota/text-to-music-generation-on-musiccaps): Text-to-Music Generation on MusicCaps
- [MusGO_framework](https://roserbatlleroca.github.io/MusGO_framework/index.html): MusGO Framework- Assessing Openness in Music-Generative AI

## Analysis

- [audiomentations](https://github.com/iver56/audiomentations): A Python library for audio data augmentation. Inspired by albumentations. Useful for machine learning
- [AudioMuse-AI](https://github.com/NeptuneHub/AudioMuse-AI): AudioMuse-AI uses sonic analysis to rediscover forgotten songs, uncover hidden connections in your music library, and generate intelligent playlists for Navidrome, Jellyfin, LMS, Lyrion, Emby and Plex: no metadata or external services required
- [AugLy](https://github.com/facebookresearch/AugLy): A data augmentations library for audio, image, text, and video
- [basic-pitch](https://github.com/spotify/basic-pitch): A lightweight yet powerful audio-to-MIDI converter with pitch bend detection
- [Beets](https://beets.io/): a music library manager and MusicBrainz tagger
- [DDSP](https://github.com/magenta/ddsp): DDSP is a library of differentiable versions of common DSP functions (such as synthesizers, waveshapers, and filters). This allows these interpretable elements to be used as part of an deep learning model, especially as the output layers for audio generation
- [dejavu](https://github.com/worldveil/dejavu): Audio fingerprinting and recognition in Python
- [EfficientAT](https://github.com/fschmid56/EfficientAT): This repository aims at providing efficient CNNs for Audio Tagging. We provide AudioSet pre-trained models ready for downstream training and extraction of audio embeddings
- [Essentia](https://github.com/MTG/essentia): open-source C++ library for audio analysis and audio-based music information retrieval
- [jams](https://github.com/marl/jams): A JSON Annotated Music Specification for Reproducible MIR Research
- [Librosa](https://github.com/librosa/librosa): Python library for audio and music analysis
- [machinehearing](https://github.com/jonnor/machinehearing): Machine Learning applied to sound
- [machinelistening](https://machinelistening.github.io): The slides & materials for the lecture Computational Analysis of Sound and Music at TU Ilmenau
- [Madmom](https://github.com/CPJKU/madmom): Python audio and music signal processing library
- [MIDI-DDSP](https://github.com/magenta/midi-ddsp?tab=readme-ov-file): MIDI-DDSP is a hierarchical audio generation model for synthesizing MIDI expanded from DDSP
- [Mirdata](https://github.com/mir-dataset-loaders/mirdata): Python library for working with Music Information Retrieval datasets
- [msaf](https://msaf.readthedocs.io/en/latest/#): a python package for the analysis of music structural segmentation algorithms
- [mutagen](https://mutagen.readthedocs.io/en/latest/#): a Python module to handle audio metadata
- [nnAudio](https://github.com/KinWaiCheuk/nnAudio): Audio processing by using pytorch 1D convolution network
- [OpenSmile](https://github.com/audeering/opensmile): The Munich Open-Source Large-Scale Multimedia Feature Extractor
- [Partitura](https://github.com/CPJKU/partitura): A python package for handling modern staff notation of music
- [Pedalboard](https://github.com/spotify/pedalboard?tab=readme-ov-file): A Python library for working with audio
- [pyAudioAnalysis](https://github.com/tyiannak/pyAudioAnalysis/): Python Audio Analysis Library: Feature Extraction, Classification, Segmentation and Applications
- [soundata](https://github.com/soundata/soundata): Python library for downloading, loading, and working with sound datasets
- [speex](https://github.com/xiph/speex): Speex voice codec mirror - THIS IS A MIRROR, DEVELOPMENT HAPPENS AT https://gitlab.xiph.org/xiph/speex
- [TinyTag](https://github.com/devsnd/tinytag): a Python library for reading audio file metadata
- [TorchAudio](https://github.com/pytorch/audio): Data manipulation and transformation for audio signal processing, powered by PyTorch

## Production

- [anklang](https://github.com/tim-janik/anklang): MIDI and Audio Synthesizer and Composer
- [AudioDec](https://github.com/facebookresearch/AudioDec): An Open-source Streaming High-fidelity Neural Audio Codec
- [DeepAFx](https://github.com/adobe-research/DeepAFx?tab=readme-ov-file): Third-party audio effects plugins as differentiable layers within deep neural networks
- [Dplug](https://github.com/AuburnSounds/Dplug): Make VST2 / VST3 / AU / AAX / CLAP / LV2 / FLP plug-ins for Linux/macOS/Windows, using D
- [FAST-RIR](https://github.com/anton-jeran/FAST-RIR): This is the official implementation of our neural-network-based fast diffuse room impulse response generator (FAST-RIR) for generating room impulse responses (RIRs) for a given rectangular acoustic environment
- [FoleyCrafter](https://foleycrafter.github.io/): FoleyCrafter is a video-to-audio generation framework which can produce realistic sound effects semantically relevant and synchronized with videos
- [matchering](https://github.com/sergree/matchering): open source audio matching and mastering
- [milimomusic](https://github.com/mainza-ai/milimomusic): Open-source AI music generation, neural transcription, multitrack DAW, stem separation, and music video studio powered by MiniMax Music 3
- [OpenVINO](https://github.com/intel/openvino-plugins-ai-audacity/tree/main): OpenVINO AI effects for Audacity (Windows, Linux)
- [Spleeter](https://github.com/deezer/spleeter): Deezer source separation library including pretrained models
- [stem-fission](https://github.com/facebookresearch/stem-fission): Meta FAIR music source separation into vocals, drums, bass, and other, plus a vocal dereverb model (MIT)
- [TuneFlow](https://github.com/tuneflow/tuneflow-py): TuneFlow is a next-gen DAW that aims to boost music making productivity through the power of AI
- [USS](https://github.com/bytedance/uss): This is the PyTorch implementation of the Universal Source Separation with Weakly labelled Data
- [Woosh](https://github.com/SonyResearch/Woosh): Public release of the Sound Effect Foundation model by Sony AI

- [uvrstem](https://github.com/marrionesa/uvrstem): UVR Stem: desktop audio source separation with a Rust processing engine
## Generation

- [ai-dj](https://github.com/innermost47/ai-dj): AI music generation for live performance - Standalone (Ableton Link) + VST3/AU. 8 tracks, 9 AI models. It occasionally hallucinates. Not a song generator - you still have to do the work. Stay human
- [Amphion](https://github.com/open-mmlab/Amphion): Amphion is a toolkit for Audio, Music, and Speech Generation
- [audiobox](https://audiobox.metademolab.com/): Audiobox is Meta’s new foundation research model for audio generation. It can generate voices and sound effects using a combination of voice inputs and natural language text prompts
- [AudioCraft](https://github.com/facebookresearch/audiocraft): a PyTorch library for deep learning research on audio generation. AudioCraft contains inference and training code for two state-of-the-art AI generative models producing high-quality audio: AudioGen and MusicGen
- [AudioGPT](https://github.com/AIGC-Audio/AudioGPT): AudioGPT: Understanding and Generating Speech, Music, Sound, and Talking Head
- [AudioLDM](https://audioldm.github.io/): This toolbox aims to unify audio generation model evaluation for easier comparison
- [AudioX](https://github.com/ZeyueT/AudioX): A Unified Framework for Anything-to-Audio Generation
- [awesome-YuE](https://github.com/RevolutionLA/awesome-YuE): Curated list of the YuE / YuE2 open-source music generation ecosystem — UIs, quantization, ComfyUI nodes, Mac/MLX ports, cloud serving & tutorials. 70+ projects
- [Bark](https://github.com/suno-ai/bark): Bark is Suno's open-source text-to-speech+ model. Text-Prompted Generative Audio Model
- [ComfyUI-FL-YuE2](https://github.com/filliptm/ComfyUI-FL-YuE2): YuE2 music generation and an editable piano roll for ComfyUI
- [ComfyUI-MiniMax-Music-Production-Toolkit](https://github.com/jplenio/ComfyUI-MiniMax-Music-Production-Toolkit): Complete Production Environment for professional MiniMax Music 3 audio generation, including Prompt Generation, Metadata generation including Cover Art, Sound Enhancement to improve Minimax weaknesses, mastering, and saving in various file formats
- [ComfyUI-SongScribe](https://github.com/TheLocalLab/ComfyUI-SongScribe): AI music prompt nodes for ComfyUI — 73 style presets plus song analysis for MiniMax Music 3 and YuE2. Runs on CPU
- [ComfyUI_FL-HeartMuLa](https://github.com/filliptm/ComfyUI_FL-HeartMuLa): FL HeartMuLa - Multilingual AI music generation nodes for ComfyUI. Generate full songs with lyrics using HeartMuLa
- [ComfyUI_YuE](https://github.com/smthemex/ComfyUI_YuE): YuE is a groundbreaking series of open-source foundation models designed for music generation, specifically for transforming lyrics into full songs (lyrics2song). you can use it in comfyUI
- [Diffuser](https://github.com/huggingface/diffusers): Diffusers is the go-to library for state-of-the-art pretrained diffusion models for generating images, audio, and even 3D structures of molecules
- [genmusic_demo_list](https://github.com/affige/genmusic_demo_list): a list of demo websites for automatic music generation research
- [InspireMusic](https://github.com/FunAudioLLM/InspireMusic): InspireMusic: A Unified Framework for Music, Song, Audio Generation
- [Jukebox](https://github.com/openai/jukebox): A generative model for music
- [Magenta](https://github.com/magenta/symbolic-music-diffusion): symbolic music generation with diffusion models
- [MagentaRT](https://github.com/magenta/magenta-realtime): a Python library for live music audio generation on your local device
- [Make-An-Audio](https://github.com/Text-to-Audio/Make-An-Audio): a conditional diffusion probabilistic model capable of generating high fidelity audio efficiently from X modality
- [MG²](https://github.com/shaopengw/Awesome-Music-Generation): Awesome music generation model——MG²
- [midi-lm](https://github.com/jeremyjordan/midi-lm): Generative modeling of MIDI files
- [MidiLLM](https://github.com/slSeanWU/MIDI-LLM): an LLM for generating multitrack MIDI music from free-form text prompts
- [MidiTok](https://github.com/Natooz/MidiTok): MIDI / symbolic music tokenizers for Deep Learning models
- [minimax-music-ui](https://github.com/adambenhassen/minimax-music-ui): Suno-style web UI for a self-hosted MiniMax-Music3 inference server
- [MMAudio](https://github.com/hkchengrex/MMAudio): Taming Multimodal Joint Training for High-Quality Video-to-Audio Synthesis
- [MuseGAN](https://github.com/salu133445/musegan): An AI for Music Generation
- [MusicLM](https://google-research.github.io/seanet/musiclm/examples/): a model generating high-fidelity music from text descriptions
- [MusicVAE](https://github.com/magenta/magenta/blob/main/magenta/models/music_vae/README.md): A hierarchical recurrent variational autoencoder for music
- [muspy](https://salu133445.github.io/muspy/): an open source Python library for symbolic music generation
- [muzic](https://github.com/microsoft/muzic): Music Understanding and Generation with Artificial Intelligence
- [OmniAudio](https://github.com/liuhuadai/OmniAudio): a model for generating spatial audio from 360-degree videos
- [RAVE](https://github.com/acids-ircam/RAVE): Official implementation of the RAVE model: a Realtime Audio Variational autoEncoder
- [riffusion](https://github.com/riffusion/riffusion): Stable diffusion for real-time music generation
- [riffusion-hobby](https://github.com/riffusion/riffusion-hobby): Stable diffusion for real-time music generation
- [StableAudio](https://github.com/Stability-AI/stable-audio-tools): Generative models for conditional audio generation
- [SunoMCP](https://github.com/AceDataCloud/SunoMCP): MCP server for Suno AI music generation, lyrics, and cover workflows via Ace Data Cloud
- [TorchSynth](https://github.com/torchsynth/torchsynth): A GPU-optional modular synthesizer in pytorch, 16200x faster than realtime, for audio ML researchers
- [UniAudio](https://github.com/yangdongchao/UniAudio): The Open Source Code of UniAudio
- [Vision2Audio](https://github.com/Xiaohao-Liu/Awesome-Vison2Audio): A curated list of Vision (video/image) to Audio Generation
- [WaveGAN](https://github.com/chrisdonahue/wavegan): WaveGAN: Learn to synthesize raw audio with generative adversarial networks

- [MIDI-GPT](https://github.com/Metacreation-Lab/MIDI-GPT): GPT-2 transformer for controllable, multitrack symbolic music generation
- [soundstorm](https://github.com/RhythrosaLabs/soundstorm): AI-powered audio manipulation studio — sample pack creation, algorithmic composition, text-to-audio generation, and ChatGPT on one screen
# Speech

## Model

- [HuggingFace](https://huggingface.co/models?pipeline_tag=automatic-speech-recognition): speech recognition models on Hugging Face
- [HuggingFace](https://huggingface.co/models?pipeline_tag=text-to-speech): text-to-speech models on Hugging Face
- [ChatTTS](https://github.com/2noise/ChatTTS): A generative speech model for daily dialogue
- [csm](https://github.com/SesameAILabs/csm): A Conversational Speech Generation Model
- [Fish-Audio](https://github.com/fishaudio/fish-speech): Fish Audio S2 Pro is the most advanced multimodal model developed by Fish Audio
- [metavoice-src](https://github.com/metavoiceio/metavoice-src): Foundational model for human-like, expressive TTS

## Benchmark

- [ArtificialAnalysis](https://artificialanalysis.ai/speech-to-text): Speech to Text AI Model & Provider Leaderboard on Artificial Analysis
- [ArtificialAnalysis](https://artificialanalysis.ai/text-to-speech): Text to Speech AI Model & Provider Leaderboard on Artificial Analysis
- [benchmarks](https://github.com/coval-ai/benchmarks): Reproducible voice-AI benchmarking — TTS / STT latency and accuracy

## Recognition

- [annyang](https://github.com/TalAter/annyang): Speech recognition for your site
- [AudenAI](https://github.com/AudenAI/Auden): A comprehensive toolbox for audio & multimodal understanding tasks including ASR, CLAP, audio captioning, speaker identification, speech-llm and more
- [Deep Speech](https://github.com/mozilla/DeepSpeech): Mozilla's open-source speech-to-text engine
- [espnet](https://github.com/espnet/espnet): End-to-End Speech Processing Toolkit
- [FunASR](https://github.com/alibaba-damo-academy/FunASR): A Fundamental End-to-End Speech Recognition Toolkit and Open Source SOTA Pretrained Models
- [julius](https://github.com/julius-speech/julius): Open-Source Large Vocabulary Continuous Speech Recognition Engine
- [Kaldi ASR](https://kaldi-asr.org/): open-source speech recognition toolkit written in C++
- [NeMo](https://github.com/NVIDIA/NeMo): a framework for generative AI
- [NeuralSpeech](https://github.com/microsoft/NeuralSpeech): a research project at Microsoft Research Asia, which focuses on neural network based speech processing, including automatic speech recognition (ASR), text-to-speech synthesis (TTS), spatial audio synthesis, video dubbing, etc
- [PaddleSpeech](https://github.com/PaddlePaddle/PaddleSpeech?tab=readme-ov-file): Easy-to-use Speech Toolkit including Self-Supervised Learning model, SOTA/Streaming ASR with punctuation, Streaming TTS with text frontend, Speaker Verification System, End-to-End Speech Translation and Keyword Spotting
- [pocketsphinx](https://github.com/cmusphinx/pocketsphinx): A small speech recognizer
- [RealTimeSTT](https://github.com/KoljaB/RealtimeSTT): A robust, efficient, low-latency speech-to-text library with advanced voice activity detection, wake word activation and instant transcription
- [Speech](https://github.com/NVIDIA-NeMo/Speech): A scalable generative AI framework built for researchers and developers working on Large Language Models, Multimodal, and Speech AI (Automatic Speech Recognition and Text-to-Speech)
- [speech_to_text](https://github.com/csdcorp/speech_to_text): A Flutter plugin that exposes device specific text to speech recognition capability
- [speechbrain](https://speechbrain.github.io/): an open-source and all-in-one conversational AI toolkit based on PyTorch
- [Whisper](https://github.com/openai/whisper): a multitasking model that can perform multilingual speech recognition, speech translation, and language identification

- [sokhan](https://github.com/Abolfazlrwm/sokhan): Persian speech-to-text in your browser or on your own server. Transcribe voice messages, export subtitles, and integrate with Telegram or MCP
## Production

- [Descript audio codec](https://github.com/descriptinc/descript-audio-codec): State-of-the-art audio codec with 90x compression factor. Supports 44.1kHz, 24kHz, and 16kHz mono/stereo audio
- [Descript audio tools](https://github.com/descriptinc/audiotools): Object-oriented handling of audio data, with GPU-powered augmentations, and more
- [Meta encodec](https://github.com/facebookresearch/encodec): State-of-the-art deep learning based audio codec supporting both mono 24 kHz audio and stereo 48 kHz audio

## Synthesis

- [chatterbox](https://github.com/resemble-ai/chatterbox): Resemble AI's first production-grade open source TTS model
- [Coqui TTS](https://github.com/coqui-ai/TTS): a deep learning toolkit for Text-to-Speech, battle-tested in research and production
- [DiffSinger](https://github.com/MoonInTheRiver/DiffSinger): singing voice synthesis via shallow diffusion mechanism
- [elevenlabs](https://github.com/elevenlabs/elevenlabs-python): The official Python API for ElevenLabs Text to Speech
- [FastSpeech2](https://github.com/ming024/FastSpeech2): An implementation of Microsoft's "FastSpeech 2: Fast and High-Quality End-to-End Text to Speech"
- [GPT-SoVITS](https://github.com/RVC-Boss/GPT-SoVITS): 1 min voice data can also be used to train a good TTS model! (few shot voice cloning)
- [hifi-gan](https://github.com/jik876/hifi-gan): Generative Adversarial Networks for Efficient and High Fidelity Speech Synthesis
- [kokoro](https://github.com/hexgrad/kokoro): an open-weight TTS model with 82 million parameters
- [lyrebird](https://github.com/lyrebird-voice-changer/lyrebird): Simple and powerful voice changer for Linux, written with Python & GTK
- [MelGAN](http://swpark.me/melgan/): Unofficial PyTorch implementation of MelGAN vocoder
- [midi2voice](https://github.com/mathigatti/midi2voice): Singing synthesis from MIDI file
- [OpenVoice](https://github.com/myshell-ai/OpenVoice): Instant voice cloning by MyShell
- [Pandrator](https://github.com/lukaszliniewicz/Pandrator): Turn PDFs and EPUBs into audiobooks; subtitles or videos into dubbed videos (including translation), and more. For free. Pandrator uses local models, including voice-cloning (instant, RVC-enhanced, XTTS fine-tuning) and LLM processing. It aspires to be a user-friendly app with a GUI, an installer and all-in-one packages
- [Real-Time-Voice-Cloning](https://github.com/CorentinJ/Real-Time-Voice-Cloning): Clone a voice in 5 seconds to generate arbitrary speech in real-time
- [Retrieval-based-Voice-Conversion-WebUI](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI): Voice data <= 10 mins can also be used to train a good VC model!
- [tortoise-tts](https://github.com/neonbjb/tortoise-tts): A multi-voice TTS system trained with an emphasis on quality
- [TTS-arxiv-daily](https://github.com/liutaocode/TTS-arxiv-daily?tab=readme-ov-file): Automatically Update Text-to-speech (TTS) Papers Daily using Github Actions (Update Every 12th hours)
- [tts-generation-webui](https://github.com/rsxdalv/tts-generation-webui): TTS Generation Web UI (Bark, MusicGen + AudioGen, Tortoise, RVC, Vocos, Demucs, SeamlessM4T, MAGNet)
- [wavenet](https://github.com/ibab/tensorflow-wavenet): A TensorFlow implementation of DeepMind's WaveNet paper
- [TTS-Audio-Suite](https://github.com/diodiogod/TTS-Audio-Suite): A ComfyUI custom node integration for local multi-engine multi-language Text-to-Speech and Voice Conversion. Supports: RVC, Echo-TTS, Qwen3-TTS, Cozy Voice 3, Step Audio EditX, IndexTTS-2, Chatterbox (classic and multilingual), F5-TTS, Higgs Audio 2, 3, and VibeVoice with unlimited text length, SRT timing, Character support, and many audio tools
- [any-audio](https://github.com/cloudoyx/any-audio): Agent-led audio production toolkit: sampled instruments, timeline-based arranging, sound effects, TTS, multitrack mixing, and video muxing
- [low-budget-high-performance](https://github.com/hanxiao/low-budget-high-performance): Teach your RSI agent to run the strongest open-weight baseline on the cheapest GCP GPU across LLM, Image, Video, and Audio (Pareto catalog + remote MCP)
