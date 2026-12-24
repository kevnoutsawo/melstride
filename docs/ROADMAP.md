# Melstride roadmap

Melstride is the private inference engine. Miril is the first independent client.
Keep speech first. The Rust library, CLI and HTTP API share the same model
registry and runner protocol. Release only after repeatable stability checks.

See [CPU validation](VALIDATION.md) for the first post-split measurements.

## Current milestone

- [x] Phase 4 slices 1 and 2. Shared process supervisor for Parakeet and Whisper.
- [x] Standalone Rust workspace, local transcription library, CLI, private desktop
  socket, guarded server profile and a separate configuration and model store.
- [x] CPU regression coverage for padded Whisper timestamps and offline Miril integration.
- [ ] Reproduce cold/warm runs under concurrency on a clean second machine.
  Confirm no orphan runners after timeouts, eviction, disconnect or restart.
  Compare with the [pre-split baselines](BASELINES.md). Report warm p50/p95,
  IPC, engine overhead, resident memory, and accuracy by model and hardware.
  Warm p50 budgets are 1 ms IPC and 5 ms total non-model work on T1.
- [x] Phase 4 slice 3. Optional llama.cpp CPU runner on the shared supervisor.
  Verified Qwen2.5 0.5B via plain and streamed chat completions on Linux.
- [ ] Validate runner availability before advertising downloaded chat models,
  repeat under contention, and verify cancellation and shutdown races.
- [ ] Validate Windows and macOS builds and runner pipe isolation.
- [x] Phase 4 slice 4. [Optional ONNX Runtime CPU runner](VAD.md) with
  Silero v6 clip analysis via Rust and CLI. Real model verified on Linux.
- [ ] Validate real ONNX inference on macOS and Windows. Add model registry
  support and streaming VAD sessions before enabling automatic recording.
- [ ] Follow with cloud runners. Benchmark before changing defaults.

## Phase 4 requirement — minimal installation and on-demand backends

The standard installation contains the engine alone. Every inference backend,
accelerator, model and cloud integration is opt-in. A transcription-only user
should never have to install ONNX Runtime or llama.cpp.

- [x] Build the engine alone by default. The CI workflow checks dependencies
  and output files before building the full workspace.
- [x] Add [Linux x86-64 staging, catalog generation and offline checks](BACKENDS.md#stage-linux-runners).
- [ ] Verify packaged distributions on Linux, macOS and Windows.
- [x] Start no inference processes at idle startup. Make preload explicit,
  retain configurable idle eviction and support immediate unload.
- [x] [Managed CLI installs](BACKENDS.md) from a trusted local catalog. Resolve
  model runtimes, check OS, architecture, version, size and digest, then reuse
  runners across models offline. HTTP inference cannot install executables.
- [x] Read backend pins from the engine build or an explicit local catalog.
  Keep file locks, size checks, SHA-256 verification and atomic activation.
- [ ] For the first packaged target, add reviewed HTTPS release URLs, sizes
  and SHA-256 digests to `crates/melstride/backends.json`. Use Melstride releases
  for custom runners and official upstream releases for compatible libraries.
  Verify a clean first pull and offline reuse before shipping that target.

## Distribution backlog

- Design a signed remote catalog when runners need updates independent of
  engine releases. Cover key rotation, rollback and package retention then.
- Report backend versions and dependent models. Support removal without
  breaking active sessions, and test disk recovery and upgrades.

These improvements do not block the first release.

## Release sequence

5. Linux x86-64 alpha. Validate WAV normalization, extend optional MP3/FLAC decoding beyond CLI transcription,
   benchmark CPU and Vulkan, finish package and native license review, verify a
   clean installation and SDK examples. Add speech generation only after voice
   permissions, watermarking and the generation safety checks are in place.
6. Support the Miril client with partial transcripts, cancellation, VAD and
   optional denoising. Retain denoising only if word error rate improves.
7. Expand voices, realtime transport, accessibility and SDK coverage.
8. Studio and consent-gated `CloneVoice`. Keep voice references local by default.
9. Server quotas, rate limits, provider usage, metering, accelerator packs,
   auto-tuning and Melstride Cloud. Separate reported charges from estimates.

The SDK and hosted products are planned. No hosted billing is active.

## Hardware tiers

`melstride` sorts every machine into a tier (`HardwareProfile::tier()` in
`crates/melstride-models/src/profiler.rs`, shown by `melstride ls` and `GET /healthz`).
Each registry model declares the lowest tier it is comfortable on (`min_tier`
in `crates/melstride-models/manifest.toml`); below it the model is shown as "slow".

| Tier | Requirement | Example machine | Models with this `min_tier` |
|---|---|---|---|
| T0 | Below T1: < 8 GB RAM, < 4 physical cores, or no AVX2/NEON | Pre-2014 laptop, Raspberry Pi 4 (4 GB) | `whisper:tiny`, `whisper:base`, `qwen2.5:0.5b` |
| T1 | >= 8 GB RAM, >= 4 physical cores, AVX2 or NEON; no usable GPU | i7-1255U laptop, 16 GB, iGPU only | `whisper:small`, `llama3.2:1b`, `gemma2:2b` |
| T2 | T1 + >= 4 GB dedicated VRAM, or >= 16 GB unified memory | GTX 1650 (4 GB), M1 16 GB | `whisper:medium`, `whisper:large-v3-turbo`, `llama3.2:3b`, `phi3:mini` |
| T3 | T1 + >= 8 GB VRAM, or >= 32 GB unified | RTX 3060/4060, M2 Pro 32 GB | `whisper:large-v3` |
| T4 | T1 + >= 16 GB VRAM, or >= 64 GB unified | RTX 4080/4090, M3 Max 64 GB | none yet (larger chat models, Phase 4+) |

Unified memory counts at a quarter of total RAM so 16/32/64 GB line up with
the 4/8/16 GB VRAM steps (the OS and apps share that pool). Thresholds carry
a little slack (7000 MiB for "8 GB") because firmware reserves part of RAM.
Tiers measure memory and ISA, not CPU speed (an 8 GB Raspberry Pi 4 counts as
T1); the auto-tune sweep (Phase 9) corrects for that per fingerprint.
Budgets above are set for T1, the most common machine and the one we must
not leave behind.


## Capability scope

Decided 2026-12-06. Melstride covers speech in and speech out, plus speech
enhancement. Breadth is not what sets it apart: hosted APIs (ElevenLabs:
TTS, STT, sound effects, music, voice isolation) and local servers (LocalAI)
already bundle many audio tasks behind one API. Melstride competes on latency,
hardware adaptation, desktop integration, and consent-gated cloning, and
every extra capability costs registry entries, licence checks, tier tuning,
tests, and hardware-matrix runs.

A new capability ships only when all four hold:

1. It serves voice users, or developers have asked for it.
2. A model with a permissive licence exists (checked against the model card,
   as registry v2 already requires).
3. It runs acceptably at some declared `min_tier`, or the cloud runner provides it.
4. If it generates audio, its output goes through the watermark + C2PA stage.

Music, sound-effect, and general sound generation fail rules 1–3 today: the
models are mostly PyTorch and GPU-only, which would force a Python runtime into
the base install and leave T1 behind, and their licences are often
non-commercial or revenue-capped. If one is added later it goes through the
cloud runner first, or an opt-in GPU pack, never the base install. Only then
generalise the runner protocol so a pack can register capabilities without core
changes; until a real non-speech capability exists, a new capability is a
`Capability` variant, a trait, an endpoint, and registry entries.
