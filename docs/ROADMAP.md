# Melstride roadmap

Melstride is a local-first audio inference engine. Miril is its first independent client.
Keep speech first. The Rust library, CLI and HTTP API share the same model
registry and runner protocol. Release only after repeatable stability checks.

See [CPU validation](VALIDATION.md) for the first post-split measurements.

## Current milestone — Phase 5 public developer alpha

`v0.1.0-alpha.2` provides unsigned CPU builds for Linux x64, Windows x64 and
macOS arm64 with Whisper and Parakeet transcription. Compared with
`v0.1.0-alpha.1`, which has the same file names, it adds 18 experimental
transcription entries (26 variants in total, only 6 of the 18 tried, on one
Linux CPU) and an experimental Rust streaming API; the CLI stays offline
(whole-file). The source builds on all three platforms. See
[RELEASE_NOTES.md](../RELEASE_NOTES.md) for install steps and checks. The
original alpha.1 checklist below is kept as history.

Follow the [release checklist](RELEASE.md). The source build and the
published package have separate verification steps.

Open work after alpha.2:

- [ ] Run the 12 untried experimental entries, or keep them labelled untried.
  They are explicit opt-in through `melstride ls`.
  [MODELS.md](MODELS.md) is the status list.

Alpha.1 checklist, kept as history (unchecked items were not closed in this
file):

- [x] Scan all 12 commits through `c297373` and the 21 historical workflow
  logs for secrets. The only history match was a catalog key variable.
- [x] Verify a clean local catalog install, Whisper Tiny pull, offline reuse,
  and matching CLI, HTTP and Rust SDK transcripts on Linux.
- [x] Generate notices for the two default CPU binaries from the locked
  dependency graph, Rust toolchain and native source attributions.
- [ ] Resolve remaining [license review items](LICENSING.md) and review
  the final diff, repository history, logs and artifact visibility.
- [x] Validate decoder memory limits, keep-alive handling, loopback proxy
  isolation and a distinct prerelease runner directory.
- [x] Exclude the Kestrel segmentation port from both Linux packages.
  Confirm both variants match reference transcripts and work offline locally.
- [ ] Repeat compatibility and performance checks on Ubuntu 22.04 release artifacts.
- [ ] Stage the CLI, optional runners, notices and checksums privately.
- [ ] Pin reviewed HTTPS assets and hashes in the production backend catalog.
- [ ] Repeat clean installation, first pull and offline reuse with staged binaries.
- [ ] Recheck onboarding and the agent prompt against the release candidate.
- [ ] After approval, make the repository public, publish the alpha and
  verify anonymous downloads from a clean environment.

## Phase 4 implementation and remaining validation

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
- [ ] After alpha, add opt-in cloud runners. Benchmark before changing defaults.

## Phase 4 milestone — inference optimization

Follow the [optimization protocol](PERFORMANCE.md). Measure every runner on representative
hardware. Start with CPU transcription. Preserve a minimal default install,
offline use, manual overrides and lazy loading.

- [x] Compare GCC 11, GCC 13 and Clang on the same Linux CPU with
  matched inputs, instruction sets, thread counts and Rust toolchain.
- [x] Evaluate GGML link-time optimization, profile-guided optimization
  and native CPU tuning. Keep native builds local and PGO experimental.
- [x] Add opt-in thread calibration for one CPU and model at a time.
  Preserve explicit settings and skip tuning on startup.
- [x] Select compatible Linux x86-64 CPU variants before download and
  provide a baseline package. Reject prebuilt overrides during packaging.
- [x] Read PCM directly into the sample buffer and measure transfer time
  and peak memory with warm runners.
- [x] Add matched-report regression checks and informational CI timing.
- [x] Compare GCC 11 and 12 packages against local inference on Intel and
  AMD. [GCC 12 passed all eight comparisons](https://github.com/kevnoutsawo/melstride/commit/c297373) and retained the glibc 2.35 ceiling.
- [ ] Extend the [first measurements](PERFORMANCE.md#first-cpu-measurements)
  on a second machine. Investigate Parakeet tail latency and its 5.41 ms
  overhead result. Require T1 warm medians within 1 ms for IPC and 5 ms
  for total non-model work. Track p95, cold load, peak RSS and accuracy
  on repeatable hardware before changing defaults.
- [ ] Test both packages across supported CPUs, including a physical CPU
  without AVX2. Add accelerator variants after device and driver validation.
- [ ] Deferred, nonblocking: Voxtral Realtime Q4 optimization. See
  [STREAMING.md](STREAMING.md) for the CPU default timeout. Compare CPU and
  GPU latency, throughput, accuracy and memory before changing defaults.
  Make no realtime claim.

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

5. Ship the Linux CPU transcription alpha above. After initial release,
   schedule cloud runners, broader format support, Vulkan, additional
   models and physical testing on more CPU generations. Speech generation
   requires voice permissions, watermarking and safety checks in Phase 7.
6. Support the Miril client with partial transcripts, cancellation, VAD and
   optional denoising. Retain denoising only if word error rate improves.
7. Expand voices, realtime transport, accessibility and SDK coverage.
8. Studio and consent-gated `CloneVoice`. Keep voice references local by default.
9. Server quotas, rate limits, provider usage, metering, accelerator packs,
   auto-tuning and Melstride Cloud. Separate reported charges from estimates.

Hosted products are not available. No hosted billing is active.

## Hardware tiers

`melstride` sorts every machine into a tier (`HardwareProfile::tier()` in
`crates/melstride-models/src/profiler.rs`, shown by `melstride ls` and `GET /healthz`).
Each registry model declares the lowest tier it is comfortable on (`min_tier`
in `crates/melstride-models/manifest.toml`); below it the model is shown as "slow".

| Tier | Requirement | Example machine | Models with this `min_tier` |
|---|---|---|---|
| T0 | Below T1: < 8 GB RAM, < 4 physical cores, or no AVX2/NEON | Pre-2014 laptop, Raspberry Pi 4 (4 GB) | `whisper:tiny`, `whisper:base`, `parakeet:0.6b-v3-q4`, `moonshine:tiny`, `moonshine:base`, `moonshine-streaming:tiny`, `gigaam:v4-q4`, `cohere:2.0-nano-q4`, `nemotron:unified-0.6b-q4`, `nemotron:3.5-0.6b-q4`, `qwen2.5:0.5b` |
| T1 | >= 8 GB RAM, >= 4 physical cores, AVX2 or NEON; no usable GPU | i7-1255U laptop, 16 GB, iGPU only | `whisper:small`, `parakeet:0.6b-v3`, `moonshine-streaming:small`, `gigaam:v4`, `gigaam:multilingual-v2`, `cohere:2.0-nano`, `nemotron:unified-0.6b`, `nemotron:3.5-0.6b`, `llama3.2:1b`, `gemma2:2b` |
| T2 | T1 + >= 4 GB dedicated VRAM, or >= 16 GB unified memory | GTX 1650 (4 GB), M1 16 GB | `whisper:medium`, `whisper:large-v3-turbo`, `moonshine-streaming:medium`, `cohere:2.0-q4`, `cohere:2.0`, `voxtral-realtime:4b-q4`, `llama3.2:3b`, `phi3:mini` |
| T3 | T1 + >= 8 GB VRAM, or >= 32 GB unified | RTX 3060/4060, M2 Pro 32 GB | `whisper:large-v3`, `voxtral-realtime:4b` |
| T4 | T1 + >= 16 GB VRAM, or >= 64 GB unified | RTX 4080/4090, M3 Max 64 GB | none yet (larger chat models, Phase 4+) |

The `min_tier` of the 18 experimental entries (Moonshine, GigaAM, Cohere,
Nemotron, Voxtral) is an unmeasured estimate. `voxtral-realtime:4b-q4` ran on
the T1 test CPU but was not realtime there; see [STREAMING.md](STREAMING.md).

Unified memory counts at a quarter of total RAM so 16/32/64 GB line up with
the 4/8/16 GB VRAM steps (the OS and apps share that pool). Thresholds carry
a little slack (7000 MiB for "8 GB") because firmware reserves part of RAM.
Tiers estimate memory and instruction support. An 8 GB Raspberry Pi 4
can qualify for T1. Phase 4 measures CPU speed with explicit per-model
thread calibration. Phase 9 extends tuning to accelerator and server workloads.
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
