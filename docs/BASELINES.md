# Pre-split measurements

These are historical Miril measurements on the development laptop, not release guarantees.

4. **Runners** — ggml runner (transcribe.cpp + llama.cpp), ORT runner (sherpa-onnx),
   cloud runner. (Accelerator packs and the auto-tune sweep moved to Phase 9:
   the release targets CPU + Vulkan on T1, which needs neither.)
   - **Shared infrastructure, model-specific adapters:** one engine layer owns
     process lifecycle, transport framing, request IDs, cancellation, deadlines,
     crash handling, scheduler integration, memory accounting and timings.
     Runtime/capability adapters own loading, inference and input/output types.
     Every supported model uses the applicable adapter and shared services;
     adding a model does not create a second supervisor or scheduler. Remote
     providers reuse engine policies/accounting, without pretending a cloud API
     is a local model process.
   **Status (2026-12-22): slices 1–2 (`RunnerProcess` + `miril-runner-transcribe` for Parakeet GGUF and Whisper `.bin`) done on Linux CPU.**
   See [RUNNER.md](RUNNER.md) and [API.md](API.md).
   - Done (slice 1): `miril-core::runner` length-prefixed pipe protocol + codec;
     `miril-runner-transcribe` subprocess binary (`transcribe-cpp =0.6.0`, reader +
     compute threads, 1 s warm-up, GPU VRAM fit guard, Linux RSS measurement, debug
     `--fake` lifecycle test flags); manifest `runtime` dispatch and pinned
     `parakeet:0.6b-v3` (Q8_0, default) / `parakeet:0.6b-v3-q4` (Q4_K_M, T0) entries;
     `RunnerTranscriber` provider (sanitized env, executable-adjacent discovery,
     60 s handshake, protocol version gate, cancel-on-drop, deadline 504 + kill,
     crash 502 + 4 KB stderr tail, 2 s graceful drop); scheduler `healthy()` respawn
     and measured `ram_mb = max(estimate, rss)` + separate `vram_mb` accounting;
     per-model language check, full `Server-Timing` (`load`, `queue`, `ipc`, `prep`,
     `mel`, `encode`, `decode`, `asr`), `/api/ps` runner metadata + `size_vram`,
     desktop background preload, and `mirild bench` engine-overhead reporting.
   - Done (slice 2, 2026-12-22): extracted model-agnostic `RunnerProcess`
     (`crates/mirild/src/runner_process.rs`) and thin `RunnerTranscriber` adapter
     (`crates/mirild/src/runner.rs`); migrated all `whisper:*` registry entries to
     `runtime = "transcribe.cpp"` using existing pinned `whisper.cpp` `.bin` weights
     (zero weight changes); removed `whisper-rs` and in-process Whisper execution
     from `mirild` (`serve::model_loader` and `mirild run`); kept desktop `miril-ui`
     in-process until Phase 6.
   - Deferred (remaining Phase 4 slices): Vulkan build/benchmark (needs `glslc` on
     this machine), `miril-runner-llama` (slice 3), ORT runner, cloud runner.
   - **Measured (T1 laptop: 12th Gen Intel Core i7-1255U, 2P+8E = 10 physical / 12
     logical cores, 16 GB RAM, CPU backend, `--release` builds, 2026-12-16):**
     - **Model comparison** — clip: 10.0 s 16 kHz mono human English speech
       (`/usr/share/sounds/speech-dispatcher/dummy-message.wav` trimmed `0..10s`),
       10 runs + 1 warm-up, `threads=10` (auto = `physical_cores`):
       - `parakeet:0.6b-v3` (Q8_0, CPU, 10t, `uptime` load `1.69, 2.13, 1.76`):
         cold start **329.2 ms** (`load` 222.4 + `warmup` 105.1 ms, RSS 1091 MB);
         `asr` p50 **965.53 ms** / p90 **983.42 ms** (`mel` 3.45, `encode` 873.60,
         `decode` 84.75, `prep` 4.97 ms); `ipc` p50 **0.76 ms**; engine overhead
         (`round trip − session.run`) p50 **3.26 ms** / p90 **3.65 ms** (raw
         `round trip − (mel+encode+decode)` = 8.23 ms because `transcribe.cpp` 0.6.0
         omits ~5.0 ms of per-run encoder graph build/alloc + sinusoidal `pos_emb`
         from `encode_ms`).
       - `parakeet:0.6b-v3-q4` (Q4_K_M, CPU, 10t, `uptime` load `3.53, 2.52, 1.89`):
         cold start **347.2 ms** (`load` 230.8 + `warmup` 114.7 ms, RSS 850 MB);
         `asr` p50 **753.26 ms** / p90 **766.58 ms** (`mel` 3.32, `encode` 661.55,
         `decode` 83.59, `prep` 4.74 ms); `ipc` p50 **0.72 ms**; engine overhead
         p50 **3.52 ms** / p90 **3.82 ms**. 22% faster than Q8_0 on this CPU.
       - `whisper:tiny` (in-process `whisper.cpp`, CPU, 8t, `uptime` load
         `4.05, 2.64, 1.93`): cold start **51.3 ms** (page cache); `asr` p50
         **657.40 ms** / p90 **666.60 ms**; engine overhead (`round trip − asr`)
         p50 **2.24 ms** / p90 **2.42 ms**. Much lower accuracy (mishears
         `"speech dispatcher"` as `"speech this patcher"`, `"log file"` as `"logfell"`).
       - Preload (`preload = true`, desktop default, `parakeet:0.6b-v3`, `uptime`
         load `2.59, 2.53, 1.94`): background preload finished in **358 ms**; first
         request paid `load = 0.00 ms`.
     - **CPU thread sweep** (`parakeet:0.6b-v3` Q8_0, same 10.0 s human speech clip,
       8 runs + 1 warm-up per point with 4 s cool-downs):
       - `2t` (load `3.88, 3.09, 2.18`): `asr` p50 **1167.14 ms** / p90 1243.54 ms (`ipc` 1.05, overhead 3.41 ms)
       - `4t` (load `3.40, 3.02, 2.17`): `asr` p50 **1743.50 ms** / p90 1760.64 ms (P-cores stall on E-core barrier)
       - `6t` (load `3.18, 3.00, 2.19`): `asr` p50 **1242.70 ms** / p90 1410.87 ms
       - `8t` (load `3.41, 3.06, 2.22`): `asr` p50 **1091.27 ms** / p90 1255.73 ms
       - `10t` (auto = `physical_cores`, load `3.87, 3.19, 2.28`): `asr` p50 **993.38 ms** / p90 1143.35 ms (`ipc` 0.60, overhead 3.42 ms) — **fastest; auto rule kept.**
       - `12t` (load `4.89, 3.43, 2.36`): `asr` p50 **1172.10 ms** / p90 1336.61 ms (SMT contention + thermal limit)
     - **WER (Q8_0 vs Q4_K_M vs `whisper:tiny`)** (`uptime` load `2.59, 2.53, 1.94`;
       5 synthesized 145 wpm `espeak-ng` clips per language + full 29.4 s human clip):
       - English (5 clips, 142 words): Q8_0 **4.93%** (7/142 raw; 0.7% lexical
         excluding digit formatting `"three"->"3"`), Q4_K_M **4.23%** (6/142; 0.7%
         lexical), `whisper:tiny` **22.54%** (32/142). On the 29.4 s human clip,
         Q8_0 and Q4_K_M matched word-for-word (`whisper:tiny` failed repeatedly).
       - French (5 clips, 141 words): Q8_0 **11.35%** (16/141), Q4_K_M **16.31%**
         (23/141, **+4.96 pp worse**), `whisper:tiny` **86.52%** (122/141).
       - Decision: Q4_K_M does not match Q8_0 on French accuracy, so **`parakeet:0.6b-v3`
         (Q8_0) remains the default** and `parakeet:0.6b-v3-q4` remains the smaller/faster T0 tag.
     - **Targets check (`docs/RUNNER.md`):**
       - Engine overhead p50 ≤ 5 ms: **MET** (3.26 ms Q8_0, 3.52 ms Q4_K_M).
       - IPC p50 ≤ 1 ms: **MET** (0.60–0.76 ms release; debug `--fake` 200-trip
         micro-bench p50 8.28 ms unoptimized `-O0`, load `3.97, 3.50, 2.44`).
       - Cold start ≤ 1.5 s: **MET** (329–347 ms).
       - First request after preload `load = 0 ms`: **MET** (`0.00 ms`).
       - Parakeet Q8_0 CPU compute ≤ 700 ms: **MISSED** (961.8 ms `mel+enc+dec` /
         965.5 ms `asr` on Q8_0; 748.5 ms / 753.3 ms on Q4_K_M). Cause: i7-1255U
         is a 15 W 2P+8E hybrid CPU (8 Gracemont E-cores + ggml static barrier vs
         upstream's 8 full Zen 2 cores on Ryzen 7 4750U). Next steps: install
         `glslc` to benchmark Vulkan on Intel Iris Xe iGPU (target ≤ 450 ms) and
         Phase 6 chunked/streaming ASR for the 150 ms release-to-text budget.
       - Vulkan iGPU ≤ 450 ms: **NOT MEASURED** (`glslc` not installed).
     - **Slice 2 Whisper migration (same T1 laptop, same 10.0 s clip, `--release`
       builds, 6 runs + 1 warm-up, CPU, 2026-12-22):**
       - `whisper:tiny` (`miril-runner-transcribe`, 10t, load `3.23 -> 3.93`):
         cold load **396.1 ms**; warm `asr` p50 **429.31 ms** / p90 **629.11 ms**
         (down from **647.40 ms** in-process `whisper-rs` at 8t); `ipc` p50
         **0.65 ms** (budget ≤ 1 ms — **MET**); engine overhead p50 **3.61 ms**
         (budget ≤ 5 ms — **MET**); desktop preload achieved `load = 0.00 ms`.
       - `whisper:small` (`miril-runner-transcribe`, 10t, load `3.93 -> 6.11`):
         cold load **3899.4 ms** (includes 1 s silence warm-up); warm `asr` p50
         **3058.78 ms** / p90 **4194.94 ms** (down from **5505.10 ms** in-process
         `whisper-rs` at 8t); `ipc` p50 **0.78 ms** (**MET**); engine overhead p50
         **3.93 ms** (**MET**).
       - `parakeet:0.6b-v3` (`RunnerProcess` + thin `RunnerTranscriber`, 10t, load
         `5.62 -> 6.53`): `ipc` p50 **0.83 ms** (**MET**); engine overhead p50
         **3.94 ms** (**MET**, vs **4.52 ms** pre-extraction baseline).
   - **Later adapters:** llama.cpp chat, ORT and cloud runners attach to this
     foundation. New capabilities add explicit, versioned protocol messages when
     implemented; today's transcription protocol does not already execute TTS,
     enhancement or arbitrary future models. Desktop pipeline migration stays
     in Phase 6. Shared-infrastructure completion is not all of Phase 4 complete.
