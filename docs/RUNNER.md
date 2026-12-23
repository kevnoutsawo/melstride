> Historical engineering record from the Miril workspace. For current names, configuration and supported features see the [Melstride API](API.md).

# Phase 4, slice 1: the transcription runner

Status: approved by Kevin 2026-12-16; being built on `feat/runner-transcribe`. This is the
build spec for the first Phase 4 slice: `mirild` serves Parakeet-TDT-0.6B-v3
through a `transcribe.cpp` runner subprocess. Read it whole before writing code;
the "why" notes are there so the builder can make the small calls this spec
does not.

## Goal and scope

`POST /v1/audio/transcriptions` with `model=parakeet:0.6b-v3` returns a
transcript computed by a `miril-runner-transcribe` child process that `mirild`
starts, keeps warm, and stops under the existing scheduler (keep_alive, LRU,
memory fit, dictation priority).

In scope: the runner binary, the pipe protocol, the `mirild` provider that
drives it, registry entries for Parakeet, scheduler and API changes, the
performance instrumentation below, tests, docs.

Not in this slice (later Phase 4 slices or phases, named so nobody builds them
early):

- Whisper through the runner (slice 2). `whisper:*` keeps its in-process
  whisper-rs path until then.
- Chat through a llama.cpp runner (slice 3), the ORT runner, the cloud runner.
- Streaming sessions over the protocol (Phase 6), batched inference with
  `Session::run_batch` (server throughput, Phase 9).
- Vulkan on by default, prebuilt per-ISA backends (Phase 5 packaging).
- Uploads other than WAV (Phase 5), sandboxing the runner (Phase 9).
- Making Parakeet the default `asr.model` (a Phase 5 decision, after the bench).

## Performance rules

Performance is Miril's main selling point (Kevin, 2026-12-16): the engine must
never be the bottleneck. Model compute is the only cost a request should pay,
and everything around it is measured. These rules bind this slice and every
later one.

1. **Overhead has a budget.** Engine overhead = HTTP round trip minus model
   compute (mel + encode + decode). Budget, warm, 10 s clip, T1 machine:
   p50 ≤ 5 ms, of which pipe transfer (IPC) ≤ 1 ms.
2. **Every stage is visible.** The runner reports its own `mel`, `encode` and
   `decode` times, and `mirild` adds `load`, `queue` and `ipc` to the
   `Server-Timing` header. `mirild bench` prints all of them plus an
   "engine overhead" line, so a regression shows up as a number, not a feeling.
3. **No cold start on the dictation path.** The desktop profile starts the
   runner for `asr.model` at daemon start (preload). The runner runs one warm-up
   inference on silence after loading, so lazy graph allocation and, on Vulkan,
   shader compilation are paid before the first real request, not during it.
4. **No conversions on the hot path.** `mirild` decodes and resamples the upload
   once, to 16 kHz mono f32, and sends those samples to the runner as raw bytes.
   No WAV re-encoding, no base64, no JSON arrays of numbers.
5. **Measure before choosing.** Thread count, quantization (Q8_0 vs Q4_K_M) and
   backend (CPU vs Vulkan) are decided by bench numbers on the T1 machine and
   written into the Phase 4 status in ROADMAP.md, not guessed.
6. **Mark the ceilings.** Every deliberate shortcut that would cost latency at
   scale gets a `ponytail:` comment naming the limit and the upgrade path.

Targets for this slice, T1 (i7-1255U, the dev laptop), 10 s clip:

| Measure | Target | Basis |
|---|---|---|
| Engine overhead p50 | ≤ 5 ms | rule 1 |
| IPC p50 | ≤ 1 ms | 640 KB through a pipe |
| Parakeet Q8_0 compute, CPU | ≤ 700 ms | upstream: Ryzen 7 4750U, 11 s clip, 729 ms |
| Parakeet Q8_0 compute, Vulkan iGPU | ≤ 450 ms | upstream: same machine, 453 ms |
| Cold start (spawn + load + warm-up) | ≤ 1.5 s | upstream load 0.9–1.2 s |
| First request after preload | load = 0 ms | rule 3 |

For comparison, `whisper:tiny` in-process takes about 1.3 s for any clip on this
machine today. Parakeet should be at least twice as fast and far more accurate
(LibriSpeech test-clean WER 1.94% at Q8_0). It still misses the 150 ms
release-to-text budget: only transcribing during speech (Phase 6) gets there,
and the protocol leaves room for it.

## Facts this design rests on

Checked 2026-12-16.

- `transcribe.cpp` (github.com/handy-computer/transcribe.cpp): MIT, v0.6.0
  (2026-12-07), ggml-based, 16 model families including Parakeet, Whisper,
  Moonshine, Canary, Cohere, Qwen3-ASR, plus Silero VAD and Smart Turn. Rust
  bindings on crates.io: `transcribe-cpp` 0.6.0 (safe API) over
  `transcribe-cpp-sys` (builds the C++ tree with CMake; a C++ toolchain and
  CMake are needed, both present here).
- Rust API used here: `Model::load_with(path, &ModelOptions { backend, device,
  no_mmap, .. })`, `model.session_with(&SessionOptions { n_threads, .. })`,
  `session.run(&pcm, &RunOptions { language, timestamps, .. })` returning a
  `Transcript` with `text`, language, segments, words, and
  `Timings { load_ms, mel_ms, encode_ms, decode_ms }`; `CancelToken` with
  `session.set_cancel_token`; `model.capabilities()`, `model.backend()`,
  `model.device()`; `devices()` lists devices with free memory.
- Weights are memory-mapped by default: they live in the page cache, which the
  kernel can reclaim under pressure and reload from disk. A respawned runner
  loads from the cache, so recovery after a crash is fast.
- Parakeet-TDT-0.6B-v3 GGUF: `handy-computer/parakeet-tdt-0.6b-v3-gguf`,
  CC-BY-4.0 (model card and catalog agree), not gated, commit
  `d8d8c32cb2017c57e5307767343e97870f8a7f53`. 25 European languages with
  automatic language detection, token timestamps, no streaming for this
  variant, long audio handled by chunking (no length limit).
- Upstream speed (catalog `speed_benchmarks`, 11 s clip): Ryzen 7 4750U CPU
  Q8_0 729 ms, Q4_K_M 794 ms; Vulkan iGPU Q8_0 453 ms, Q4_K_M 458 ms. On all
  three CPUs measured, Q4_K_M is 8–17% slower than Q8_0: Q8_0 maps straight
  onto the CPU's 8-bit integer instructions, while Q4_K_M spends time unpacking
  weights, and this encoder is limited by compute, not memory bandwidth. On GPUs
  the two are within 2%. English WER is the same (1.94% vs 1.98%, LibriSpeech
  test-clean); the other 24 languages were measured at Q8_0 only. So Q8_0 is
  the default tag, and Q4_K_M (254 MB smaller) is the low-memory tag for T0.
- `mirild` already links two vendored ggml copies (whisper-rs, and llama-cpp-2
  behind a feature in miril-polish). A third static copy in the same binary
  risks duplicate `ggml_*` symbols, or one copy silently using the other's
  code. Separate processes avoid that entirely.

## Decisions

### D1. One subprocess per loaded model

`mirild` spawns one runner per resident model. Unloading the model is ending
the process.

Why:

- **Crash isolation.** ggml stops on a failed assertion by calling `abort()`.
  In-process, that kills the daemon and every client's request; in a runner it
  fails one request.
- **No ggml collisions** (see the last fact above).
- **Clean unload.** Process exit returns all RAM and VRAM to the OS, whatever
  the library's teardown does.
- **Per-model settings** (threads, backend, `TRANSCRIBE_*` env vars) without
  global state shared between models.

Cost: process spawn (~10 ms) once per load, which the model load (0.2–1.2 s)
dwarfs, and one copy of the audio per request (≤ 1 ms, measured by gate 1).
Ollama makes the same choice for llama.cpp.

### D2. Code layout

- `crates/miril-core/src/runner.rs`: protocol message types and the blocking
  frame codec (`read_frame` / `write_frame` over `std::io::Read` / `Write`).
  Shared by both sides. Adds `serde_json = "1"` to `miril-core` (`mirild`
  already uses it, so nothing new enters `Cargo.lock`).
- `crates/miril-runner-transcribe/` (new, binary `miril-runner-transcribe`):
  depends on `miril-core` and `transcribe-cpp = { version = "=0.6.0",
  default-features = false }`, with a `vulkan` feature forwarding to
  `transcribe-cpp/vulkan`. Pin the exact version: the runner is the only place
  that sees transcribe.cpp, and an upgrade should be a deliberate, benched change.
- `crates/mirild/src/runner_process.rs`: model-agnostic `RunnerProcess`
  supervisor (runner discovery, sanitized spawn, `ready` handshake and protocol
  gate, async codec, request IDs and pending routing, whole-frame writes,
  cancellation, deadlines, stderr capture, crash notification, and bounded
  non-blocking shutdown/reaping).
- `crates/mirild/src/runner.rs`: thin `RunnerTranscriber` adapter implementing
  `Provider` + `Transcribe` on top of `RunnerProcess`.

One binary per engine (later `miril-runner-llama`, etc.), never one binary
linking several ggml-based libraries, for the D1 reason.

### D3. Transport: stdin/stdout pipes with length-prefixed frames

Frame = `u32` little-endian payload length, `u8` kind, payload.

- kind `1` = JSON message (UTF-8).
- kind `2` = PCM: 16 kHz mono `f32` little-endian samples, belonging to the
  JSON request just before it.

Maximum payload 512 MiB (an hour of PCM is 230 MB); a larger length is a
protocol error and ends the runner. `stderr` carries the runner's logs, which
`mirild` forwards into its own `tracing` output with the model reference as a
field, and also keeps the last 4 KB to attach to crash errors.

Why pipes: private to the parent and child (no socket path to protect, no port
to pick, nothing another local user can connect to), nothing to set up, and a
dead child shows up at once as end-of-file. Why binary PCM: JSON arrays or
base64 would cost milliseconds of encoding on long files for nothing.

`ponytail:` one copy of the audio per request through the pipe. If IPC ever
exceeds 1 ms p50 (hour-long uploads on the server profile), pass the samples
through a shared-memory file (`memfd`) instead.

### D4. Messages

Runner → `mirild`, once, after the model is loaded and warmed up:

```json
{"ready": true, "protocol": 1, "variant": "parakeet-tdt-0.6b-v3",
 "backend": "cpu", "device": "12th Gen Intel(R) Core(TM) i7-1255U",
 "threads": 10, "languages": ["bg", "...", "uk"], "can_force_language": false,
 "load_ms": 912.4, "warmup_ms": 140.2, "rss_mb": 820, "vram_mb": 0}
```

or, if loading fails, `{"ready": false, "error": "..."}` and exit code 1.

`mirild` → runner:

```json
{"op": "transcribe", "id": 7, "language": "fr"}
```

followed by one PCM frame. `language` is optional; absent means auto-detect.

```json
{"op": "cancel", "id": 7}
```

Runner → `mirild`, one per request, in request order:

```json
{"id": 7, "ok": true, "text": "...", "language": "fr", "duration_s": 10.2,
 "segments": [{"start": 0.0, "end": 3.1, "text": "..."}],
 "timings": {"mel_ms": 2.1, "encode_ms": 640.3, "decode_ms": 71.0}}
```

or `{"id": 7, "ok": false, "error": {"kind": "cancelled" | "invalid_input" |
"inference", "message": "..."}}`.

Closing the runner's stdin asks it to exit; it finishes or cancels the current
request, then exits 0.

Rules:

- `protocol` is a constant. `mirild` refuses a runner whose `protocol` differs
  (a runner binary from another build) with a clear error naming both values.
- Requests carry ids so `mirild` can discard a late response to a request it
  already abandoned.
- If the model reports segment timestamps, map them; if it only has token
  timestamps, group tokens into segments at sentence punctuation; if neither,
  return one segment covering the clip.

### D5. Inside the runner

Two threads:

- **Reader** (main thread): reads frames from stdin. `transcribe` + PCM go into
  a queue for the compute thread. `cancel` for the running request calls the
  shared `CancelToken`; `cancel` for a queued request removes it and replies
  `cancelled`. End-of-file cancels the running request, drops the queue, and
  exits after the compute thread returns.
- **Compute**: owns the `Model` and one `Session`, runs requests one at a time,
  writes responses through a mutex on stdout. Calls `token.reset()` before each
  request.

Startup: parse args, load the model, open the session, run one 1 s inference on
silence (warm-up), measure RSS (`/proc/self/statm`), then write `ready`.

Arguments:

```
miril-runner-transcribe --model <path.gguf> [--threads N] [--backend auto|cpu|vulkan]
```

- `--threads` default 0 = transcribe.cpp's own default. `mirild` always passes
  an explicit count (D8).
- `--backend auto` lets transcribe.cpp pick a GPU when one is compiled in and
  usable; before loading on a GPU, the runner checks the device's free memory
  (`devices()`) against 1.2 × the model file size and loads on CPU if it does
  not fit, saying so in `ready.backend` and on stderr. VRAM is only used when
  it fits; nothing spills.

In debug builds only (`cfg(debug_assertions)`), `--fake` skips the model and
answers `"fake: <n> samples"`, with `--fake-delay-ms N` and
`--fake-crash-after N` (abort on the Nth request). Lifecycle tests use it, so
they need no model download.

### D6. The provider in `mirild`

`RunnerTranscriber` implements `Provider` + `Transcribe`.

- **Spawn** (add the `process` and `io-util` tokio features to `mirild`):
  `tokio::process::Command` with `kill_on_drop(true)`, piped stdin,
  stdout, stderr, and a cleared environment except `PATH`, `HOME`, `LANG`,
  `XDG_*` and `TRANSCRIBE_*` (the runner needs nothing else). Wait for `ready`
  with a 60 s timeout; on timeout or `ready: false`, kill it and fail the load.
  The scheduler's `Loader` is synchronous and runs on the blocking pool, so the
  loader uses `tokio::runtime::Handle::current().block_on` for the handshake,
  or the `Loader` type becomes async. The builder picks whichever is the
  smaller change and says why in the commit message.
- **Requests**: a task owns stdout and routes each response by `id` to a
  `oneshot` sender held in a map; writes go through a `tokio::sync::Mutex` on
  stdin. `transcribe()` registers the id, writes JSON + PCM, awaits the
  receiver.
- **Cancellation**: if the `transcribe()` future is dropped before its response
  arrives (the HTTP client went away), a drop guard removes it from the map
  and marks the write cancelled. Under the stdin lock, a writer that has not
  started skips the request entirely; a writer already in progress completes
  its frame before `cancel` can follow. This preserves framing and prevents
  cancellation from overtaking the request.
- **Deadline**: 10 s + 1× the audio duration. Past it, send `cancel` and wait
  up to 2 s. Return a successful reply arriving during grace; cancellation
  returns 504 while preserving a responsive runner. With no reply, kill the
  runner and return 504. Child exit waits on forced shutdown are bounded to
  500 ms; an uninterruptible kernel wait is reaped in the background so it
  cannot hold an inference slot forever.
- **Crash**: if stdout reaches end-of-file, every pending request fails with
  `runner exited (status …)` plus the stderr tail, and the provider marks
  itself dead. The request is not retried automatically: the input itself may
  be what crashes the runner, and a silent retry would double the wait. The
  next request respawns the runner (D7).
- **Drop** (unload): close stdin, wait up to 2 s for exit, then kill.
  `kill_on_drop` is the backstop.
- **Runner discovery**: the directory of `mirild`'s own executable
  (`std::env::current_exe()`), or `daemon.runner_dir` when set. Never `PATH`:
  a file earlier on `PATH` must not be able to stand in for the runner.
  Missing binary → load fails with an error naming the path searched and how to
  build it.
- `start_session()`: same emulation as `AsrTranscriber` (collect audio until the
  sender is dropped, transcribe once, emit one `Final`). Real streaming over
  the protocol arrives in Phase 6.

### D7. Scheduler changes (small)

- `Provider` gains two default methods, so no other provider changes:
  `fn healthy(&self) -> bool { true }` and
  `fn runner_info(&self) -> Option<RunnerInfo> { None }`, where `RunnerInfo`
  (in `miril-core::runner`) holds `pid`, `backend`, `device`, `threads`,
  `rss_mb`, `vram_mb` from the `ready` message.
- `RunnerTranscriber::healthy` returns false once its process has exited.
  `lease_existing` removes an unhealthy entry and returns `None`, so `acquire`
  loads a fresh runner.
- After a load, the entry keeps `ram_mb = max(estimate, rss_mb)` and `vram_mb`
  separately from `runner_info()`. `make_room` credits only `ram_mb` back to the
  RAM-only eviction budget so VRAM is never counted as freed RAM. `ponytail:`
  RSS undercounts mmapped weights that are not touched yet; the estimate stays
  as a floor on `ram_mb`.
- `Resident` reports `mem_mb = ram_mb + vram_mb` and carries `runner_info()`, so
  `/api/ps` keeps `size` as RAM + VRAM in bytes, fills `size_vram` from
  `vram_mb` (today it is always 0), and adds `backend`, `device`, `threads`,
  `pid` per runner model.
- `ponytail:` no crash-loop backoff. If a model crashes on load repeatedly,
  each request pays a failed load. Add a backoff if that shows up in practice.

### D8. Registry, config, API

**Manifest.** Add a required `runtime` field to every entry: `"whisper.cpp"`
(in-process, today's Whisper entries), `"transcribe.cpp"` (this runner), or
`"llama.cpp"` (chat entries, runner not built yet). `from_manifest` rejects an
entry without it. The loader dispatches on `runtime` instead of the
`whisper-` id prefix. Keep `schema = 2`: the manifest is compiled into the
binary, so no old file meets a new parser. Update the header comment, which
still says Parakeet will come through the ORT runner.

New entries (same pinned commit, sizes and digests from the Hugging Face API):

| reference | file | size_bytes | sha256 | min_tier | default |
|---|---|---|---|---|---|
| `parakeet:0.6b-v3` | `parakeet-tdt-0.6b-v3-Q8_0.gguf` | 739508576 | `5859f77944efcd8eafa23a6350731960b2b55b2203df51f319665c807d802cc7` | T1 | yes |
| `parakeet:0.6b-v3-q4` | `parakeet-tdt-0.6b-v3-Q4_K_M.gguf` | 485425504 | `b68557be1e3c40207fd7c4bd9d63f1d3316b963f15325bfb0cc16a8bb0ffd181` | T0 | no |

URL pattern:
`https://huggingface.co/handy-computer/parakeet-tdt-0.6b-v3-gguf/resolve/d8d8c32cb2017c57e5307767343e97870f8a7f53/<file>`.
Licence `CC-BY-4.0`, `license_url` = `https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3`.
Languages: bg, hr, cs, da, nl, en, et, fi, fr, de, el, hu, it, lv, lt, mt, pl,
pt, ro, ru, sk, sl, es, sv, uk. `min_ram_mb` 1536 (Q8_0) and 1024 (Q4_K_M);
`accuracy_tier` high; `speed_tier` fast. CC-BY-4.0 requires credit: add
"Parakeet TDT 0.6B v3 by NVIDIA, CC-BY-4.0" next to the model in docs/API.md.

**Config** (`[daemon]`, with defaults in `config/default.toml` and
`MirilConfig::default()` kept in sync):

- `runner_threads = 0`: 0 = auto = the profiler's physical core count.
  `ponytail:` hybrid CPUs (the dev laptop has 2 P-cores and 8 E-cores) may do
  better with fewer threads; the bench sweep in the Done list decides, and if
  the best count beats auto by more than 10% the auto rule changes.
- `runner_backend = "auto"` (`auto | cpu | vulkan`).
- `runner_dir = ""` (empty = managed runner, then executable directory).
- `preload = false` by default in both profiles. When enabled: at
  start, if `asr.model` resolves to a pulled runner model, acquire it in the
  background with dictation priority and the configured keep_alive. A failure
  is logged, not fatal.

**API.**

- Language check per model: today every `language` is checked against
  Whisper's table before routing. Check it against the chosen model's
  `languages` instead (`["*"]` keeps the Whisper table). A code outside the
  model's list is 400 with the list in the message. For a model that cannot
  force a language (`can_force_language: false`), a listed code is passed as a
  hint and the response's `language` is what the model detected.
- `Server-Timing`: `load`, `queue`, `ipc`, `mel`, `encode`, `decode`, and
  `asr` (kept, = the whole `transcribe()` call, so `mirild bench` output stays
  comparable with Phase 3). `ipc` = `asr` minus the runner's three timings.
- Errors: runner crash → 502 `runner_crashed`; deadline → 504
  `runner_timeout`; missing runner binary or protocol mismatch → 500 with the
  fix in the message.

**Bench.** `mirild bench` prints the new stages and one line
`engine overhead = round trip − (mel + encode + decode)` with p50/p90 against
the 5 ms budget.

## Build order

Each step builds, passes its tests and clippy (`-D warnings`) before the next.
Commit per step.

1. `miril-core::runner`: message types, frame codec. Tests: round trip of JSON
   and PCM frames, a frame split across many short reads, oversize length
   rejected, unknown kind rejected.
2. `miril-runner-transcribe`: args, `--fake` mode, reader/compute threads,
   then the real transcribe.cpp path. Test the fake mode through its pipes.
3. Manifest `runtime` field and the Parakeet entries. Tests: every entry has a
   runtime; Parakeet resolves (`parakeet` → the Q8_0 tag); the existing
   manifest-validation test still passes.
4. `mirild::runner::RunnerTranscriber` and loader dispatch.
5. Scheduler `healthy` and measured memory.
6. API (language, Server-Timing, errors, `/api/ps`), config, preload.
7. Bench output; docs (API.md, ROADMAP Phase 4 status; README only for what now
   works end to end).

## Tests

Lifecycle tests use the debug `--fake` runner and need no download:

- A transcription returns the fake text and all Server-Timing stages.
- `keep_alive 0`: after the response the runner process is gone (check the pid).
- LRU eviction of a runner model ends its process.
- `--fake-crash-after 1`: the first request fails with 502 and the stderr
  tail; the second succeeds on a new pid.
- `--fake-delay-ms` beyond the deadline: 504, and the runner is killed.
- Dropping a request future mid-flight sends `cancel`, and a queued dictation
  request starts right after instead of waiting for the delay.
- A runner reporting another `protocol` is refused with both numbers named.
- Killing `mirild` (SIGKILL) ends an idle runner within 1 s (stdin end-of-file).

Real-model tests are `#[ignore]` and documented in docs/API.md:

- Pull `parakeet:0.6b-v3`, transcribe an English and a French sample; the
  transcript contains the expected words and the detected language is right.
- An IPC micro-benchmark (10 s of PCM, 200 round trips through the fake
  runner) printing p50/p90. Timing assertions in normal tests would be flaky,
  so this one prints and the Done list checks the numbers.

## Done

- `cargo build --workspace`, `cargo test --workspace`, `cargo clippy
  --workspace --all-targets -- -D warnings` clean.
- All lifecycle tests pass; the ignored real-model tests pass when run.
- Measured on the T1 laptop and written into the Phase 4 status in ROADMAP.md,
  with the clip, quant, backend and thread count for each number:
  - `parakeet:0.6b-v3` and `parakeet:0.6b-v3-q4` vs `whisper:tiny` on the same
    clip: cold start, asr p50/p90, engine overhead p50/p90, IPC p50;
  - a thread sweep (2, 4, 6, 8, 10, 12) for Q8_0 on CPU;
  - WER of Q8_0 vs Q4_K_M on the English and French samples (upstream measured
    Q4_K_M in English only). If Q4_K_M matches Q8_0 on both speed and accuracy
    here, it becomes the default, since it is smaller;
  - Vulkan vs CPU, if `glslc` is installed (see below).
- Every target in the performance table is met, or the miss is written down
  with its cause and the next step.

## Needs Kevin

- **Vulkan build tools.** The `vulkan` feature needs `glslc`, which this
  machine lacks (`glslangValidator` alone is not enough). `brew install
  shaderc` or `sudo apt install glslc` provides it. Without it, this slice
  is measured on CPU only, and the Vulkan numbers wait.

## Later slices reuse this

- **Slice 2, Whisper (done 2026-12-22):** `transcribe.cpp` 0.6.0 natively loads
  existing `whisper.cpp` `.bin` weights (`ggml-*.bin`), so `whisper:*` models
  now declare `runtime = "transcribe.cpp"` and run through the same
  `miril-runner-transcribe` binary and shared `RunnerProcess` supervisor as
  Parakeet. `mirild` no longer links `whisper-rs` (desktop `miril-ui` keeps its
  in-process backend until Phase 6).
- Slice 3, chat: `miril-runner-llama` speaks the same frames with `chat`
  messages and streamed token frames; `RunnerProcess` (D6) and the scheduler
  changes (D7) carry over unchanged.
- Phase 6 streaming: `stream_open`, PCM frames tagged with a stream id, and
  `partial` / `final` responses. Ids and the request map already allow several
  messages in flight.
