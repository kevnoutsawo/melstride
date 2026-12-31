# ![Melstride — Local-first audio inference](docs/assets/melstride.svg)

**Melstride** is a local-first audio inference engine. Use it from the command
line, from Rust, or through an OpenAI-compatible HTTP endpoint. It runs CPU
transcription locally. The registry lists 26 transcription variants: 8
established Whisper and Parakeet entries and 18 experimental entries added in
`v0.1.0-alpha.2`. See [Models](#models-and-experimental-entries). Release
details are in [RELEASE_NOTES.md](RELEASE_NOTES.md).

**[Embed Melstride in your app](docs/EMBEDDING.md)**

[Quickstart](docs/QUICKSTART.md) · [Release notes](RELEASE_NOTES.md) · [Models](docs/MODELS.md) · [Streaming](docs/STREAMING.md) · [Agent prompt](#integrate-with-a-coding-agent) · [Rust](#rust-library) · [HTTP](#local-http) · [API reference](docs/API.md) · [Roadmap](docs/ROADMAP.md)

## Platform status

- **Prerelease:** `v0.1.0-alpha.2` provides unsigned CPU builds for Linux x64,
  Windows x64, and macOS arm64 (Apple Silicon). The macOS Apple Silicon tarball
  (`melstride-v0.1.0-alpha.2-macos-arm64.tar.gz`) includes both the CLI
  (`melstride`) and the transcription runner (`melstride-runner-transcribe`).
  Install steps are in [RELEASE_NOTES.md](RELEASE_NOTES.md). Alpha.2 adds the
  18 experimental entries; the earlier `v0.1.0-alpha.1` does not contain them.
- **Next (candidate, not published):** `v0.1.0-alpha.3` is being prepared with
  an opt-in Vulkan GPU runner for Linux x64 and Windows x64. CPU stays the
  default. Release files and hardware results are pending. See
  [Opt-in Vulkan runner](#opt-in-vulkan-gpu-runner-alpha3-candidate).
- **Tested hardware:** six of the 18 experimental entries were tried, on Linux
  CPU only (see below). Nothing is claimed for them on Windows, macOS or GPUs.
- **Embedding:** the [`melstride`](https://crates.io/crates/melstride) Rust
  crate (`=0.1.0-alpha.2`) is the matching crate version. C, Python, and Node.js
  bindings use the `melstride_ffi` C ABI library, which is built separately
  from `bindings/c` in this checkout. See
  [Embedding Melstride in your app](docs/EMBEDDING.md).
- **Source build:** see [Quick start](#quick-start).

## Quick start

For a prebuilt install, see [RELEASE_NOTES.md](RELEASE_NOTES.md). To build
from source, you need a current stable Rust toolchain, CMake, a C++
compiler, pkg-config, Clang with libclang, and Python 3. From the source root:

```sh
cargo build --locked --release -p melstride -p melstride-runner-transcribe
target="$(cargo metadata --no-deps --format-version 1 |
  python3 -c 'import json,sys; print(json.load(sys.stdin)["target_directory"])')"
bin="$target/release"

"$bin/melstride" pull whisper:tiny
"$bin/melstride" run whisper:tiny speech.wav
```

Replace `speech.wav` with a local WAV recording. The language setting defaults
to English; see [language and models](docs/QUICKSTART.md#language-and-models).
The [quickstart](docs/QUICKSTART.md) also covers Parakeet, offline use and
cleanup.

![Melstride transcribes WAV audio locally with Whisper or Parakeet by default. The HTTP server can optionally route audio to OpenAI. Both paths return text.](docs/assets/transcription.svg)

Transcription is local by default. The CLI and Rust library run locally. The
HTTP server sends audio to OpenAI only if you enable cloud
[routing](docs/API.md#configuration-configmelstrideconfigtoml) and supply an API
key.

Optional features, not needed for transcription:

- [Chat completions](docs/API.md#post-v1chatcompletions) through a local GGUF
  model with the llama.cpp runner, or a configured provider. Chat routing also
  defaults to `local_only`.
- [Voice activity detection](docs/VAD.md) for complete clips with the ONNX
  Runtime runner.

Cloud runners and streaming VAD are not available. Browser and mobile SDKs
are later milestones. See the
[roadmap](docs/ROADMAP.md).

## Models and experimental entries

`melstride ls` lists every registry model with its size, licence and install
status. For transcription the registry has 26 variants:

- **8 established:** `whisper:tiny`, `base`, `small`, `medium`, `large-v3`,
  `large-v3-turbo`, and `parakeet:0.6b-v3` with its `-q4` build.
- **18 experimental** (new in alpha.2): Moonshine, Moonshine streaming,
  GigaAM, Cohere Transcribe 2, Nemotron ASR and Voxtral Realtime. They are
  explicit opt-in: choose one from the `melstride ls` listing by name.
  Their licences, sizes, SHA-256 values and pinned upstream commits were read
  from public pages. Accuracy and speed tiers are unmeasured estimates.
  Use [MODELS.md](docs/MODELS.md) as the status list.

Only **6** of the 18 were run on real audio, each on one short clip on one
Linux CPU (Intel i7-1255U): `moonshine:tiny`, `moonshine-streaming:tiny`,
`gigaam:v4-q4`, `cohere:2.0-nano-q4`, `nemotron:3.5-0.6b-q4` and
`voxtral-realtime:4b-q4`. The other 12 are metadata only. No accuracy (WER)
claims are made for any of them. "In the registry" does not mean "works".

**Streaming is experimental.** The Rust library can stream audio to a native
streaming model and receive partial and final transcripts; see
[STREAMING.md](docs/STREAMING.md). The CLI does offline (whole-file) transcription only: `melstride run`
has no streaming mode, and the HTTP server has no streaming transcription.
Voxtral was **not realtime** on the tested CPU (first partial after 5.7 s on an
11 s clip; it targets a GPU tier). Timings are in
[STREAMING.md](docs/STREAMING.md#measured-timings-single-clip-i7-1255u-cpu).

## Opt-in Vulkan GPU runner (alpha.3 candidate)

Not in the published `v0.1.0-alpha.2` or its crate, which ignore
`MELSTRIDE_VULKAN_DEVICE`. Candidate for `v0.1.0-alpha.3` on Linux x64 and
Windows x64: a separate runner, `melstride-runner-transcribe-vulkan`
(`.exe` on Windows), installed on request and selected only when you set
`MELSTRIDE_VULKAN_DEVICE`. These commands need the alpha.3 release:

```sh
# Linux
melstride backend install transcribe-vulkan
MELSTRIDE_VULKAN_DEVICE=0 melstride run whisper:tiny speech.wav
```

```powershell
# Windows PowerShell
.\melstride.exe backend install transcribe-vulkan
$env:MELSTRIDE_VULKAN_DEVICE = "0"
.\melstride.exe run whisper:tiny speech.wav
```

Without the variable, CPU runs as before, `[daemon] runner_backend = "cpu"`
forces CPU even with it set, and a CPU install never downloads the GPU runner.
You supply the GPU driver and Vulkan loader (Windows: the vendor GPU driver and
the Visual C++ Redistributable x64). With no hardware GPU, a bad index or a
missing driver, the runner fails with an error instead of falling back to CPU.
Status: the code is in source. Release files and checksums are pending. On
Linux, Whisper Tiny and Parakeet transcripts matched CPU on real hardware with
an earlier local development binary; release builds, Windows and speed are not
tested. Details: [Backends](docs/BACKENDS.md#vulkan-gpu-runner-alpha3-candidate).

## Integrate with a coding agent

Start the [local server](#local-http), then paste this prompt into your agent from your app's repository.

```text
Add local WAV transcription to this project using Melstride.
Inspect the app first and follow its existing HTTP and test conventions.
Connect from the local backend to http://127.0.0.1:7342 by default.
Make the base URL and model configurable. Default to whisper:tiny.
Check GET /v1/models for the selected local model before sending audio.
POST multipart/form-data to /v1/audio/transcriptions with fields
file (WAV bytes and filename), model, and response_format=json.
Return the response's text field. Handle timeouts, unavailable server,
missing model and invalid audio with actionable errors.
Never log audio or transcripts or silently fall back to a cloud service.
Add mocked success and failure tests, run them, and show how to test
with a local WAV file. Report any tests you could not run.
```

## Rust library

Depend on [`melstride`](https://crates.io/crates/melstride) (`=0.1.0-alpha.2`)
— or a path dependency on `crates/melstride` for this source — and enable the
Tokio runtime. Reuse the handle across clips to keep the model loaded.
Streaming sessions are [experimental](docs/STREAMING.md).

```rust
#[tokio::main]
async fn main() -> Result<(), melstride::MelstrideError> {
    let model = melstride::LocalTranscriber::load("whisper:tiny").await?;
    let transcript = model.transcribe_wav("speech.wav").await?;
    println!("{}", transcript.text);
    Ok(())
}
```

Pull the model first, and make the transcription runner available to your
application. See [Embedding Melstride in your app](docs/EMBEDDING.md) and the
[SDK quickstart](docs/QUICKSTART.md#rust-sdk).

## Local HTTP

Start the server and leave the terminal open:

```sh
"$bin/melstride" serve
```

From another terminal:

```sh
curl --fail-with-body http://127.0.0.1:7342/v1/audio/transcriptions \
  -F model=whisper:tiny -F file=@speech.wav
```

The default desktop listener is unauthenticated on loopback, so other local
processes and users can reach it. See the [API reference](docs/API.md) for the
Unix socket, the authenticated server profile, request fields and errors.

## Development

```sh
cargo fmt --all -- --check
cargo build --workspace --locked
cargo test --workspace --locked
cargo clippy --workspace --all-targets --locked -- -D warnings
```

Real-model tests are opt-in. Inspect their fixtures before running them.

## Credits and licensing

Melstride is licensed under the [Apache License, Version 2.0](LICENSE).
See [NOTICE](NOTICE) for retained copyright and attribution notices.

Model weights are licensed separately. See the
[model manifest](crates/melstride-models/manifest.toml) for each model’s terms.

- [OpenAI Whisper](https://github.com/openai/whisper) uses
  [GGML weights from whisper.cpp](https://huggingface.co/ggerganov/whisper.cpp).
- [NVIDIA Parakeet TDT 0.6B v3](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3)
  is available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
  [Handy](https://github.com/handy-computer) converted and quantized the
  [GGUF weights](https://huggingface.co/handy-computer/parakeet-tdt-0.6b-v3-gguf).
- The 18 experimental entries are `transcribe.cpp` v0.6.0 GGUF entries. The
  manifest records these weight licences: MIT (Moonshine,
  GigaAM), Apache-2.0 (Cohere Transcribe 2, Voxtral Realtime) and OpenMDW-1.1
  (Nemotron ASR). Pinned commits and sources are in
  [`provenance.toml`](crates/melstride-models/provenance.toml).
- [Handy's transcribe.cpp](https://github.com/handy-computer/transcribe.cpp)
  powers local speech recognition.
