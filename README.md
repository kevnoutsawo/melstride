# ![Melstride — Local-first audio inference](docs/assets/melstride.svg)

**Melstride** is a local-first audio inference engine. Use it from the command
line, from Rust, or through an OpenAI-compatible HTTP endpoint. The first
release target is `v0.1.0-alpha.1`: Whisper and Parakeet transcription on CPU.

**[Embed Melstride in your app](docs/EMBEDDING.md)**

[Quickstart](docs/QUICKSTART.md) · [Agent prompt](#integrate-with-a-coding-agent) · [Rust](#rust-library) · [HTTP](#local-http) · [API reference](docs/API.md) · [Roadmap](docs/ROADMAP.md)

## Platform status

- **Prerelease:** [`v0.1.0-alpha.1` on GitHub](https://github.com/kevnoutsawo/melstride/releases/tag/v0.1.0-alpha.1)
  provides unsigned CPU builds for Linux x64, Windows x64, and macOS arm64
  (Apple Silicon). The macOS Apple Silicon tarball
  (`melstride-v0.1.0-alpha.1-macos-arm64.tar.gz`) includes both the CLI
  (`melstride`) and the transcription runner (`melstride-runner-transcribe`).
- **Embedding:** the [`melstride`](https://crates.io/crates/melstride) Rust
  crate (`=0.1.0-alpha.1`) is available on crates.io. C, Python, and Node.js
  bindings use the `melstride_ffi` C ABI library, which is built separately
  from `bindings/c` in this checkout. See
  [Embedding Melstride in your app](docs/EMBEDDING.md).
- **Source build:** see [Quick start](#quick-start).

## Quick start

Build from source. You need a current stable Rust toolchain, CMake, a C++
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

Cloud runners and streaming VAD are planned, not available. See the
[roadmap](docs/ROADMAP.md).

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

Depend on [`melstride`](https://crates.io/crates/melstride) (`=0.1.0-alpha.1`)
— or a path dependency on `crates/melstride` — and enable the Tokio runtime.
Reuse the handle across clips to keep the model loaded.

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
- [Handy's transcribe.cpp](https://github.com/handy-computer/transcribe.cpp)
  powers local speech recognition.
