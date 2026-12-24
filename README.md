# ![Melstride — Local-first audio inference](docs/assets/melstride.svg)

**Melstride** is a local-first audio inference engine. Transcribe audio or [detect speech](docs/VAD.md) on your own hardware. Embed it in Rust,
transcribe a WAV file from the command line, or share a loaded model across
applications through an OpenAI-compatible transcription endpoint.

Run Whisper or Parakeet offline after downloading the weights. The server
defaults to local-only inference. To opt into cloud transcription, configure
a provider key and choose a [routing policy](docs/API.md).

[Quick start](#quick-start) · [Agent prompt](#integrate-with-a-coding-agent) · [Rust](#rust-library) · [HTTP](#local-http) · [API reference](docs/API.md) · [Roadmap](docs/ROADMAP.md)

**Platform support** · Linux CPU builds have been tested. Windows and macOS
testing is scheduled. Build from source during the developer preview.

## Quick start

A plain `cargo build --locked --release` builds only Melstride. Add the runners
you use. See [on-demand installation](docs/BACKENDS.md) for managed runners.

For local transcription on Linux, install stable Rust, CMake, a C++ compiler, pkg-config, Clang
with libclang, and Python 3. From the repository root, build the engine
and its runner. The metadata command finds your Cargo output directory
even if you use a shared build cache.

```sh
cargo build --locked --release -p melstride -p melstride-runner-transcribe
target="$(cargo metadata --no-deps --format-version 1 |
  python3 -c 'import json,sys; print(json.load(sys.stdin)["target_directory"])')"
bin="$target/release"
```

Download Whisper Tiny once. Replace `speech.wav` with a local recording.

```sh
"$bin/melstride" pull whisper:tiny
"$bin/melstride" run whisper:tiny speech.wav
```

For repeated requests, start the local server and leave this terminal open.

```sh
"$bin/melstride" serve
```

For MP3 and FLAC input, rebuild the CLI with
`cargo build --locked --release --features formats` and pass a local
`.mp3` or `.flac` file to `melstride run`. Compressed inputs have a 128 MiB
and ten-minute limit. The default build, VAD, HTTP uploads and benchmarks
use WAV. See [runner packaging and offline checks](docs/BACKENDS.md#stage-linux-runners).

![Melstride transcribes WAV audio locally with Whisper or Parakeet by default. The HTTP server can optionally route audio to OpenAI. Both paths return text.](docs/assets/transcription.svg)

The Rust library and CLI run locally. The HTTP server also supports cloud
transcription when you enable cloud routing and supply an OpenAI API key.

Each local model runs in its own supervised process. For source builds, keep
`melstride-runner-transcribe` beside the executable or set `runner_dir`
under `[daemon]` to an absolute directory in `~/.config/melstride/config.toml`.
Linux stores models in `~/.local/share/melstride/models` by default.
Both paths respect XDG overrides.

## Integrate with a coding agent

Start the server above, then paste this prompt into your agent from your app's repository.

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

Add a path dependency on `crates/melstride` and enable the Tokio runtime.
Reuse the handle across utterances to keep the model loaded.

```rust
#[tokio::main]
async fn main() -> Result<(), melstride::MelstrideError> {
    let model = melstride::LocalTranscriber::load("whisper:tiny").await?;
    let transcript = model.transcribe_wav("speech.wav").await?;
    println!("{}", transcript.text);
    Ok(())
}
```

## Local HTTP

From another terminal, with the desktop profile running:

```sh
curl --fail-with-body http://127.0.0.1:7342/v1/audio/transcriptions \
  -F model=whisper:tiny -F file=@speech.wav
```

The desktop listener is unauthenticated on loopback. Other local processes
can reach it. Linux clients can also use the per-user Unix socket at
`$XDG_RUNTIME_DIR/melstride/melstride.sock`. The separate server profile
requires an explicit bind and `MELSTRIDE_API_KEY`. Use TLS termination before
network access. See the [API reference](docs/API.md) for supported request
fields, model management, error responses and routing.

## Local chat

The optional [llama.cpp runner](docs/API.md#post-v1chatcompletions) serves downloaded GGUF models through the chat completions API, including streamed responses.

## Development

```sh
cargo fmt --all -- --check
cargo build --workspace --locked
cargo test --workspace --locked
cargo clippy --workspace --all-targets --locked -- -D warnings
```

The real-model tests are opt-in. Inspect their fixtures before running.
Use `melstride bench --model whisper:tiny --wav speech.wav -n 10` with the
desktop daemon running to measure model and transport costs separately.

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
