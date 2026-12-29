# ![Melstride — Local-first audio inference](docs/assets/Header.png)

Transcribe a WAV file on your CPU with Whisper or Parakeet. Use the CLI for one
recording, keep a model warm behind a local HTTP endpoint, or embed the engine
in Rust. After the first download, local transcription works offline.

**[Download v0.1.0-alpha.1](https://github.com/kevnoutsawo/melstride/releases/tag/v0.1.0-alpha.1)** · [Quickstart](docs/QUICKSTART.md) · [Coding agent](#integrate-with-a-coding-agent) · [HTTP API](docs/API.md) · [Rust](docs/QUICKSTART.md#rust-sdk) · [Roadmap](docs/ROADMAP.md)

## Get your first transcript

**Linux x86-64 CPU, glibc 2.35 or newer.** Put a short English recording named
`speech.wav` in a fresh directory and open a terminal there. You'll need
`curl`, `sha256sum` and an internet connection for setup. No GitHub login,
Rust toolchain, GPU or API key required.

```sh
base=https://github.com/kevnoutsawo/melstride/releases/download/v0.1.0-alpha.1
curl -fL "$base/melstride" -o melstride &&
  echo '28232108ad08b4da65b38e423af0d19b8bfc9f3bb6325961b2b6217c55180ef6  melstride' | sha256sum -c - &&
  chmod +x melstride &&
  ./melstride pull whisper:tiny &&
  ./melstride run whisper:tiny speech.wav
```

First pull installs a CPU-matched runner and Whisper Tiny (~78 MB of weights).
The checksum checks file integrity. This alpha is unsigned. The transcript
appears on stdout and timings on stderr. For example, a voice note might return
`The train leaves at 9. I'll meet you at the station.`

Try `./melstride run whisper:tiny speech.wav` again offline. If a model download
stops, repeat `./melstride pull whisper:tiny` to resume. See [all eight transcription models](docs/QUICKSTART.md#language-and-models)
or [troubleshooting](docs/QUICKSTART.md#troubleshooting).

## Local HTTP

Keep the following command running in the same directory.

```sh
./melstride serve
```

Open another terminal in that directory. Check that your selected model has
`"local":true` and `"capability":"transcribe"` before sending audio.

```sh
curl -fsS http://127.0.0.1:7342/v1/models
```

```sh
curl --fail-with-body http://127.0.0.1:7342/v1/audio/transcriptions \
  -F model=whisper:tiny -F file=@speech.wav
```

Read `text` from the JSON response. See the [runnable Python example](examples/transcribe.py)
or inspect [OpenAPI](http://127.0.0.1:7342/openapi.json) while the server runs.
The default desktop listener has no authentication. Other local users and
processes can reach it. See [server authentication](docs/API.md#server-authentication)
before allowing remote access.

![HTTP transcription runs locally by default. OpenAI requires explicit cloud routing and a key.](docs/assets/Routing.png)

## Integrate with a coding agent

Start the [local server](#local-http). Paste this prompt into your coding agent
from your application's repository.

```text
Add local WAV transcription to this app's backend using Melstride.
Inspect the app and follow its existing HTTP and test conventions.
Default to http://127.0.0.1:7342 (no /v1 suffix) and whisper:tiny.
Use trusted server configuration, never a URL from an incoming request.
Keep connections on loopback, bypass proxies and reject redirects.
Before uploading, GET /v1/models. Example entry in the JSON response:
{"data":[{"id":"whisper:tiny","local":true,"capability":"transcribe"}]}
Require all three fields on the SAME entry: exact configured id, local
strictly true, capability "transcribe". Fail closed on missing fields.
Only then POST /v1/audio/transcriptions as multipart/form-data with
file (WAV bytes, filename speech.wav), model, response_format=json.
Return the string in the JSON text field. Set explicit timeouts.
Handle unavailable server, missing model, invalid WAV and timeouts.
Handle 413 (default 25 MiB multipart limit) and overlong WAV rejections.
Never log audio or transcripts. Never switch providers automatically.
Mock success and failure. Assert no upload for missing, remote, chat or
incomplete model entries. Test against a running local server if available.
Report tests run and show how to try one WAV file.
```

## Release scope

| Path | Available today |
| --- | --- |
| Linux x86-64 alpha | WAV transcription, baseline and x86-64-v3 CPU runners, CLI and HTTP. Parakeet checkpoints with a VAD head accept one segment per request. |
| macOS and Windows | Workspace build and test CI. Packaged inference still needs validation. |
| [Build from source](docs/QUICKSTART.md#build-from-source) | Rust library, [optional runners](docs/BACKENDS.md), local GGUF [chat](docs/API.md#post-v1chatcompletions) and [clip VAD](docs/VAD.md). |

Local transcription is the default. The HTTP server can use OpenAI with explicit
[cloud routing](docs/API.md#configuration-configmelstrideconfigtoml) and a key.
Streaming VAD and dedicated cloud runners remain on the roadmap.

## Rust library

Add a path dependency on `crates/melstride` and enable the Tokio runtime.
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
application. The [SDK quickstart](docs/QUICKSTART.md#rust-sdk) shows both.

## Development

Requires Rust 1.89+ and the prerequisites in [Build from source](docs/QUICKSTART.md#build-from-source).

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
