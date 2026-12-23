# Melstride

Local speech inference for developers. Load an installed Whisper or Parakeet
model from Rust, run it on a WAV file, or share a warm runner over HTTP.
Each model runs in its own supervised process. The engine builds without
Miril, Slint, microphone capture, or global keyboard hooks.

**Private developer build.** Linux CPU is the tested target. No stable release,
hosted service or published crates yet. See [roadmap](docs/ROADMAP.md).

## Quick start

Install a current stable Rust toolchain, CMake, a C++ compiler, pkg-config,
and Clang with libclang. From the workspace root on Linux:

```sh
cargo build --locked --release --workspace
bin="$(cargo metadata --no-deps --format-version 1 | python3 -c 'import json,sys; print(json.load(sys.stdin)["target_directory"])')/release"
"$bin/melstride" pull whisper:tiny
"$bin/melstride" run whisper:tiny speech.wav
"$bin/melstride" serve
```

Keep `melstride-runner-transcribe` beside the executable. When embedding,
place the runner beside the host executable or configure an absolute
`[daemon] runner_dir` in `~/.config/melstride/config.toml`. Models live in
`~/.local/share/melstride/models` by default on Linux. XDG overrides apply.
Downloads are explicit. The two products have separate preferences and
keychain entries. No legacy Miril data is moved on startup.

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
can reach it. Miril on Linux uses the per-user Unix socket at
`$XDG_RUNTIME_DIR/melstride/melstride.sock`. The separate server profile
requires an explicit bind and `MELSTRIDE_API_KEY`. Use TLS termination before
network access. See the [API reference](docs/API.md) for supported request
fields, model management, error responses and routing.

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

## Credits

Extracted from the MIT-licensed [Miril project](https://github.com/kevnoutsawo/miril).
[MIT license](LICENSE) covers the code. Model weights have separate terms in the
[model manifest](crates/melstride-models/manifest.toml). The Parakeet TDT 0.6B v3
models are NVIDIA weights, converted by handy-computer, under CC BY 4.0.
