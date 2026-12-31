# melstride

Local-first audio inference Rust SDK, CLI, and OpenAI-compatible HTTP daemon.

> **Pre-release (`0.1.0-alpha.2`):** Local Whisper and Parakeet transcription
> is the first supported capability. APIs and crate layouts may change before
> `0.1.0`.

## Installation

Add `melstride` and a Tokio runtime (with `macros` and `rt-multi-thread`) to
your `Cargo.toml`:

```toml
[dependencies]
melstride = "0.1.0-alpha.2"
tokio = { version = "1", features = ["macros", "rt-multi-thread"] }
```

Enable the optional `formats` feature if you also want compressed audio decoding
(MP3 and FLAC via `melstride-audio/formats`).

## Rust SDK example

Reuse [`LocalTranscriber`] across clips to keep the model loaded in memory:

```rust,no_run
#[tokio::main]
async fn main() -> Result<(), melstride::MelstrideError> {
    let transcriber = melstride::LocalTranscriber::load("whisper:tiny").await?;
    let transcript = transcriber.transcribe_wav("speech.wav").await?;
    println!("{}", transcript.text);
    Ok(())
}
```

See `examples/transcribe_wav.rs` in this crate for a runnable multi-file
example.

For optional local voice activity detection (Silero VAD v6 via ONNX Runtime),
use `melstride::LocalVad::load(model_path, runtime_path)`.

## Runners and models

> **Candidate for `0.1.0-alpha.3` (not published):** an opt-in Vulkan GPU runner,
> `melstride-runner-transcribe-vulkan`, for Linux and Windows x86-64. Setting
> `MELSTRIDE_VULKAN_DEVICE=<index>` selects it (install it with
> `melstride backend install transcribe-vulkan`; the SDK never downloads) and
> never falls back to CPU; unset keeps the CPU runner. The published
> `0.1.0-alpha.2` ignores the variable. See
> [docs/BACKENDS.md](https://github.com/kevnoutsawo/melstride/blob/main/docs/BACKENDS.md#vulkan-gpu-runner-alpha3-candidate).

`melstride` runs native inference in separate subprocess runners
(`melstride-runner-transcribe`, and optionally `melstride-runner-onnx` for VAD
or `melstride-runner-llama` for local GGUF chat). The runner crates are not
published to crates.io.

To use local transcription:

1. Install `melstride-runner-transcribe` from a released Melstride bundle, or
   build it from the
   [Melstride repository](https://github.com/kevnoutsawo/melstride). A
   `cargo install melstride` CLI has no built-in runner catalog, so
   `melstride backend` cannot fetch a runner for you.
2. Make the runner discoverable by placing it in one of:
   - `[daemon] runner_dir` in `~/.config/melstride/config.toml` (takes precedence),
   - the managed runner directory (`melstride backend list` shows paths), or
   - the same directory as your executable.
   (`PATH` is never searched.)
3. Pull a model once before calling `LocalTranscriber::load`:
   ```sh
   melstride pull whisper:tiny
   ```

The Rust library never downloads models or executable code on its own and never
falls back to cloud services.

## CLI and HTTP daemon

This crate also provides the `melstride` binary (`serve`, `pull`, `ls`, `ps`,
`rm`, `run`, `vad`, `bench`, `backend`). See the
[quickstart](https://github.com/kevnoutsawo/melstride/blob/main/docs/QUICKSTART.md)
and [API reference](https://github.com/kevnoutsawo/melstride/blob/main/docs/API.md)
for details.

## Licensing

Licensed under the [Apache License, Version 2.0](https://github.com/kevnoutsawo/melstride/blob/main/LICENSE).
See [NOTICE](https://github.com/kevnoutsawo/melstride/blob/main/NOTICE) for
retained copyright and attribution notices. Model weights are downloaded
separately under their own licenses.
