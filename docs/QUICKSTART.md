# Transcribe your first WAV

## Linux x86-64 package

Follow the [verified CLI install](../README.md#get-your-first-transcript)
with a short English WAV. Run the remaining package examples from the
directory containing both `melstride` and `speech.wav`. On Windows and macOS,
the workspace passes CI but the release has no native packages yet.

To use Parakeet instead, run these commands.

```sh
./melstride pull parakeet:0.6b-v3
./melstride run parakeet:0.6b-v3 speech.wav
```

### Language and models

The language setting defaults to `en`. For speech in another language, set it
in `~/.config/melstride/config.toml`:

```toml
[general]
language = "auto"
```

The Linux alpha has eight transcription entries. Sizes are rounded and
exclude the runner. Start with Tiny to test the integration.

| Model | Weights | Notes |
| --- | ---: | --- |
| `whisper:tiny` | 78 MB | Smallest download |
| `whisper:base` | 148 MB | Next size up |
| `whisper:small` | 488 MB | Mid-sized Whisper |
| `whisper:medium` | 1.53 GB | Larger multilingual model |
| `whisper:large-v3` | 3.10 GB | Largest Whisper download |
| `whisper:large-v3-turbo` | 1.62 GB | Smaller than large-v3 |
| `parakeet:0.6b-v3` | 740 MB | Q8, automatic language selection across 25 European languages |
| `parakeet:0.6b-v3-q4` | 485 MB | Q4, smaller weights for the same languages |

Melstride downloads the weights directly from Hugging Face at the revision
pinned in the registry and verifies SHA-256. The CPU runner is a separate
download from Melstride's GitHub release. Neither download sends your WAV.

Run `./melstride ls` for licenses and hardware fit. The list also includes
chat models that need a separate runner. Use `GET /v1/models` to discover
models the running service advertises.

[transcribe.cpp](https://github.com/handy-computer/transcribe.cpp) supports
additional architectures. Melstride pins version 0.6.0 and resolves
`pull` and `run` through its [model registry](../crates/melstride-models/manifest.toml).
[Candidate models](MODELS.md) still need packaging and validation.

## HTTP

Run `./melstride serve` and leave it running. From a second terminal in
the same directory, follow the [HTTP example](../README.md#local-http).
For an application, use the [agent prompt](../README.md#integrate-with-a-coding-agent)
or run the [Python example](../examples/transcribe.py) from this checkout.

```sh
python3 examples/transcribe.py speech.wav
```

The example connects directly to the default loopback server and checks
the model ID, locality and transcription capability before uploading a short
clip. It prints the transcript to your terminal. Keep the server's default
`local_only` routing for offline use. Stop the server with Ctrl-C.

## Troubleshooting

| Symptom | Next step |
| --- | --- |
| CLI checksum mismatch | Stop. Confirm the tag, filename and SHA-256 against the release before trying again. |
| Model transfer interrupted | Repeat the same pull. The alpha retains partial weights and requests the remaining bytes. |
| Model missing | Run `./melstride ls` and pull the exact model. Use the same account and data directory as the server. |
| Runner unavailable | Check `./melstride backend list`. Use `./melstride backend install transcribe` for the Linux package. For source builds, build the runner below. |
| HTTP connection refused | Start the desktop server and check `curl -fsS http://127.0.0.1:7342/healthz`. |
| Invalid audio | Use PCM or float WAV, 8–192 kHz. Renaming an MP3 does not convert it. See [audio limits](API.md#post-v1audiotranscriptions). |

## Build from source

Use this path for Rust development or optional backends. The following commands
target Linux. Start from a checkout of the version you want to use.

You need a current stable Rust toolchain, CMake, a C++ compiler, pkg-config,
Clang with libclang, and Python 3. The first build needs network access for Rust
dependencies. From the source root:

```sh
cargo build --locked --release -p melstride -p melstride-runner-transcribe
target="$(cargo metadata --no-deps --format-version 1 |
  python3 -c 'import json,sys; print(json.load(sys.stdin)["target_directory"])')"
bin="$target/release"
```

This builds the CLI and the transcription runner, a separate process that
loads the model. Keep them in the same directory. Build on the machine that
runs them: a native build may use CPU instructions that another machine lacks.

From the source root, put a short recording at `speech.wav` and run:

```sh
"$bin/melstride" pull whisper:tiny
"$bin/melstride" run whisper:tiny speech.wav
```

## Rust SDK

The library does not need the server. From the source root, in the terminal
where you set `bin`, create an example app beside the source tree:

```sh
cargo new ../melstride-example
cargo add --manifest-path ../melstride-example/Cargo.toml --path "$PWD/crates/melstride"
cargo add --manifest-path ../melstride-example/Cargo.toml tokio --features macros,rt-multi-thread
```

Replace `../melstride-example/src/main.rs` with:

```rust
#[tokio::main]
async fn main() -> Result<(), melstride::MelstrideError> {
    let model = melstride::LocalTranscriber::load("whisper:tiny").await?;
    let transcript = model.transcribe_wav("speech.wav").await?;
    println!("{}", transcript.text);
    Ok(())
}
```

The library looks for the runner beside your application's executable, so
copy it there after building. Then run the app from the directory that holds
`speech.wav`:

```sh
cargo build --manifest-path ../melstride-example/Cargo.toml --target-dir ../melstride-example/target
cp "$bin/melstride-runner-transcribe" ../melstride-example/target/debug/
../melstride-example/target/debug/melstride-example
```

To keep the runner elsewhere, set `runner_dir` under `[daemon]` in
`config.toml` to its absolute directory.

## Offline use

Once the runner and model are installed, the CLI, HTTP service and Rust
library can transcribe without a network connection. Try the same recording
with networking disabled. New downloads still need connectivity.

## Cleanup

Stop the server and run `./melstride rm whisper:tiny` from the package
directory. For source builds, use `"$bin/melstride" rm whisper:tiny`.
Repeat for any other test models. Check for shared data before removing
`~/.local/share/melstride` or `~/.config/melstride` (XDG overrides apply).
