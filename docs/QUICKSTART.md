# Quickstart

Transcribe a WAV file with Melstride on a Linux x86-64 CPU. The planned first
release target is `v0.1.0-alpha.1`; these steps build from source.

## 1. Build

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

## 2. Pull a model and transcribe

```sh
"$bin/melstride" pull whisper:tiny
"$bin/melstride" run whisper:tiny speech.wav
```

Replace `speech.wav` with your recording. `pull` downloads the weights and
verifies their SHA-256. The transcript goes to standard output and timings go
to standard error.

### Language and models

The language setting defaults to `en`. For speech in another language, set it
in `~/.config/melstride/config.toml`:

```toml
[general]
language = "auto"
```

| Model | Download | Notes |
| --- | --- | --- |
| `whisper:tiny` | 78 MB | Lowest accuracy tier |
| `whisper:small` | 488 MB | Medium accuracy tier |
| `parakeet:0.6b-v3` | 740 MB | 25 European languages |
| `parakeet:0.6b-v3-q4` | 485 MB | Smaller Parakeet quantization |

Run `"$bin/melstride" ls` for all models, their licences and their fit for
your hardware.

## HTTP

```sh
"$bin/melstride" serve
```

In another terminal:

```sh
curl --fail-with-body http://127.0.0.1:7342/v1/audio/transcriptions \
  -F model=whisper:tiny -F file=@speech.wav -F language=auto
```

The response is JSON with the transcript in `text`. Stop the server with
Ctrl-C. It listens on loopback without authentication; see the
[API reference](API.md) before exposing it in any other way.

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

After you have built the binaries and pulled a model, `run`, the local server
and the Rust library transcribe without network access. Transcription routing
defaults to `local_only`. Building or pulling anything new needs the network
unless it is already cached.

## Cleanup

Stop the server, then delete the models you pulled:

```sh
"$bin/melstride" rm whisper:tiny
```

- Repeat `rm` for each other model.
- Delete the `melstride-example` directory if you created it.
- `cargo clean` removes build output. With a shared Cargo target directory, it
  also removes other projects' output.
- Models and managed runners live in `~/.local/share/melstride`, and settings
  in `~/.config/melstride` (XDG overrides apply). Remove these only if no other
  Melstride installation or app uses them.
