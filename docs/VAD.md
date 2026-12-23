# Local voice activity detection

Use Silero VAD to locate speech in a recording before transcription. One
Melstride runner holds one model in memory. Every call starts with fresh
recurrent state. This API processes complete clips up to ten minutes long.

## Build and run on Linux

Supply a trusted [ONNX Runtime CPU library](https://github.com/microsoft/onnxruntime/releases)
with API 24 and the upstream [Silero v6.2 model](https://github.com/snakers4/silero-vad/blob/v6.2/src/silero_vad/data/silero_vad.onnx).
The runtime path selects native code. Keep it under application control.
Neither file is bundled. Omit `--runtime` to use a [managed runtime](BACKENDS.md).

```sh
cargo build --locked --release -p melstride -p melstride-runner-onnx \
  --features melstride-runner-onnx/onnx
bin="$(cargo metadata --no-deps --format-version 1 | python3 -c 'import json,sys; print(json.load(sys.stdin)["target_directory"])')/release"
"$bin/melstride" vad --model ./silero_vad.onnx \
  --runtime /usr/lib/libonnxruntime.so --wav speech.wav
```

The CLI decodes WAV to mono 16 kHz and prints JSON. Each entry in
`probabilities` covers `frame_ms` (32 ms). Frame zero starts at time zero.
Use `duration_samples / 16000` to trim the last zero-padded window.
For example, 16,000 samples produce 32 scores, with 8 ms of audio in the last window.

## Embed in Rust

Install the managed runner or place the feature-enabled runner beside the executable. Keep the handle alive
across clips to avoid reloading the model. Pass 16 kHz mono samples to Rust.

```rust
let vad = melstride::LocalVad::load(model_path, runtime_path).await?;
let scores = vad.analyze(melstride::AudioBuffer::new(samples)).await?;
```

The runner accepts the upstream graph with inputs `input`, `state`, `sr`
and outputs `output`, `stateN` in that order. Exports with separate hidden
and cell inputs require a different adapter. Each request sends one clip
through the local pipe. The worker checks cancellation between frames.

## Verification

Linux CPU validation used ONNX Runtime 1.24.2 and Silero v6.2
(SHA-256 `1a153a22f4509e292a94e67d6f9b85e8deb25b4988682b7e174c65279d8788e3`).
Set both paths to absolute filenames to run the model-dependent tests.

```sh
MELSTRIDE_VAD_MODEL="$PWD/silero_vad.onnx" \
MELSTRIDE_ORT_LIB=/usr/lib/libonnxruntime.so \
cargo test --locked -p melstride-runner-onnx --features onnx -- --include-ignored
```

Tests exercise state reset, cancellation, runner reuse and a partial final
window. The numerical test compares eight frames of generated audio with
fixed v6.2 reference scores (absolute tolerance 0.0001). Default CI builds and tests the transport without loading native code.
