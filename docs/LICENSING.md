# Binary licensing

This page covers the Linux x86_64 CPU builds of `melstride` and
`melstride-runner-transcribe` with default features. Other platforms, features
and runners need their own review. It is an engineering inventory, not legal
advice.

Melstride itself is Apache-2.0. See `LICENSE` and `NOTICE`.

## Generate the notices

```bash
cargo fetch --locked
python3 scripts/notices.py
```

This writes `THIRD_PARTY_NOTICES.md`. Ship it with `LICENSE` and `NOTICE`
wherever either binary is distributed.

Run it with the same `Cargo.lock` and Rust toolchain as the release build. The
standard library is linked into both binaries, and its notices come from the
toolchain. The output has no timestamps or local paths, so the same inputs give
the same file. The script stops if a crate ships no license text or if a native
notice it extracts has moved.

`cargo tree` selects the crates, using normal dependencies only. This includes
procedural macros, which are not linked, and leaves out build tools such as
`cmake` and `cc`. `cargo metadata` supplies licenses and source paths.

## Points to know

| Component | License | Note |
| --- | --- | --- |
| `option-ext` | MPL-2.0 | Used through `dirs`. Recipients must be told where to get its source; the notices link to it. |
| `webpki-roots` | CDLA-Permissive-2.0 | Root certificate data. The license text must be shared with the data. |
| `ring` | Apache-2.0 AND ISC | The notices also list the copyright lines in its C and assembly sources. |
| Rust standard library | Mostly MIT OR Apache-2.0 | Not visible to `cargo metadata`. |

`transcribe-cpp-sys` 0.6.0 builds these native sources into the runner:

| Component | License | Notice taken from |
| --- | --- | --- |
| transcribe.cpp, ggml, miniz, Silero VAD segmentation | MIT | License files in the crate |
| llamafile matrix kernels | MIT, Mozilla Foundation | `sgemm.cpp` header |
| YaRN code | MIT, Jeffrey Quesnelle and Bowen Peng | `ops.cpp` comment |
| SLEEF ports | BSL-1.0 | `torch_logf.h` comment; `cohere_v2/align.cpp` has ports too |

The runner loads the system C and C++ libraries dynamically. OpenMP, BLAS and
GPU backends are off. Setting `TRANSCRIBE_DIR` or extra CMake options can change
this and makes the inventory invalid.

Model weights are separate downloads with their own licenses. They are not in
these binaries or in the notices.

## Native source review

The generator includes [native notices](notices/native.md) for Arm Optimized
Routines, FP16, llama.cpp and Unicode. The [model port inventory](notices/model-ports.md)
includes upstream texts for NeMo, Whisper and Cohere references. These files
document source comments and identified upstream revisions. Recheck the
inventory whenever transcribe.cpp or its build options change.

### Open distribution question

The stock transcribe.cpp 0.6.0 runner includes a long-form Parakeet
segmenter ported from Kestrel 0.9.1. Redistribution terms for the port
remain unconfirmed. The alpha packaging wrapper omits the source and
header, removes references in a build-local translation unit and rejects
binaries exposing the original segmentation symbols. Review each new
upstream revision and verify both packages before release. A standard
Cargo build is for development only.

Private staging includes notices alongside the CLI and runners. Keep the notice
files available with every binary download, including standalone runners.
