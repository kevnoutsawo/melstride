# Binary licensing

This page covers the Linux x86_64 CPU builds of `melstride` and
`melstride-runner-transcribe` with default features. Other features and runners
need their own review. The manual inventory below was compiled for Linux. The
generator (`scripts/notices.py`) also writes notices for the Windows x86_64 and
macOS arm64 archive builds, adding `docs/notices/objc2.md` for the two `objc2`
crates on macOS; review that output before shipping those archives. Every
release archive and Linux download set carries `LICENSE`, `NOTICE` and
`THIRD_PARTY_NOTICES.md`. It is an engineering inventory, not legal advice.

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
these binaries or in the notices. Licences recorded in the manifest for the 18
experimental entries are MIT (Moonshine, GigaAM), Apache-2.0 (Cohere
Transcribe 2, Voxtral Realtime) and OpenMDW-1.1 (Nemotron ASR); Parakeet needs
CC-BY-4.0 credit. See [MODELS.md](MODELS.md).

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
binaries exposing the original segmentation symbols. The Windows and macOS
packaging script (`scripts/native_package.py`) applies the same omission with
`scripts/omit_kestrel.cmake` and checks the built runner. Review each new
upstream revision and verify both packages before release. A standard
Cargo build is for development only.

Private staging includes notices alongside the CLI and runners. Keep the notice
files available with every binary download, including standalone runners.

### Upstream history of the excluded segmenter

These details describe the unmodified upstream source only.

- Project: <https://github.com/m87-labs/kestrel>, <https://pypi.org/project/kestrel/0.9.1/>
- Local files: `src/arch/parakeet/longform.h`, `src/arch/parakeet/longform.cpp`
- Relationship: port. `longform.h` states "Port of kestrel 0.9.1 segment.py / vad.py."
- Revision: commit `0e637ebf46964a9d1c15121eb40a09005bddbc05`, whose
  `pyproject.toml` has version 0.9.1. The repository has no `v0.9.1` tag.

| Upstream file | Ported parts named in `longform.h` |
|---|---|
| [`kestrel/models/parakeet_tdt/segment.py`](https://github.com/m87-labs/kestrel/blob/0e637ebf46964a9d1c15121eb40a09005bddbc05/kestrel/models/parakeet_tdt/segment.py) | `pauses_from_speech`, `next_cut`, `fits_one_segment`, `pause_segments` |
| [`kestrel/models/parakeet_tdt/vad.py`](https://github.com/m87-labs/kestrel/blob/0e637ebf46964a9d1c15121eb40a09005bddbc05/kestrel/models/parakeet_tdt/vad.py) | `speech_regions` |
| [`kestrel/models/asr/audio.py`](https://github.com/m87-labs/kestrel/blob/0e637ebf46964a9d1c15121eb40a09005bddbc05/kestrel/models/asr/audio.py) | `AudioChunks.chunks` block sizing |

kestrel is also the behavioral reference for the length masking and the global
symbol budget options in `src/arch/parakeet/` and `src/conformer/`.

**Copyright and license: none found to reproduce.** At this commit:

- the three files above have no copyright, SPDX or license header;
- no path in the repository tree contains "license", "notice" or "copying";
- `pyproject.toml` and the PyPI metadata for 0.9.1 declare no license;
- the README "License" section reads: "Local inference is free and requires no
  API key." and "Finetuned-model inference requires a Moondream API key", with
  a link to <https://moondream.ai/pricing>;
- `MANIFEST.in` includes `LICENSE.md`, but the repository has no such file. It
  was removed in commit
  [`fb8d0d7`](https://github.com/m87-labs/kestrel/commit/fb8d0d7e1799bb87b846c92f2f7275a32a2dc020)
  ("prepare 0.1.1 for release"). The
  [earlier text](https://github.com/m87-labs/kestrel/blob/5f3b0fd2f66bc05cf1a480c4223061209a35ce85/LICENSE.md)
  was a Business Source License naming M87 Labs, Inc. as licensor.
