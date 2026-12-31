# Embedding Melstride in your app

Melstride runs transcription in a separate **runner** process that your app
launches and talks to over pipes. Embedding ships three things: your app
(linked to the SDK), the runner executable, and a pulled model.

Release `v0.1.0-alpha.2` provides unsigned CPU CLI and runner builds for Linux
x64, Windows x64, and macOS arm64 (Apple Silicon). The unsigned macOS Apple
Silicon tarball (`melstride-v0.1.0-alpha.2-macos-arm64.tar.gz`) includes both
the CLI (`melstride`) and the transcription runner
(`melstride-runner-transcribe`). Rust apps can depend on the
[`melstride`](https://crates.io/crates/melstride) crate (`=0.1.0-alpha.2`); the
C, Python, and Node.js bindings require building `melstride_ffi` separately
from `bindings/c` in this checkout.

The Linux release is the standalone `melstride` CLI plus runners it installs on
demand; the Windows `.zip` and macOS `.tar.gz` archives each contain the CLI and
the runner. See [RELEASE_NOTES.md](../RELEASE_NOTES.md). Alpha.2 adds
18 experimental transcription entries ([MODELS.md](MODELS.md)) and an
experimental Rust streaming API ([STREAMING.md](STREAMING.md)). Streaming is Rust
only: the C, Python and Node bindings in this checkout have no streaming
session calls.

## Pick an integration

| Your app | Use | Where |
| --- | --- | --- |
| Rust | `LocalTranscriber` ([crates.io](https://crates.io/crates/melstride)) | [below](#rust) |
| C, C++, other FFI | C ABI library `melstride_ffi` | `bindings/c` ([build](#c-abi)) |
| Python | ctypes binding over the C ABI | [`bindings/python`](../bindings/python/README.md) |
| Node.js | binding over the C ABI | [`bindings/node`](../bindings/node/README.md) |
| Any language | Local HTTP server | [Quickstart](QUICKSTART.md#http), [API](API.md) |

## Rust

```toml
[dependencies]
melstride = "=0.1.0-alpha.2"
tokio = { version = "1", features = ["macros", "rt-multi-thread"] }
```

```rust
#[tokio::main]
async fn main() -> Result<(), melstride::MelstrideError> {
    let s = melstride::LocalTranscriber::load("whisper:tiny").await?;
    println!("{}", s.transcribe_wav("speech.wav").await?.text);
    Ok(())
}
```

`load` starts the runner and never downloads weights. Reuse one
`LocalTranscriber`: each load pays model startup. Dropping it stops the runner.
The `=` pins the exact pre-release version, which Cargo never picks by default.
Upgrade the crate and runner together; they must share a protocol version.

## C ABI

Release archives ship only the CLI and runner, not `melstride_ffi`.
`bindings/c` is an independent Cargo workspace, so build the FFI library
separately with `--manifest-path`. Its output directory may be configured, so
ask Cargo:

```sh
cargo build --release --manifest-path bindings/c/Cargo.toml
cargo metadata --no-deps --format-version 1 --manifest-path bindings/c/Cargo.toml |
  python3 -c 'import json,sys; print(json.load(sys.stdin)["target_directory"])'
```

The library is `release/libmelstride_ffi.so` (Linux), `melstride_ffi.dll`
(Windows) or `libmelstride_ffi.dylib` (macOS) under that directory. Python and
Node read its **absolute** path from `MELSTRIDE_FFI_LIBRARY`: a relative path
depends on the working directory, and a bare name falls back to the OS search
path, which can load the wrong library. Set it in your app's launcher.

## Get the runner

Prefer the prebuilt release CLI and runner. They come from the alpha packaging
wrapper, which excludes a component with unconfirmed redistribution terms.
**Do not redistribute stock transcribe.cpp builds**, including plain
`cargo build` output; see [Binary licensing](LICENSING.md#open-distribution-question).
Ship `LICENSE`, `NOTICE` and `THIRD_PARTY_NOTICES.md` with every binary.

- **Managed (Linux only):** the platform-specific catalog of sizes and SHA-256
  values is embedded only in the downloaded Linux CLI.
  `melstride backend install transcribe` verifies and installs the runner under
  the data directory, where the library finds it. Windows and macOS archives
  have no managed install: they include the runner beside the CLI, so use the
  bundled path below.
- **Bundled (recommended for embedding):** copy the release runner
  (`melstride-runner-transcribe`, `.exe` on Windows) into a directory you control
  and set an absolute `runner_dir`:

```toml
# config.toml: ~/.config/melstride/ on Linux, the OS config dir elsewhere
[daemon]
runner_dir = "/abs/path/to/your-app/runners"
```

While `runner_dir` is set, `backend install transcribe` refuses: you own the
directory. The runner is never found via `PATH`, so a file earlier on `PATH`
cannot stand in. Use an absolute path because for Python and Node the host
executable is `python` or `node`. See [backends](BACKENDS.md#locations-and-memory).

Source builds (`cargo build --locked --release -p melstride-runner-transcribe`)
are for development only.

### Optional Vulkan GPU runner (alpha.3 candidate)

Candidate for `v0.1.0-alpha.3`; not in the published alpha.2 release or
crate, which ignore `MELSTRIDE_VULKAN_DEVICE`. Setting
`MELSTRIDE_VULKAN_DEVICE=<index>` in your process environment makes the SDK
(Rust, C, Python, Node.js) use `melstride-runner-transcribe-vulkan` exclusively,
with no CPU fallback; unset or empty keeps the CPU runner, and
`runner_backend = "cpu"` forces it. The SDK forwards that variable (and
`VK_ICD_FILENAMES`, `VK_DRIVER_FILES`) to the Vulkan runner only; other
`MELSTRIDE_*` variables stay stripped.

The SDK never downloads. Provision the Vulkan runner with
`melstride backend install transcribe-vulkan` (same user and environment as
your app), or copy it next to the CPU runner in your `runner_dir` (Linux x86-64
and Windows x64 only). A missing binary, missing driver or loader, no hardware
GPU, a software renderer or a bad index makes the load fail with an error that
names the cause. Ship it only as an explicit user choice: your app must not
require a GPU driver. On Windows, users need their GPU vendor's driver and the
Visual C++ Redistributable (x64) (see below); the Vulkan SDK is not needed.
Release files, and GPU tests of the release build, are pending. See
[backends](BACKENDS.md#vulkan-gpu-runner-alpha3-candidate).

## Pre-pull the model

Runtime calls never download. Run `melstride pull whisper:tiny` once at install
or first run (SHA-256 verified), as the same user and environment as your app so
both see one data directory. A missing model fails `load` with `model not
installed. Run melstride pull <model>`. After the pull, transcription works
offline. `melstride ls` lists models and licences (Parakeet needs CC-BY-4.0
credit). Prefer the established Whisper and Parakeet entries for a shipped app:
18 other entries are experimental and explicit opt-in, and only 6 of them were
tried (Linux CPU, one short clip); see [MODELS.md](MODELS.md).

## Windows and signing

Target machines need the Microsoft Visual C++ Redistributable (x64); without
it the runner and `melstride_ffi.dll` may fail to start. Release
`v0.1.0-alpha.2` binaries — including the macOS Apple Silicon tarball — are
unsigned on every platform. SHA-256
detects damage, not authorship. Authenticode-sign your
Windows app, DLL and runner to avoid SmartScreen warnings. On macOS, sign every
Mach-O inside-out with your Developer ID, enable the hardened runtime, notarize
and staple. Re-test after signing. The runner runs with your users' rights, so
install it where only your installer and administrators can write.
