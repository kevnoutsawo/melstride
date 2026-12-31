# Melstride v0.1.0-alpha.3 (candidate, not published)

**Status: draft for review.** Nothing below is released. Release files,
their hashes and release-build GPU tests are pending. Until `v0.1.0-alpha.3` is
published, use the published release:
[v0.1.0-alpha.2](#melstride-v010-alpha2-published-prerelease) below, and the
crate `melstride =0.1.0-alpha.2`.

## What alpha.3 adds

- **Opt-in Vulkan GPU transcription runner** for Linux x86-64 and Windows x64:
  `melstride-runner-transcribe-vulkan` (`.exe` on Windows), a separate
  baseline (portable x86-64) binary. CPU remains the default.
- Install it with `melstride backend install transcribe-vulkan`. A CPU install
  or CPU `pull` never downloads it, and Melstride installs no system Vulkan
  packages: you need your GPU vendor's driver and the Vulkan loader.
- `MELSTRIDE_VULKAN_DEVICE=0` (or another device index) selects that binary and
  no other for `pull`, `run`, `serve` and the SDK. Unset: CPU, as in alpha.2.
- A missing driver, no hardware GPU, a bad index, a software renderer or too
  little VRAM stops with an error. There is no silent CPU fallback.
- The Kestrel-derived segmenter stays excluded, as in the CPU runners.

State of the source: runner Vulkan selection and errors, the
`transcribe-vulkan` catalog key, CLI and SDK binary selection and the Windows
packaging path are implemented. `[daemon] runner_backend = "cpu"` forces the
CPU runner even with the variable set. The catalog in the repository is empty
by design: the release scripts generate it from the exact uploaded files and
embed it in the CLI. Details: [BACKENDS.md](docs/BACKENDS.md#vulkan-gpu-runner-alpha3-candidate).

## Try it (once alpha.3 is published)

Linux x86-64. The CLI installs the CPU runner on demand, so only the Vulkan
runner is explicit:

```sh
melstride backend install transcribe-vulkan
export MELSTRIDE_VULKAN_DEVICE=0
melstride pull whisper:tiny
melstride run whisper:tiny speech.wav      # runs on Vulkan device 0
unset MELSTRIDE_VULKAN_DEVICE              # back to CPU
```

Windows x64 (PowerShell). The archive includes the CPU
`melstride-runner-transcribe.exe`, which stays the default:

```powershell
.\melstride.exe backend install transcribe-vulkan
$env:MELSTRIDE_VULKAN_DEVICE = "0"
.\melstride.exe run whisper:tiny speech.wav   # runs on Vulkan device 0
Remove-Item Env:MELSTRIDE_VULKAN_DEVICE        # back to CPU
```

Which index is your GPU depends on the Vulkan device order; a wrong index
fails and lists the devices found.

You supply: on Linux the GPU driver and `libvulkan.so.1`; on Windows the GPU
vendor's driver (it provides `vulkan-1.dll`) and the Microsoft Visual C++
Redistributable (x64), as for the CPU runner. The Vulkan SDK is only for
building. Rust: depend on `melstride =0.1.0-alpha.3`
(not on crates.io until published) and set the variable in your process
environment before loading a model.

## Upgrade checklist: alpha.2 to alpha.3

- [ ] Upgrade the CLI, runners and crate together. They must share a protocol
  version; mixing alpha.2 and alpha.3 files is unsupported.
- [ ] Re-verify downloads against the alpha.3 `SHA256SUMS` / `.sha256` files.
- [ ] Linux: run `melstride --version` (expect `melstride 0.1.0-alpha.3`), then
  `melstride pull whisper:tiny`; the CPU runner is fetched again for the new
  version.
- [ ] Windows: replace the whole folder, keeping `melstride.exe` and the CPU
  runner side by side.
- [ ] Embedded apps: bump `melstride = "=0.1.0-alpha.3"` and rebuild; if you set
  `runner_dir`, replace the runners in it (`backend install` refuses while it
  is set).
- [ ] GPU users only: install a current GPU driver and Vulkan loader, run
  `melstride backend install transcribe-vulkan`, then set
  `MELSTRIDE_VULKAN_DEVICE`. Skip this and nothing changes.
- [ ] Servers: set the variable in the environment of `melstride serve`, then
  restart it; the daemon reads it when it starts a runner.

## Not verified yet

- Release-built files on real GPUs. Linux hardware runs so far used an earlier
  local development binary: Whisper Tiny and Parakeet matched the CPU
  transcripts. No Windows GPU result, no CPU vs Vulkan benchmark and no
  speed-up is claimed.
- The published asset names, sizes and SHA-256 values for the Vulkan runner.
- The shared-library list of the published Linux binary. A local Ubuntu 22.04
  build passed the glibc check (`MAX_GLIBC=2.35`); the Vulkan and CPU runners
  each need glibc 2.34 or older there. The published files are not checked yet.
- AMD, NVIDIA and Intel driver coverage; Intel Iris Xe is the first planned
  hardware test.
- macOS has no Vulkan runner. Alpha.3 does not change macOS behavior.

---

# Melstride v0.1.0-alpha.2 (published prerelease)

Local-first CPU transcription from the command line, Rust and a local HTTP
server. This is an alpha. Expect rough edges, and check the limits below.

## What changed

- **26 transcription variants** in the registry: the 8 Whisper and Parakeet
  entries plus **18 experimental** ones (Moonshine, Moonshine streaming,
  GigaAM, Cohere Transcribe 2, Nemotron ASR, Voxtral Realtime).
- **Only 6 of the 18 were tried on real audio**, each on one short clip on one
  Linux CPU (Intel i7-1255U): `moonshine:tiny`, `moonshine-streaming:tiny`,
  `gigaam:v4-q4`, `cohere:2.0-nano-q4`, `nemotron:3.5-0.6b-q4`,
  `voxtral-realtime:4b-q4`. The other 12 are metadata only (licence, size,
  SHA-256 and pinned commit read from public pages). No accuracy (WER) claims.
  `melstride ls` marks all 18 as experimental and they are opt-in only;
  [docs/MODELS.md](docs/MODELS.md) is the status list.
- **Native Rust streaming is experimental.** It is a Rust library API only; the
  CLI is offline (whole-file) and the HTTP server has no streaming
  transcription. On the tested CPU, the final transcript of three models
  matched the offline transcript. **Voxtral is not realtime on that CPU**
  (first partial after 5.7 s on an 11 s clip). Details and timings:
  [docs/STREAMING.md](docs/STREAMING.md).

## Downloads

All builds are CPU-only and **unsigned**. Base URL for the commands below:
`https://github.com/kevnoutsawo/melstride/releases/download/v0.1.0-alpha.2`.

| Platform | Files |
| --- | --- |
| Linux x86-64 | `melstride`, `melstride-runner-transcribe`, `melstride-runner-transcribe-x86-64-v3`, `LICENSE`, `NOTICE`, `THIRD_PARTY_NOTICES.md`, `backends.json`, `SHA256SUMS` |
| Windows x64 | `melstride-v0.1.0-alpha.2-windows-x86_64.zip` and `.zip.sha256` |
| macOS arm64 (Apple Silicon) | `melstride-v0.1.0-alpha.2-macos-arm64.tar.gz` and `.tar.gz.sha256` |

The Windows and macOS archives each contain the CLI, the transcription runner
(`melstride-runner-transcribe`), `LICENSE`, `NOTICE` and
`THIRD_PARTY_NOTICES.md`. On Linux you only need `melstride`: it downloads and
verifies the runner on first use (see below).

## Install and check: Linux x86-64

Needs glibc 2.35 or newer (the build checks that no binary requires more) and
the system C++ runtime libraries. The commands download `melstride` and the
notices, verify them, then pull a model.

```sh
base=https://github.com/kevnoutsawo/melstride/releases/download/v0.1.0-alpha.2
mkdir melstride-alpha2 && cd melstride-alpha2
for f in melstride SHA256SUMS LICENSE NOTICE THIRD_PARTY_NOTICES.md; do
  curl -fLO "$base/$f"
done
sha256sum --ignore-missing -c SHA256SUMS
chmod +x melstride
./melstride --version
./melstride pull whisper:tiny
./melstride run whisper:tiny speech.wav
./melstride backend list
```

- `--ignore-missing` skips the runner and `backends.json` lines of
  `SHA256SUMS`, which you did not download. Without it `sha256sum` reports
  them as failed.
- `--version` must print `melstride 0.1.0-alpha.2`.
- The first `pull` installs the runner. The CLI has the runner's URL, size and
  SHA-256 built in, picks the variant for your CPU (x86-64-v3 or baseline),
  verifies it and stores it under your data directory. A file that fails the
  check is not used. `backend list` shows the installed path.
- Replace `speech.wav` with your own WAV file. The transcript goes to standard
  output.
- Offline check: run the same `run` command again with the network off. Cached
  models and runners work offline.

## Rust SDK

The SDK is the [`melstride`](https://crates.io/crates/melstride) crate. Pin the
exact alpha version:

```sh
cargo add melstride@=0.1.0-alpha.2
```

See [Embedding](docs/EMBEDDING.md).

## Install and check: Windows x64

Needs the Microsoft Visual C++ Redistributable (x64). Run in PowerShell:

```powershell
$base = "https://github.com/kevnoutsawo/melstride/releases/download/v0.1.0-alpha.2"
$zip = "melstride-v0.1.0-alpha.2-windows-x86_64.zip"
Invoke-WebRequest "$base/$zip" -OutFile $zip
Invoke-WebRequest "$base/$zip.sha256" -OutFile "$zip.sha256"
$want = ((Get-Content "$zip.sha256") -split '\s+')[0]
$got = (Get-FileHash $zip -Algorithm SHA256).Hash
if ($got -ne $want) { throw "SHA-256 mismatch: $got" }   # -ne ignores case
Expand-Archive $zip -DestinationPath .
cd melstride-v0.1.0-alpha.2-windows-x86_64
.\melstride.exe --version
.\melstride.exe pull whisper:tiny
.\melstride.exe run whisper:tiny speech.wav
```

`--version` must print `melstride 0.1.0-alpha.2`. Keep `melstride.exe` and
`melstride-runner-transcribe.exe` in the same folder: the CLI finds the runner
next to itself, never through `PATH`. Windows SmartScreen may warn because the
files are not Authenticode-signed.

## Install and check: macOS arm64

Apple Silicon only. Built with a macOS 13.0 deployment target.

```sh
base=https://github.com/kevnoutsawo/melstride/releases/download/v0.1.0-alpha.2
f=melstride-v0.1.0-alpha.2-macos-arm64.tar.gz
curl -fLO "$base/$f"
curl -fLO "$base/$f.sha256"
shasum -a 256 -c "$f.sha256"
tar -xzf "$f"
cd melstride-v0.1.0-alpha.2-macos-arm64
./melstride --version
./melstride pull whisper:tiny
./melstride run whisper:tiny speech.wav
```

`shasum` must print `OK`, and `--version` must print
`melstride 0.1.0-alpha.2`. The files are not signed or notarized. If you
download in a browser, macOS may quarantine them and Gatekeeper may refuse to
run them. After the hash check passes, remove the quarantine flag from the
folder with `xattr -dr com.apple.quarantine .`, which tells Gatekeeper you
trust these files. Files fetched with `curl` normally carry no flag.

## Licences

- Melstride is [Apache-2.0](LICENSE). Every download ships `LICENSE`, `NOTICE`
  and `THIRD_PARTY_NOTICES.md` (Rust dependencies, native sources, toolchain).
  Keep them with any binary you pass on.
- Model weights are **not** in the downloads and are licensed separately; see
  `melstride ls` and the [manifest](crates/melstride-models/manifest.toml).
  Whisper, Moonshine and GigaAM are MIT; Cohere Transcribe 2 and Voxtral
  Realtime are Apache-2.0; Nemotron ASR is OpenMDW-1.1; Parakeet TDT 0.6B v3 is
  CC-BY-4.0 and needs attribution.
- The runners omit the Kestrel-derived Parakeet long-form segmenter, whose
  redistribution terms are unconfirmed. Parakeet models with an integrated VAD
  head therefore reject input longer than one segment with an input-length
  error; split long recordings first. See [docs/LICENSING.md](docs/LICENSING.md).

## Unsigned builds

Nothing here is code-signed (no Authenticode, no Apple Developer ID or
notarization, no detached signature). The SHA-256 files catch a damaged or
altered download only if you trust where you fetched them: they are published
next to the files, so they prove integrity and not who built them. The Linux
CLI also pins the runner hashes inside the `melstride` binary, so verify that
binary first.

## Known limits

- Windows x64 and macOS arm64: this source builds there. The experimental
  models were not tried on those systems, and nothing is claimed about GPUs.
- The 12 untried experimental entries may not work. Unmeasured `min_tier`,
  accuracy and speed values are estimates.
- No HTTP or CLI streaming transcription. Streaming sessions need a runner that
  reports streaming support; otherwise a session buffers audio and returns only
  final text with no partials.
- Alpha: interfaces may change between versions. Upgrade the crate, CLI and
  runner together; they must share a protocol version.

More: [README](README.md), [Quickstart](docs/QUICKSTART.md),
[Models](docs/MODELS.md), [Streaming](docs/STREAMING.md),
[Embedding](docs/EMBEDDING.md).
