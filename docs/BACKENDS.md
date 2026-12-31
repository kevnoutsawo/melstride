# Optional inference backends

Build the engine with `cargo build --locked --release`. The default build
produces the Rust library and CLI without compiling inference runners.
Use `melstride backend list` to see runner paths and executable sizes. A
file listing confirms presence only. Model weights are separate.

| CLI request | Runner | Additional files |
| --- | --- | --- |
| `pull whisper:tiny`, `pull parakeet:0.6b-v3`, `run` | transcribe | Model weights |
| `pull` for a GGUF chat model | llama | Model weights |
| `vad` | onnx | Silero graph and ONNX Runtime library |
| `pull`, `run`, `serve` with `MELSTRIDE_VULKAN_DEVICE` set (alpha.3 candidate) | transcribe-vulkan | Model weights, a Vulkan driver and a hardware GPU; install it first with `backend install transcribe-vulkan` |

## Choose how to supply runners

For source builds, build only the runners you want alongside the engine.
The following commands are independent.

```sh
cargo build --locked --release -p melstride-runner-transcribe
cargo build --locked --release -p melstride-runner-llama --features llama-cpp
cargo build --locked --release -p melstride-runner-onnx --features onnx
```

The CLI reads package locations, sizes and SHA-256 digests compiled into the
engine from [backends.json](../crates/melstride/backends.json). The released
Linux CLI embeds a catalog pointing at its own release's runner files, so
`melstride backend install transcribe` downloads and verifies the runner on
demand. The Windows and macOS archives have no managed install: they ship the
runner beside the CLI. The alpha.3 candidate adds a managed
`transcribe-vulkan` install on Windows too (see
[Vulkan GPU runner](#vulkan-gpu-runner-alpha3-candidate)). The checked-in
`backends.json` is an empty list (`[]`): the release scripts generate the real
catalog (`scripts/stage_release.sh` on Linux, `scripts/native_package.py
--with-vulkan` on Windows) with the size and SHA-256 of the exact files to be
uploaded, and embed it only in the CLI they build. A plain source build embeds
`[]`, so source builds use the build commands above or a local catalog.

To override the embedded list, set `MELSTRIDE_BACKEND_CATALOG` to the absolute path
of a trusted local JSON file. Treat this file as executable code. It authorizes
which native binaries the CLI may install. The SHA-256 values protect against
damaged or substituted downloads only when the catalog itself is trusted.
The CLI never downloads a replacement catalog.

The file contains one JSON catalog object or an array of them. The CLI uses
the entry matching its engine version, OS and architecture. An empty
`MELSTRIDE_BACKEND_CATALOG` is treated as unset.

### Example for Linux x86-64

This example uses a transcription runner you built or obtained from a trusted
source. Run it in the directory containing that runner.

```sh
export MELSTRIDE_BACKEND_CATALOG="$PWD/backends.json"
python3 - <<'PY'
from pathlib import Path
import hashlib, json, os, subprocess

# "melstride X.Y.Z" -> "X.Y.Z"; the catalog must match the CLI's version.
engine = subprocess.check_output(["melstride", "--version"], text=True).split()[1]
runner = Path("melstride-runner-transcribe").resolve()
package = {
    "source": str(runner),
    "bytes": runner.stat().st_size,
    "sha256": hashlib.sha256(runner.read_bytes()).hexdigest(),
}
catalog = {"engine": engine, "os": "linux", "arch": "x86_64",
           "runners": {"transcribe": package}}
Path(os.environ["MELSTRIDE_BACKEND_CATALOG"]).write_text(json.dumps(catalog))
PY
melstride backend install transcribe
melstride backend list
```

Use the engine version, OS and architecture from `melstride backend list`.
Each package source must be an absolute file path or an HTTPS URL. Downloads
follow at most five redirects, HTTPS only. Size and SHA-256 are always
required. Supply the raw binary, up to 1 GiB. The optional keys
`llama` and `onnx` use the same format. For managed [voice detection](VAD.md),
also specify `onnxruntime` with the native runtime library or use
`--runtime PATH` to supply your own. To prepare managed voice detection for
offline use, install the runner and runtime separately:

```sh
melstride backend install onnx
melstride backend install onnxruntime
```

With the catalog enabled, CLI `pull`, `run` and `vad` install a missing
runner before use. `run` validates the model and required files before
installing anything. To provision ahead of time use `backend install NAME`.
Installs use a per-file lock, verify size and digest, then rename into place.
A different existing managed executable is preserved. Cached files work
without the catalog or network. Each file activates independently.

`pull` downloads only model weights when no catalog matches, the matching
catalog lacks the needed runner, or `runner_dir` is configured. HTTP requests and
Rust library calls never install executables. For a daemon on another machine,
provision runners on that machine before sending inference requests.

## Vulkan GPU runner (alpha.3 candidate)

**Status:** `v0.1.0-alpha.3` candidate, not published. The published
`v0.1.0-alpha.2` and the `melstride =0.1.0-alpha.2` crate have no GPU runner
and ignore `MELSTRIDE_VULKAN_DEVICE`. The code is in this checkout. Not yet
done: the published release files with their size and SHA-256 values, and
release-build tests on physical GPUs (see
[Verified so far](#verified-so-far) and
[RELEASE_NOTES.md](../RELEASE_NOTES.md#not-verified-yet)). The alpha.3
commands below need the published release.

| | |
| --- | --- |
| Binary | `melstride-runner-transcribe-vulkan` (`.exe` on Windows), a separate file from the CPU runner |
| Platforms | Linux x86-64 and Windows x64, baseline portable x86-64 code (no host tuning). macOS: none; any Vulkan request fails there |
| Catalog key | `transcribe-vulkan`, same pinned size and SHA-256 over HTTPS format and platform matching as `transcribe` |
| Install | `melstride backend install transcribe-vulkan`, explicit. `backend install transcribe` never fetches it |
| Select | `MELSTRIDE_VULKAN_DEVICE=<index>` picks this binary and no other for `pull`, `run`, `serve` and the SDK |
| Default | variable unset or empty: the CPU runner, exactly as in alpha.2 |

How selection works (`crates/melstride/src/runner.rs`, `[daemon] runner_backend`):

- `auto` (the default): variable unset or empty selects CPU; a numeric index
  selects the Vulkan binary and never CPU.
- `cpu`: always the CPU runner, even with the variable set.
- `vulkan`: always the Vulkan binary (device from the variable, else the
  runner's default selection).
- A non-numeric or out-of-range value fails with an error naming the variable.
- With the variable set, `pull` provisions the Vulkan runner instead of the CPU
  runner when it is missing and the catalog lists it; with it unset, `pull`
  behaves as in alpha.2 and never touches the GPU runner.
- If `[daemon] runner_dir` is set, runners come only from that directory: copy
  `melstride-runner-transcribe-vulkan` there; `backend install` refuses.
- `backend list` shows `transcribe-vulkan` on Linux and Windows.

The runner (`crates/melstride-runner-transcribe`, built with `--features
vulkan`) never falls back to CPU once Vulkan is requested. It fails with a
message naming the cause:

- Binary not installed: the error says to run
  `melstride backend install transcribe-vulkan`.
- Missing Vulkan loader or driver (`libvulkan.so.1`, `vulkan-1.dll`).
- No hardware Vulkan device, or an index out of range (the error lists the
  devices found).
- A software renderer such as `llvmpipe` (rejected as not a GPU).
- Too little free VRAM (needs 1.2 times the model size).
- No package for this platform in the catalog: unset the variable to use CPU.

The CLI and SDK forward `MELSTRIDE_VULKAN_DEVICE`, `VK_ICD_FILENAMES` and
`VK_DRIVER_FILES` to the Vulkan runner only (the CPU runner does not get
them). Other `MELSTRIDE_*` variables such as API keys stay stripped.

### What you provide

Melstride installs no system Vulkan packages and the runner bundles no Vulkan
files. The driver is yours:

- **Linux:** your GPU vendor's Vulkan driver (Mesa for Intel and AMD, the
  vendor driver for NVIDIA) and the Vulkan loader (`libvulkan.so.1`, package
  `libvulkan1`). The Vulkan SDK is not needed.
- **Windows:** a current GPU driver from the vendor; it supplies `vulkan-1.dll`.
  The Vulkan SDK is only needed to build the runner, never to run it. The
  runner needs the same Microsoft Visual C++ Redistributable (x64) as the CPU
  runner; without it Windows stops the start with a missing-DLL error (see
  [RELEASE_NOTES.md](../RELEASE_NOTES.md)).

### Release files and catalog

The catalog is generated by the release scripts, not checked in. The files and
checks, as built for the candidate:

- Linux x86-64: `scripts/build_vulkan.sh` builds the runner (baseline CPU
  flags, Kestrel segmenter excluded) and `--verify` checks it;
  `scripts/stage_release.sh` verifies it with `MAX_GLIBC=2.35`, writes the
  catalog with `transcribe`, `transcribe-x86-64-v3` and `transcribe-vulkan`
  entries and embeds it in the CLI. On Ubuntu 22.04, the local Vulkan and CPU
  runners each require glibc 2.34 or older, within the 2.35 ceiling.
  `scripts/setup_vulkan_toolchain_jammy.sh` prepares the build toolchain
  without root.
- Windows x64: `python scripts/native_package.py --with-vulkan` (on a Windows
  build host with the pinned LunarG SDK) builds the runner, audits its
  imports, writes `melstride-runner-transcribe-vulkan.exe`, its `.sha256` and
  `backends-windows-x86_64.json`, and embeds that catalog in `melstride.exe`.
  The `.zip` keeps its alpha.2 contents (CLI, CPU runner, notices); the Vulkan
  runner is a separate download, installed on request.
- Both catalogs use HTTPS URLs to the release's own files, with the length and
  SHA-256 of the exact uploaded bytes.

### Install and run

Linux (the CLI installs the CPU runner on demand, so the Vulkan runner is the
only extra step):

```sh
melstride backend install transcribe-vulkan
melstride backend list
MELSTRIDE_VULKAN_DEVICE=0 melstride pull whisper:tiny
MELSTRIDE_VULKAN_DEVICE=0 melstride run whisper:tiny speech.wav
MELSTRIDE_VULKAN_DEVICE=0 melstride serve
```

Windows PowerShell. The archive already contains `melstride-runner-transcribe.exe`
(CPU), which stays the default:

```powershell
.\melstride.exe backend install transcribe-vulkan
.\melstride.exe backend list
$env:MELSTRIDE_VULKAN_DEVICE = "0"
.\melstride.exe run whisper:tiny speech.wav
Remove-Item Env:MELSTRIDE_VULKAN_DEVICE    # back to CPU
```

Which index is your GPU depends on the Vulkan device order. A wrong index, or
a machine with only a software renderer, fails with an error that lists the
devices found. The daemon passes its own environment to the runners it starts:
set the variable in the environment of `melstride serve`, not per request.

### Local testing without a release

Stage a build with `scripts/build_vulkan.sh OUT_DIR` (Linux x86-64). It
writes the file as `melstride-runner-transcribe`, the same name as the CPU
runner, so rename it to `melstride-runner-transcribe-vulkan` before use.
Then point `MELSTRIDE_BACKEND_CATALOG` at a trusted local catalog that lists
it under `transcribe-vulkan` (`scripts/catalog.py RUNNER_DIR --base-url
HTTPS_URL` prints one; it uploads nothing), or copy the renamed binary into
`[daemon] runner_dir`. Treat the catalog as executable code. Direct run:
`MELSTRIDE_VULKAN_DEVICE=0 melstride-runner-transcribe --model MODEL --backend vulkan`
(needs a `--features vulkan` build).

### Verified so far

- Linux x86-64: Whisper Tiny and Parakeet transcripts matched between CPU and
  an earlier local alpha.3 development Vulkan binary on physical hardware.
  Release-built files, other models, other GPUs and speed are not measured.
- Windows: nothing is claimed. No Windows GPU run has been made.

## Locations and memory

An explicit `[daemon] runner_dir` overrides managed lookup for transcription
and chat. While it is set, `backend install transcribe` and
`backend install llama` return an error.
Otherwise Melstride checks its platform data directory under
`melstride/runners/<engine>/<os>-<arch>/`, then the executable directory.
Runner discovery never searches PATH.

Both profiles start with transcription preload off. Set `preload = true`
under `[daemon]` to warm the preferred model at startup. After use, the
daemon keeps models warm for five minutes by default. Set `keep_alive = "0"`
to release them after each request. Embedded Rust callers control lifetime
by dropping their session handles.

## Stage Linux runners

On a GNU/Linux x86-64 build host with Bash, jq, Python 3.10+, readelf, ldd and the
native build dependencies, choose one or more runners. Each gets its own
release build with the required inference feature enabled. Use a new output
directory each time. No step publishes files.

```sh
bash scripts/package_transcribe.sh ./runners
python3 scripts/catalog.py ./runners --transcribe-v3 > local-catalog.json
export MELSTRIDE_BACKEND_CATALOG="$PWD/local-catalog.json"
```

For the alpha transcription binaries use the wrapper above with CMake 3.19+
and GNU binutils. The wrapper excludes the Kestrel-derived segmenter from
both variants and rejects unverified binaries. The generic packaging script
and plain Cargo builds do not exclude it. Do not redistribute those builds.
For Parakeet checkpoints with an integrated VAD head, inputs beyond one
segment return an input-length error. Split longer recordings beforehand.

The generated array pins each file by size and SHA-256 for the current
workspace version. Local paths only work on machines with those files.
The ONNX library and model weights are separate. Supply a local runtime
with `--runtime` or add a reviewed `onnxruntime` entry.

Check first use with a local copy of Whisper Tiny weights and a speech clip.
The test copies the engine away from any sibling runners, uses temporary
data directories, then removes its catalog and source packages and compares
the second transcript and installed file with the first.

```sh
python3 scripts/smoke.py /path/to/melstride ./runners /path/to/ggml-tiny.bin speech.wav
```

For release preparation, pass `--base-url` with the trusted HTTPS directory
containing those exact binaries. Review the output before adding it to
`crates/melstride/backends.json`. Never commit local paths. Validate native
dependencies, CPU instructions and licenses on your target before shipping.
A successful ldd check only establishes library availability on the build host.

The default Linux staging command targets x86-64-v3. Label that package with
`--transcribe-v3` so incompatible hosts skip it. For a generic runner, build
with `TRANSCRIBE_CPU=baseline` and omit the flag. To offer both, put the
generic file under `melstride-runner-transcribe` and the optimized one under
`melstride-runner-transcribe-x86-64-v3` in the same directory. Run the
generator without the flag. The candidate workflow follows this layout.

The CLI selects one compatible entry at install time. It tries
`transcribe-x86-64-v4`, then `transcribe-x86-64-v3`, then `transcribe`.
Only trusted catalogs can supply a v4 build. The candidate workflow rejects
AVX-512. A cached executable remains in use offline. Reprovision when moving a
data directory to a different CPU. For a mixed directory on a v3 machine,
pass `--expected transcribe-x86-64-v3` to the smoke test.

Set `MAX_GLIBC=2.35` when staging to reject binaries requiring a newer glibc.
The [candidate workflow](../.github/workflows/packages.yml) builds on Ubuntu
22.04 and checks startup. This checks direct glibc requirements only. Verify
other libraries such as libstdc++ and libgomp on the intended host too.

The workflow stores review artifacts for 14 days in GitHub Actions. Its
catalog uses proposed release URLs. It does not create those releases or
modify the embedded catalog. Verify each URL and digest before embedding.
