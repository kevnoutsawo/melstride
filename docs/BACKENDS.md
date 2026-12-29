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
runner beside the CLI. A source build embeds whatever its checkout's
`backends.json` holds, so source builds use the build commands above or a local
catalog.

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
