#!/usr/bin/env python3
"""Smoke-test a packaged Melstride CLI: install on first run, then run offline.

Everything runs on copies inside a temporary directory. Transcripts are compared
but never printed.
"""

import argparse
import hashlib
import os
import platform
import shutil
import signal
import subprocess
import sys
import tempfile
from pathlib import Path

from catalog import RUNNERS

RUNNER = "melstride-runner-transcribe"
MODEL = "whisper:tiny"
MODEL_FILE = "melstride/models/whisper-tiny/ggml-tiny.bin"
TIMEOUT_SECONDS = 300
# Discourage network access for clients that honor proxy settings.
DEAD_PROXY = "http://127.0.0.1:9"


def check(condition, message):
    if not condition:
        raise SystemExit(f"smoke: {message}")


def call(label, args, env, cwd):
    """Run a command in its own process group and return its stdout."""
    with subprocess.Popen(
        args,
        cwd=cwd,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        encoding="utf-8",
        errors="replace",
        start_new_session=True,
    ) as process:
        try:
            stdout, stderr = process.communicate(timeout=TIMEOUT_SECONDS)
        except subprocess.TimeoutExpired:
            # Also stops runner children that outlive the CLI.
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            raise SystemExit(f"smoke: {label} timed out after {TIMEOUT_SECONDS}s") from None
    # Never include stdout here: it may hold a transcript.
    check(
        process.returncode == 0,
        f"{label} exited with {process.returncode}: {stderr[-600:].strip()}",
    )
    return stdout


def installed_files(runners):
    # Zero-byte files are install locks, not runners.
    return [p for p in runners.rglob("*") if p.is_file() and p.stat().st_size]


def fingerprint(path):
    stat = path.stat()
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return digest, stat.st_ino, stat.st_mtime_ns, stat.st_mode


def smoke(engine, package_dir, weights, wav, root, expected):
    data = root / "data"
    packages = root / "packages"
    model = data / MODEL_FILE
    # The engine gets its own directory so it cannot discover sibling runners.
    cli = root / "bin" / "melstride"
    audio = root / "input.wav"
    catalog = root / "catalog.json"
    for directory in (cli.parent, packages, model.parent):
        directory.mkdir(parents=True)
    for name in ("home", "config", "cache", "state", "runtime", "tmp"):
        (root / name).mkdir(mode=0o700)

    shutil.copy2(engine, cli)
    for name in RUNNERS:
        source = package_dir / f"melstride-runner-{name}"
        if source.exists():
            check(not source.is_symlink() and source.is_file(), f"invalid runner: {source}")
            shutil.copy2(source, packages / source.name)
    shutil.copyfile(weights, model)
    shutil.copyfile(wav, audio)

    # Built from scratch so host MELSTRIDE_*, XDG_* and loader settings cannot leak in.
    env = {
        "PATH": "/usr/bin:/bin",
        "LANG": "C.UTF-8",
        "HOME": str(root / "home"),
        "TMPDIR": str(root / "tmp"),
        "XDG_DATA_HOME": str(data),
        "XDG_CONFIG_HOME": str(root / "config"),
        "XDG_CACHE_HOME": str(root / "cache"),
        "XDG_STATE_HOME": str(root / "state"),
        "XDG_RUNTIME_DIR": str(root / "runtime"),
        "NO_PROXY": "127.0.0.1,localhost",
        "no_proxy": "127.0.0.1,localhost",
    }
    for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
        env[name] = env[name.lower()] = DEAD_PROXY

    generator = Path(__file__).resolve().with_name("catalog.py")
    catalog.write_text(
        call("catalog.py", [sys.executable, str(generator), str(packages)], env, root),
        encoding="utf-8",
    )

    runners = data / "melstride" / "runners"
    check(not installed_files(runners), "runner present before first run")
    run = [str(cli), "run", MODEL, str(audio)]

    first = call(
        "first run", run, {**env, "MELSTRIDE_BACKEND_CATALOG": str(catalog)}, root
    ).strip()
    check(first, "first run produced an empty transcription")

    installed = installed_files(runners)
    names = sorted(str(p.relative_to(runners)) for p in installed)
    check(
        len(installed) == 1
        and installed[0].name == RUNNER
        and installed[0].parent.name == "linux-x86_64",
        f"expected only {RUNNER} to be installed, found {names}",
    )
    before = fingerprint(installed[0])
    check(
        before[0] == fingerprint(packages / f"melstride-runner-{expected}")[0],
        "installed runner differs from the package",
    )
    print("ok: first run installed only the transcribe runner")

    # Without the catalog or package, only the installed runner can serve this run.
    catalog.unlink()
    shutil.rmtree(packages)
    second = call("offline run", run, env, root).strip()
    check(second == first, "offline transcription differs from the first run")
    check(installed_files(runners) == installed, "offline run changed the installed files")
    check(fingerprint(installed[0]) == before, "offline run modified the installed runner")
    print("ok: offline run matched and left the runner unchanged")


def main():
    parser = argparse.ArgumentParser(description="Smoke-test a packaged Melstride CLI.")
    parser.add_argument("engine", type=Path, help="melstride executable")
    parser.add_argument("package_dir", type=Path, help=f"directory containing {RUNNER}")
    parser.add_argument("weights", type=Path, help=f"local {MODEL} weights (ggml-tiny.bin)")
    parser.add_argument("wav", type=Path, help="WAV file containing speech")
    parser.add_argument("--expected", default="transcribe",
                        choices=[name for name in RUNNERS if name.startswith("transcribe")],
                        help="expected installed transcription variant")
    args = parser.parse_args()

    check(
        sys.platform == "linux" and platform.machine() == "x86_64",
        "requires Linux x86_64",
    )
    for path in (args.engine, args.package_dir / f"melstride-runner-{args.expected}", args.weights, args.wav):
        check(path.is_file(), f"not a file: {path}")

    with tempfile.TemporaryDirectory(prefix="melstride-smoke-") as tmp:
        smoke(args.engine, args.package_dir, args.weights, args.wav, Path(tmp).resolve(), args.expected)


if __name__ == "__main__":
    main()
