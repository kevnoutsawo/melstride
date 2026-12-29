#!/usr/bin/env python3
"""Smoke-test a native alpha archive: python scripts/native_smoke.py ARCHIVE

Checks the sibling .sha256, extracts into a fresh directory, checks the shipped
files, checks --version against RELEASE_TAG when set, pulls whisper:tiny and runs
the public jfk.wav sample twice. Needs network
for the pull and the sample. Transcripts are compared, never printed.
"""

import hashlib
import os
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
import zipfile
from pathlib import Path

WAV_URL = "https://raw.githubusercontent.com/ggml-org/whisper.cpp/master/samples/jfk.wav"
WAV_SHA256 = "59dfb9a4acb36fe2a2affc14bacbee2920ff435cb13cc314a08c13f66ba7860e"
MODEL = "whisper:tiny"
EXTRAS = ("LICENSE", "NOTICE", "THIRD_PARTY_NOTICES.md")
TIMEOUT = 600


def die(message):
    sys.exit(f"native_smoke: {message}")


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def extract(archive, out):
    if archive.name.endswith(".zip"):
        with zipfile.ZipFile(archive) as z:
            for name in z.namelist():
                if Path(name).is_absolute() or ".." in Path(name).parts:
                    die(f"unsafe path in archive: {name}")
            z.extractall(out)
    else:
        with tarfile.open(archive) as t:
            t.extractall(out, filter="data")  # rejects absolute paths, links, traversal


def call(label, args, env, cwd):
    done = subprocess.run(args, cwd=cwd, env=env, stdin=subprocess.DEVNULL, capture_output=True,
                          text=True, encoding="utf-8", errors="replace", timeout=TIMEOUT)
    if done.returncode:  # never echo stdout: it may hold a transcript
        die(f"{label} exited {done.returncode}: {done.stderr[-600:].strip()}")
    return done.stdout.strip()


def main():
    if len(sys.argv) != 2:
        die("usage: native_smoke.py ARCHIVE")
    archive = Path(sys.argv[1]).resolve()
    if not archive.is_file():
        die(f"not a file: {archive}")

    sidecar = archive.with_name(archive.name + ".sha256")
    if not sidecar.is_file():
        die(f"missing checksum file {sidecar.name}")
    want = sidecar.read_text(encoding="utf-8").split()[0].lower()
    got = sha256(archive.read_bytes())
    if got != want:
        die(f"sha256 mismatch: {got} != {want}")
    print("ok: archive checksum")

    with tempfile.TemporaryDirectory(prefix="melstride-native-") as tmp:
        tmp = Path(tmp).resolve()
        out = tmp / "extract"
        out.mkdir()
        extract(archive, out)
        roots = list(out.iterdir())
        if len(roots) != 1 or not roots[0].is_dir():
            die(f"expected one top-level directory, found {[p.name for p in roots]}")
        pkg = roots[0]
        exe = ".exe" if sys.platform == "win32" else ""
        cli = pkg / f"melstride{exe}"
        runner = pkg / f"melstride-runner-transcribe{exe}"
        expected = sorted([cli.name, runner.name, *EXTRAS])
        if sorted(p.name for p in pkg.iterdir()) != expected:
            die(f"unexpected contents: {sorted(p.name for p in pkg.iterdir())}")
        for p in (cli, runner, *(pkg / n for n in EXTRAS)):
            if not p.is_file() or not p.stat().st_size:
                die(f"missing or empty: {p.name}")
        print("ok: fresh extract has binaries and notices")

        wav = tmp / "jfk.wav"
        with urllib.request.urlopen(WAV_URL, timeout=60) as r:
            data = r.read()
        if sha256(data) != WAV_SHA256:
            die("jfk.wav sha256 mismatch")
        wav.write_bytes(data)

        # Clean home and data dirs. Windows ignores these (known-folder APIs), but the runner is ephemeral.
        env = {k: v for k, v in os.environ.items() if not k.upper().startswith("MELSTRIDE_")}
        for name in ("home", "config", "data", "cache", "state"):
            (tmp / name).mkdir()
        env.update(HOME=str(tmp / "home"), XDG_CONFIG_HOME=str(tmp / "config"),
                   XDG_DATA_HOME=str(tmp / "data"), XDG_CACHE_HOME=str(tmp / "cache"),
                   XDG_STATE_HOME=str(tmp / "state"))

        reported = call("--version", [str(cli), "--version"], env, tmp)
        tag = os.environ.get("RELEASE_TAG")  # set by CI; catches a stale or wrong archive
        if tag and reported != f"melstride {tag.removeprefix('v')}":
            die(f"--version reported {reported!r}, expected release {tag}")
        call(f"pull {MODEL}", [str(cli), "pull", MODEL], env, tmp)
        first = call("first run", [str(cli), "run", MODEL, str(wav)], env, tmp)
        second = call("second run", [str(cli), "run", MODEL, str(wav)], env, tmp)
        if not first or "country" not in first.lower():
            die("first run transcript is empty or lacks the expected speech")
        if second != first:
            die("second run differs from the first")
        print("ok: pull and two matching runs")


if __name__ == "__main__":
    main()
