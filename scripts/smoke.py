#!/usr/bin/env python3
"""Smoke-test a packaged Melstride CLI: install on first run, then run offline.

With --vulkan it also checks the opt-in GPU runner: `backend install
transcribe-vulkan` from the catalog, then an offline run that must fail clearly
when no Vulkan hardware is visible (and succeed on a real GPU with
--vulkan-hardware INDEX). The CPU flow never installs the GPU runner.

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
VULKAN_RUNNER = "melstride-runner-transcribe-vulkan"
VULKAN_DEVICE_ENV = "MELSTRIDE_VULKAN_DEVICE"
# A driver manifest that does not exist leaves the Vulkan loader with no hardware.
NO_VULKAN_DRIVER = "/nonexistent/melstride-no-vulkan.json"
MODEL = "whisper:tiny"
MODEL_FILE = "melstride/models/whisper-tiny/ggml-tiny.bin"
TIMEOUT_SECONDS = 300
# Discourage network access for clients that honor proxy settings.
DEAD_PROXY = "http://127.0.0.1:9"


def check(condition, message):
    if not condition:
        raise SystemExit(f"smoke: {message}")


def run_process(label, args, env, cwd):
    """Run a command in its own process group; return (exit code, stdout, stderr)."""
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
    return process.returncode, stdout, stderr


def call(label, args, env, cwd):
    """Run a command that must succeed and return its stdout."""
    code, stdout, stderr = run_process(label, args, env, cwd)
    # Never include stdout here: it may hold a transcript.
    check(code == 0, f"{label} exited with {code}: {stderr[-600:].strip()}")
    return stdout


def installed_files(runners):
    # Zero-byte files are install locks, not runners.
    return [p for p in runners.rglob("*") if p.is_file() and p.stat().st_size]


def fingerprint(path):
    stat = path.stat()
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return digest, stat.st_ino, stat.st_mtime_ns, stat.st_mode


def prepare(engine, package_dir, weights, wav, root):
    """Lay out an isolated CLI, package directory, model and clean environment."""
    data = root / "data"
    packages = root / "packages"
    model = data / MODEL_FILE
    # The engine gets its own directory so it cannot discover sibling runners.
    cli = root / "bin" / "melstride"
    audio = root / "input.wav"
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

    # Built from scratch so host MELSTRIDE_*, XDG_*, VK_* and loader settings cannot leak in.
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
    catalog = root / "catalog.json"
    catalog.write_text(
        call("catalog.py", [sys.executable, str(generator), str(packages)], env, root),
        encoding="utf-8",
    )
    return cli, packages, audio, catalog, env, data / "melstride" / "runners"


def smoke(engine, package_dir, weights, wav, root, expected):
    cli, packages, audio, catalog, env, runners = prepare(engine, package_dir, weights, wav, root)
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
    print("ok: first run installed only the transcribe runner (no GPU runner)")

    # Without the catalog or package, only the installed runner can serve this run.
    catalog.unlink()
    shutil.rmtree(packages)
    second = call("offline run", run, env, root).strip()
    check(second == first, "offline transcription differs from the first run")
    check(installed_files(runners) == installed, "offline run changed the installed files")
    check(fingerprint(installed[0]) == before, "offline run modified the installed runner")
    print("ok: offline run matched and left the runner unchanged")


def smoke_vulkan(engine, package_dir, weights, wav, root, hardware):
    """Install the opt-in GPU runner, then check offline selection and failure."""
    cli, packages, audio, catalog, env, runners = prepare(engine, package_dir, weights, wav, root)
    package = packages / VULKAN_RUNNER
    check(package.is_file(), f"no {VULKAN_RUNNER} package in {package_dir}")
    check(not installed_files(runners), "runner present before install")

    call(
        "backend install",
        [str(cli), "backend", "install", "transcribe-vulkan"],
        {**env, "MELSTRIDE_BACKEND_CATALOG": str(catalog)},
        root,
    )
    installed = installed_files(runners)
    names = sorted(str(p.relative_to(runners)) for p in installed)
    check(
        len(installed) == 1
        and installed[0].name == VULKAN_RUNNER
        and installed[0].parent.name == "linux-x86_64",
        f"expected only {VULKAN_RUNNER} to be installed, found {names}",
    )
    before = fingerprint(installed[0])
    check(before[0] == fingerprint(package)[0], "installed GPU runner differs from the package")
    print("ok: backend install transcribe-vulkan installed only the GPU runner")

    # Offline from here: no catalog and no package, so nothing can be downloaded or
    # fall back to another runner.
    catalog.unlink()
    shutil.rmtree(packages)
    run = [str(cli), "run", MODEL, str(audio)]

    # No hardware: the loader sees no driver, so the run must fail and say why.
    blind = {
        **env,
        VULKAN_DEVICE_ENV: "0",
        "VK_DRIVER_FILES": NO_VULKAN_DRIVER,
        "VK_ICD_FILENAMES": NO_VULKAN_DRIVER,
    }
    code, stdout, stderr = run_process("no-hardware run", run, blind, root)
    check(code != 0, "run without Vulkan hardware must fail, not fall back to CPU")
    check(not stdout.strip(), "run without Vulkan hardware printed output")
    check("vulkan" in stderr.lower(), f"error does not mention Vulkan: {stderr[-600:].strip()}")
    check(installed_files(runners) == installed, "failed run changed the installed files")
    check(fingerprint(installed[0]) == before, "failed run modified the GPU runner")
    print("ok: no Vulkan hardware fails clearly, with no CPU fallback")

    # An invalid device index never reaches a runner.
    code, stdout, stderr = run_process("bad index run", run, {**env, VULKAN_DEVICE_ENV: "gpu0"}, root)
    check(code != 0 and not stdout.strip(), "invalid MELSTRIDE_VULKAN_DEVICE must fail")
    check(VULKAN_DEVICE_ENV in stderr, f"error does not name {VULKAN_DEVICE_ENV}: {stderr[-300:].strip()}")
    print("ok: invalid device index rejected")

    # Unset: the default stays CPU. Only the GPU runner is installed, so a CPU run
    # cannot succeed offline, and it must not use the GPU runner.
    code, stdout, _ = run_process("default run", run, env, root)
    check(code != 0 and not stdout.strip(), "default run used the GPU runner or a hidden CPU runner")
    check(installed_files(runners) == installed, "default run changed the installed files")
    print("ok: unset MELSTRIDE_VULKAN_DEVICE never selects the GPU runner")

    if hardware is not None:
        gpu = call("hardware run", run, {**env, VULKAN_DEVICE_ENV: str(hardware)}, root).strip()
        check(gpu, "hardware run produced an empty transcription")
        print(f"ok: Vulkan device {hardware} transcribed on hardware")


def main():
    parser = argparse.ArgumentParser(description="Smoke-test a packaged Melstride CLI.")
    parser.add_argument("engine", type=Path, help="melstride executable")
    parser.add_argument("package_dir", type=Path, help=f"directory containing {RUNNER}")
    parser.add_argument("weights", type=Path, help=f"local {MODEL} weights (ggml-tiny.bin)")
    parser.add_argument("wav", type=Path, help="WAV file containing speech")
    parser.add_argument("--expected", default="transcribe",
                        choices=[n for n in RUNNERS if n.startswith("transcribe") and n != "transcribe-vulkan"],
                        help="expected installed CPU transcription variant")
    parser.add_argument("--vulkan", action="store_true",
                        help=f"also smoke-test the opt-in {VULKAN_RUNNER} package in PACKAGE_DIR")
    parser.add_argument("--vulkan-hardware", type=int, metavar="INDEX",
                        help="with --vulkan, also transcribe on this real Vulkan device")
    args = parser.parse_args()
    if args.vulkan_hardware is not None and not args.vulkan:
        parser.error("--vulkan-hardware needs --vulkan")

    check(
        sys.platform == "linux" and platform.machine() == "x86_64",
        "requires Linux x86_64",
    )
    needed = [args.engine, args.package_dir / f"melstride-runner-{args.expected}", args.weights, args.wav]
    if args.vulkan:
        needed.append(args.package_dir / VULKAN_RUNNER)
    for path in needed:
        check(path.is_file(), f"not a file: {path}")

    # Each flow gets a fresh root, so the GPU install cannot help the CPU run or the reverse.
    with tempfile.TemporaryDirectory(prefix="melstride-smoke-") as tmp:
        smoke(args.engine, args.package_dir, args.weights, args.wav, Path(tmp).resolve(), args.expected)
    if args.vulkan:
        with tempfile.TemporaryDirectory(prefix="melstride-smoke-vk-") as tmp:
            smoke_vulkan(args.engine, args.package_dir, args.weights, args.wav,
                         Path(tmp).resolve(), args.vulkan_hardware)


if __name__ == "__main__":
    main()
