#!/usr/bin/env python3
"""Smoke-test a native alpha archive: python scripts/native_smoke.py ARCHIVE

Checks the sibling .sha256, extracts into a fresh directory, checks the shipped
files (and PE32+ imports + Kestrel exclusion on Windows), checks --version
against RELEASE_TAG when set, pulls whisper:tiny and runs the public jfk.wav
sample twice. Needs network for the pull and the sample. Transcripts are
compared, never printed.

With --vulkan-runner PATH (Windows), additionally verifies:
  - standalone Vulkan runner .sha256, PE32+ imports (links vulkan-1.dll, no SDK DLLs),
    and Kestrel exclusion;
  - CPU isolation (CPU pull/run never downloads or installs transcribe-vulkan);
  - optional --expected-catalog bytes embedded in melstride.exe;
  - fresh install of `melstride backend install transcribe-vulkan` (via embedded
    HTTPS catalog with --use-embedded-catalog, or local catalog during build CI)
    and offline reuse;
  - clear no-hardware / missing-driver failure with MELSTRIDE_VULKAN_DEVICE=0
    (refusing silent CPU or software-Vulkan fallback) and invalid device index;
  - CPU default continues working unchanged when MELSTRIDE_VULKAN_DEVICE is unset.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
import zipfile
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import native_windows_vulkan as winvk  # noqa: E402

WAV_URL = "https://raw.githubusercontent.com/ggml-org/whisper.cpp/master/samples/jfk.wav"
WAV_SHA256 = "59dfb9a4acb36fe2a2affc14bacbee2920ff435cb13cc314a08c13f66ba7860e"
MODEL = "whisper:tiny"
EXTRAS = ("LICENSE", "NOTICE", "THIRD_PARTY_NOTICES.md")
LONGFORM_OMITTED = b"parakeet: long-form segmentation is omitted from this build"
LONGFORM_ORIGINAL = b"parakeet long-form: %d scan blocks"
TIMEOUT = 600
VULKAN_SDK_ROOT_ENV = (
    "VULKAN_SDK",
    "VK_SDK_PATH",
    "VULKAN_SDK_ROOT",
)
VULKAN_STRIP_ENV = (
    "VULKAN_SDK",
    "VULKAN_SDK_ROOT",
    "VK_SDK_PATH",
    "VK_ICD_FILENAMES",
    "VK_DRIVER_FILES",
)
STRIP_ENV_PREFIXES = (
    "MELSTRIDE_",
    "VULKAN_",
    "VK_",
    "TRANSCRIBE_",
    "GGML_",
)
VULKAN_FAILURE_TOKENS = (
    "vulkan",
    "driver",
    "hardware",
    "device",
    "dll",
    "0xc0000135",
    "1073741515",
    "runner",
    "missing",
    "fallback",
    "failed",
    "error",
)


def die(message: str) -> None:
    sys.exit(f"native_smoke: {message}")


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def verify_sidecar(path: Path) -> str:
    sidecar = path.with_name(path.name + ".sha256")
    if not sidecar.is_file():
        die(f"missing checksum file {sidecar.name}")
    parts = sidecar.read_text(encoding="utf-8").split()
    if not parts:
        die(f"empty checksum file {sidecar.name}")
    want = parts[0].lower()
    got = sha256(path.read_bytes())
    if got != want:
        die(f"sha256 mismatch for {path.name}: {got} != {want}")
    return got


def check_kestrel_excluded(path: Path) -> None:
    data = path.read_bytes()
    if LONGFORM_OMITTED not in data or LONGFORM_ORIGINAL in data:
        die(f"{path.name} still contains the Kestrel long-form driver")


def extract(archive: Path, out: Path) -> None:
    if archive.name.endswith(".zip"):
        out_resolved = out.resolve()
        with zipfile.ZipFile(archive) as z:
            for info in z.infolist():
                name = info.filename
                if (
                    Path(name).is_absolute()
                    or ".." in Path(name).parts
                    or name.startswith(("/", "\\"))
                ):
                    die(f"unsafe path in archive: {name}")
                target = (out_resolved / name).resolve()
                if target != out_resolved and not target.is_relative_to(out_resolved):
                    die(f"unsafe path in archive: {name}")
                if stat.S_ISLNK((info.external_attr >> 16) & 0xFFFF):
                    die(f"symlink not allowed in archive: {name}")
            z.extractall(out)
    else:
        with tarfile.open(archive) as t:
            t.extractall(out, filter="data")  # rejects absolute paths, links, traversal


def call(label: str, args: list[str], env: dict[str, str], cwd: Path) -> str:
    done = subprocess.run(
        args,
        cwd=cwd,
        env=env,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=TIMEOUT,
    )
    if done.returncode:  # never echo stdout: it may hold a transcript
        die(f"{label} exited {done.returncode}: {done.stderr[-600:].strip()}")
    return done.stdout.strip()


def call_expect_failure(
    label: str,
    args: list[str],
    env: dict[str, str],
    cwd: Path,
    *,
    forbidden_stdout_substring: str = "country",
) -> str:
    done = subprocess.run(
        args,
        cwd=cwd,
        env=env,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=TIMEOUT,
    )
    if done.returncode == 0:
        die(f"{label} unexpectedly succeeded (must fail closed without CPU/software fallback)")
    if forbidden_stdout_substring and forbidden_stdout_substring in done.stdout.lower():
        die(f"{label} produced a transcript on stdout despite failing")
    stderr = done.stderr.strip()
    if not stderr:
        die(f"{label} failed with empty stderr (expected clear error message)")
    if "panicked at" in stderr.lower():
        die(f"{label} panicked instead of returning a clear error: {stderr[-400:]}")
    if not any(tok in stderr.lower() for tok in VULKAN_FAILURE_TOKENS):
        die(f"{label} stderr lacked expected failure diagnostics: {stderr[-400:]}")
    return stderr


def clean_cpu_env(tmp: Path, base_env: dict[str, str] | None = None) -> dict[str, str]:
    """Build a clean environment without MELSTRIDE_* or Vulkan SDK paths."""
    src = os.environ if base_env is None else base_env
    strip_roots = []
    for key in VULKAN_SDK_ROOT_ENV:
        for k, v in src.items():
            if k.upper() == key and v:
                cleaned = v.strip().strip('"')
                if cleaned:
                    norm_root = os.path.normcase(os.path.abspath(cleaned)).lower().rstrip(os.sep)
                    if len(norm_root) > 2:  # avoid bare "/" or "c:"
                        strip_roots.append(norm_root)

    env = {
        k: v
        for k, v in src.items()
        if not k.upper().startswith(STRIP_ENV_PREFIXES) and k.upper() not in VULKAN_STRIP_ENV
    }
    if strip_roots:
        for k in list(env):
            if k.upper() == "PATH":
                kept = []
                for entry in env[k].split(os.pathsep):
                    cleaned = entry.strip().strip('"')
                    if not cleaned:
                        continue
                    norm = os.path.normcase(os.path.abspath(cleaned)).lower().rstrip(os.sep)
                    if any(norm == r or norm.startswith(r + os.sep) for r in strip_roots):
                        continue
                    kept.append(entry)
                env[k] = os.pathsep.join(kept)

    for name in ("home", "config", "data", "cache", "state"):
        (tmp / name).mkdir(exist_ok=True)
    # Windows dirs::data_dir() uses SHGetKnownFolderPath(FOLDERID_RoamingAppData),
    # ignoring APPDATA/HOME/XDG; keep APPDATA intact so managed path resolution matches.
    env.update(
        HOME=str(tmp / "home"),
        XDG_CONFIG_HOME=str(tmp / "config"),
        XDG_DATA_HOME=str(tmp / "data"),
        XDG_CACHE_HOME=str(tmp / "cache"),
        XDG_STATE_HOME=str(tmp / "state"),
    )
    return env


def managed_vulkan_runner_path(engine_version: str, env: dict[str, str], *, platform_name: str | None = None) -> Path | None:
    """Resolve the managed path where melstride installs melstride-runner-transcribe-vulkan."""
    plat = sys.platform if platform_name is None else platform_name
    if plat == "win32":
        appdata = next((v for k, v in env.items() if k.upper() == "APPDATA" and v), None)
        if not appdata:
            return None
        return (
            Path(appdata)
            / "melstride"
            / "runners"
            / engine_version
            / "windows-x86_64"
            / winvk.WINDOWS_VULKAN_RUNNER_BIN
        )
    if plat.startswith("linux"):
        xdg = env.get("XDG_DATA_HOME")
        if xdg:
            return (
                Path(xdg)
                / "melstride"
                / "runners"
                / engine_version
                / "linux-x86_64"
                / "melstride-runner-transcribe-vulkan"
            )
    return None


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Native release archive (.zip or .tar.gz)")
    parser.add_argument(
        "--vulkan-runner",
        type=Path,
        default=None,
        help="Optional standalone Windows melstride-runner-transcribe-vulkan.exe to verify",
    )
    parser.add_argument(
        "--expected-catalog",
        type=Path,
        default=None,
        help="Optional staged backends-windows-x86_64.json to verify is embedded in melstride.exe",
    )
    parser.add_argument(
        "--use-embedded-catalog",
        action="store_true",
        help="Install transcribe-vulkan via melstride.exe's embedded HTTPS catalog (no local override)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    archive = args.archive.resolve()
    if not archive.is_file():
        die(f"not a file: {archive}")
    if args.use_embedded_catalog and args.vulkan_runner is None:
        die("--use-embedded-catalog requires --vulkan-runner")

    verify_sidecar(archive)
    print("ok: archive checksum", flush=True)

    is_windows_pkg = archive.name.endswith(".zip") or sys.platform == "win32"

    with tempfile.TemporaryDirectory(prefix="melstride-native-") as tmp_str:
        tmp = Path(tmp_str).resolve()
        out = tmp / "extract"
        out.mkdir()
        extract(archive, out)
        roots = list(out.iterdir())
        if len(roots) != 1 or not roots[0].is_dir():
            die(f"expected one top-level directory, found {[p.name for p in roots]}")
        pkg = roots[0]
        exe = ".exe" if is_windows_pkg else ""
        cli = pkg / f"melstride{exe}"
        runner = pkg / f"melstride-runner-transcribe{exe}"
        expected = sorted([cli.name, runner.name, *EXTRAS])
        actual = sorted(p.name for p in pkg.iterdir())
        if actual != expected:
            die(f"unexpected contents: {actual} (expected {expected})")
        for p in (cli, runner, *(pkg / n for n in EXTRAS)):
            if not p.is_file() or not p.stat().st_size:
                die(f"missing or empty: {p.name}")
        print("ok: fresh extract has binaries and notices", flush=True)

        if is_windows_pkg:
            try:
                winvk.verify_windows_pe_imports(cli, role="cli")
                winvk.verify_windows_pe_imports(runner, role="cpu_runner")
            except ValueError as err:
                die(f"Windows PE dependency check failed: {err}")
            check_kestrel_excluded(runner)
            print("ok: Windows CPU binaries pass PE import and Kestrel checks", flush=True)

        wav = tmp / "jfk.wav"
        with urllib.request.urlopen(WAV_URL, timeout=60) as r:
            data = r.read()
        if sha256(data) != WAV_SHA256:
            die("jfk.wav sha256 mismatch")
        wav.write_bytes(data)

        env = clean_cpu_env(tmp)
        reported = call("--version", [str(cli), "--version"], env, tmp)
        tag = os.environ.get("RELEASE_TAG")  # set by CI; catches a stale or wrong archive
        if tag and reported != f"melstride {tag.removeprefix('v')}":
            die(f"--version reported {reported!r}, expected release {tag}")
        parts = reported.split()
        if len(parts) != 2 or parts[0] != "melstride":
            die(f"unexpected --version output: {reported!r}")
        engine_version = parts[1]

        managed_platform = "win32" if is_windows_pkg else sys.platform
        managed_vk = managed_vulkan_runner_path(
            engine_version, env, platform_name=managed_platform
        )
        if args.vulkan_runner is not None and managed_vk is None:
            die(f"cannot resolve managed Vulkan runner path for platform {managed_platform!r}")
        if managed_vk is not None and managed_vk.exists():
            die(f"expected clean environment, but {managed_vk} already exists before CPU checks")

        # CPU isolation check: pull and two runs with no Vulkan env and no GPU runner installed.
        call(f"pull {MODEL}", [str(cli), "pull", MODEL], env, tmp)
        first = call("first run", [str(cli), "run", MODEL, str(wav)], env, tmp)
        second = call("second run", [str(cli), "run", MODEL, str(wav)], env, tmp)
        if not first or "country" not in first.lower():
            die("first run transcript is empty or lacks the expected speech")
        if second != first:
            die("second run differs from the first")
        if managed_vk is not None and managed_vk.exists():
            die(f"CPU pull/run unexpectedly installed GPU runner at {managed_vk}")
        print("ok: CPU pull and two matching runs without GPU runner", flush=True)

        if args.vulkan_runner is None:
            return

        # Windows opt-in Vulkan runner checks.
        vk_runner = args.vulkan_runner.resolve()
        if not vk_runner.is_file():
            die(f"not a file: {vk_runner}")
        vk_sha = verify_sidecar(vk_runner)
        vk_size = vk_runner.stat().st_size
        try:
            winvk.verify_windows_pe_imports(vk_runner, role="vulkan_runner")
        except ValueError as err:
            die(f"Windows Vulkan runner PE check failed: {err}")
        check_kestrel_excluded(vk_runner)
        print("ok: standalone Vulkan runner passes checksum, PE import and Kestrel checks", flush=True)

        if args.expected_catalog is not None:
            cat_path = args.expected_catalog.resolve()
            verify_sidecar(cat_path)
            cat_text = cat_path.read_text(encoding="utf-8")
            try:
                winvk.verify_release_catalog(
                    cat_text,
                    expected_version=engine_version,
                    expected_runner_path=vk_runner,
                )
            except ValueError as err:
                die(f"expected catalog check failed: {err}")
            if cat_text.encode("utf-8") not in cli.read_bytes():
                die(f"{cli.name} does not embed {cat_path.name}")
            print("ok: melstride.exe embeds verified Windows GPU catalog", flush=True)

        # Fresh install via `melstride backend install transcribe-vulkan`.
        install_env = dict(env)
        temp_source = None
        if not args.use_embedded_catalog:
            src_dir = tmp / "vk-source"
            src_dir.mkdir()
            temp_source = src_dir / winvk.WINDOWS_VULKAN_RUNNER_BIN
            shutil.copy2(vk_runner, temp_source)
            local_cat = winvk.build_windows_gpu_catalog(
                temp_source, version=engine_version, base_url=None
            )
            local_cat_path = tmp / "local-vulkan-catalog.json"
            local_cat_path.write_text(json.dumps(local_cat, indent=2) + "\n", encoding="utf-8")
            install_env["MELSTRIDE_BACKEND_CATALOG"] = str(local_cat_path)

        try:
            call(
                "backend install transcribe-vulkan",
                [str(cli), "backend", "install", winvk.WINDOWS_VULKAN_RUNNER_KEY],
                install_env,
                tmp,
            )
            if managed_vk is None or not managed_vk.is_file():
                die(f"transcribe-vulkan was not installed at expected managed path: {managed_vk}")
            got_size = managed_vk.stat().st_size
            got_sha = sha256(managed_vk.read_bytes())
            if got_size != vk_size or got_sha != vk_sha:
                die(
                    f"installed transcribe-vulkan mismatch: ({got_size}, {got_sha}) != ({vk_size}, {vk_sha})"
                )
            print("ok: fresh install of transcribe-vulkan verified", flush=True)

            # Offline reuse check: remove local source (if used) and point proxies at a dead port.
            if temp_source is not None:
                temp_source.unlink()
            offline_env = {
                k: v
                for k, v in install_env.items()
                if k.upper() not in ("NO_PROXY", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY")
            }
            offline_env.update(
                HTTPS_PROXY="http://127.0.0.1:9",
                HTTP_PROXY="http://127.0.0.1:9",
                ALL_PROXY="http://127.0.0.1:9",
            )
            call(
                "offline backend install transcribe-vulkan reuse",
                [str(cli), "backend", "install", winvk.WINDOWS_VULKAN_RUNNER_KEY],
                offline_env,
                tmp,
            )
            listed = call("backend list", [str(cli), "backend", "list"], env, tmp)
            expected_list_prefix = f"{winvk.WINDOWS_VULKAN_RUNNER_KEY}  {vk_size} bytes"
            if not any(line.strip().startswith(expected_list_prefix) for line in listed.splitlines()):
                die(
                    f"backend list did not report installed {winvk.WINDOWS_VULKAN_RUNNER_KEY} ({vk_size} bytes)"
                )
            print("ok: offline reuse and backend list verified", flush=True)

            # No-hardware / missing-driver fail-closed checks.
            vk_run_env = dict(env)
            vk_run_env["MELSTRIDE_VULKAN_DEVICE"] = "0"
            call_expect_failure(
                "no-hardware Vulkan run (MELSTRIDE_VULKAN_DEVICE=0)",
                [str(cli), "run", MODEL, str(wav)],
                vk_run_env,
                tmp,
            )
            bad_idx_env = dict(env)
            bad_idx_env["MELSTRIDE_VULKAN_DEVICE"] = "invalid"
            call_expect_failure(
                "invalid Vulkan device index (MELSTRIDE_VULKAN_DEVICE=invalid)",
                [str(cli), "run", MODEL, str(wav)],
                bad_idx_env,
                tmp,
            )
            print("ok: no-hardware and invalid-device Vulkan runs fail closed", flush=True)

            # Post-install CPU default check: unset MELSTRIDE_VULKAN_DEVICE must still run CPU.
            after_gpu = call("post-install CPU run", [str(cli), "run", MODEL, str(wav)], env, tmp)
            if after_gpu != first:
                die("CPU run after transcribe-vulkan install differs from initial CPU run")
            print("ok: CPU default preserved after transcribe-vulkan install", flush=True)
        finally:
            # We already verified managed_vk did not exist before install, so removing it
            # leaves host %APPDATA% clean on Windows even if a later check fails.
            if managed_vk is not None:
                managed_vk.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
