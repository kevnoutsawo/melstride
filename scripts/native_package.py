#!/usr/bin/env python3
"""Build the native alpha archive (Windows x86_64 .zip, macOS arm64 .tar.gz).

Run from the checked-out release commit: python scripts/native_package.py
Needs scripts/notices.py and scripts/omit_kestrel.cmake beside it. Publishes nothing.
Set RELEASE_TAG (e.g. v0.1.0-alpha.2) to fail unless it matches the workspace version.
Output: dist/melstride-v<version>-<os>-<arch>.{zip,tar.gz} plus a .sha256 file.
"""

import hashlib
import json
import os
import platform
import shutil
import subprocess
import struct
import sys
import tarfile
import tempfile
import tomllib
import zipfile
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
ROOT = SCRIPTS.parent
HOOK = SCRIPTS / "omit_kestrel.cmake"
# (sys.platform, machine) -> (os name, arch name, archive suffix, exe suffix)
TARGETS = {
    ("win32", "AMD64"): ("windows", "x86_64", ".zip", ".exe"),
    ("darwin", "arm64"): ("macos", "arm64", ".tar.gz", ""),
}
# Same pins as scripts/package.sh. Only AVX2-class x86 flags would need them; a
# generic x86_64 build (the "baseline" there) is the portable choice for a download.
X86_FLAGS = ["SSE42", "AVX", "AVX2", "BMI2", "FMA", "F16C"]
X86_OFF = ["AVX_VNNI", "AVX512", "AVX512_VBMI", "AVX512_VNNI", "AVX512_BF16",
           "AMX_TILE", "AMX_INT8", "AMX_BF16"]
EXTRAS = ("LICENSE", "NOTICE", "THIRD_PARTY_NOTICES.md")
LONGFORM_OMITTED = b"parakeet: long-form segmentation is omitted from this build"
LONGFORM_ORIGINAL = b"parakeet long-form: %d scan blocks"


def die(message):
    sys.exit(f"native_package: {message}")


def run(*cmd, capture=False):
    print("+", " ".join(map(str, cmd)), flush=True)
    done = subprocess.run(cmd, cwd=ROOT, check=False, text=capture, stdout=subprocess.PIPE if capture else None)
    if done.returncode:
        die(f"{cmd[0]} failed with exit code {done.returncode}")
    return done.stdout


def version():
    data = tomllib.loads((ROOT / "Cargo.toml").read_text(encoding="utf-8"))
    found = data["workspace"]["package"]["version"]
    tag = os.environ.get("RELEASE_TAG")
    if tag and tag != f"v{found}":
        die(f"RELEASE_TAG {tag} does not match workspace version {found}")
    return found


def cmake_args(machine):
    args = ["-DGGML_NATIVE=OFF"]  # never inherit the CI host's CPU
    if machine in ("AMD64", "x86_64"):
        args += [f"-DGGML_{f}=OFF" for f in X86_FLAGS + X86_OFF]
    return args


def build(name):
    """Build one runner or the CLI; return its executable path."""
    cmd = ["cargo", "build", "--locked", "--release", "-p", name, "--bin", name,
           "--message-format=json-render-diagnostics"]
    out = run(*cmd, capture=True)
    for line in reversed(out.splitlines()):
        msg = json.loads(line) if line.startswith("{") else {}
        if (msg.get("reason") == "compiler-artifact" and msg["target"]["name"] == name
                and msg.get("executable")):
            return Path(msg["executable"])
    die(f"no executable produced for {name}")


def check_generated_source():
    """The CMake hook must have written its parakeet_model.cpp copy without long-form."""
    meta = json.loads(run("cargo", "metadata", "--locked", "--offline", "--format-version", "1",
                          "--no-deps", capture=True))
    found = list(Path(meta["target_directory"]).glob("release/build/**/omit_kestrel/parakeet_model.cpp"))
    if not found:
        die("CMake did not generate omit_kestrel/parakeet_model.cpp; hook not applied")
    for path in found:
        text = path.read_text(encoding="utf-8", errors="replace")
        if "longform::" in text or '"longform.h"' in text:
            die(f"{path} still refers to longform")
    print(f"ok: generated {len(found)} parakeet_model.cpp without long-form")


def check_runner(path):
    data = path.read_bytes()
    if LONGFORM_OMITTED not in data or LONGFORM_ORIGINAL in data:
        die(f"{path.name} still contains the Kestrel long-form driver")


def check_arch(path, os_name):
    """Must be the target's native format: PE x86_64 or little-endian Mach-O arm64."""
    head = path.read_bytes()[:4096]
    if os_name == "windows":
        off = struct.unpack_from("<I", head, 0x3C)[0] if len(head) >= 0x40 else 0
        ok = (head[:2] == b"MZ" and off + 6 <= len(head) and head[off:off + 4] == b"PE\0\0"
              and struct.unpack_from("<H", head, off + 4)[0] == 0x8664)  # IMAGE_FILE_MACHINE_AMD64
    else:
        ok = (head[:4] == b"\xcf\xfa\xed\xfe"  # MH_MAGIC_64, little-endian
              and struct.unpack_from("<I", head, 4)[0] == 0x0100000C)  # CPU_TYPE_ARM64
    if not ok:
        die(f"{path.name} is not a {os_name} {arch_label(os_name)} executable")


def arch_label(os_name):
    return "x86_64 PE" if os_name == "windows" else "arm64 Mach-O"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def archive(stage, dest):
    files = sorted(p for p in stage.rglob("*") if p.is_file())
    if dest.name.endswith(".zip"):
        with zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED) as z:
            for p in files:
                z.write(p, p.relative_to(stage.parent).as_posix())
    else:
        with tarfile.open(dest, "w:gz") as t:
            for p in files:
                t.add(p, p.relative_to(stage.parent).as_posix(), recursive=False)


def main():
    key = (sys.platform, platform.machine())
    if key not in TARGETS:
        die(f"unsupported platform {key}")
    os_name, arch, suffix, exe = TARGETS[key]
    ver = version()
    for var, why in (("CMAKE_ARGS", "it can override the portable CPU settings"),
                     ("TRANSCRIBE_DIR", "a prebuilt library bypasses them"),
                     ("TRANSCRIBE_CMAKE_ARGS", "it can override the portable CPU settings")):
        if var in os.environ:
            die(f"unset {var}: {why}")
    if not HOOK.is_file():
        die(f"missing {HOOK}")

    # Quoted so a space in the path survives the build script's word splitting.
    hook = HOOK.as_posix()
    digest = hashlib.sha256(HOOK.read_bytes()).hexdigest()  # reruns the native build if the hook changes
    os.environ["TRANSCRIBE_CMAKE_ARGS"] = " ".join([
        f'"-DCMAKE_PROJECT_transcribe_INCLUDE={hook}"', f"-DOMIT_KESTREL_SHA256={digest}",
        *cmake_args(key[1])])

    run("cargo", "fetch", "--locked")
    runner = build("melstride-runner-transcribe")
    check_generated_source()
    check_runner(runner)
    check_arch(runner, os_name)
    cli = build("melstride")
    check_arch(cli, os_name)

    run(sys.executable, str(SCRIPTS / "notices.py"))
    for name in EXTRAS:
        if not (ROOT / name).is_file() or not (ROOT / name).stat().st_size:
            die(f"missing or empty {name}")

    base = f"melstride-v{ver}-{os_name}-{arch}"
    dist = ROOT / "dist"
    dist.mkdir(exist_ok=True)
    dest = dist / (base + suffix)
    with tempfile.TemporaryDirectory(dir=dist) as tmp:  # auto-cleaned; never touches existing dist contents
        stage = Path(tmp) / base
        stage.mkdir()
        shutil.copy2(cli, stage / f"melstride{exe}")
        shutil.copy2(runner, stage / f"melstride-runner-transcribe{exe}")
        for name in EXTRAS:
            shutil.copy2(ROOT / name, stage / name)
        dest.unlink(missing_ok=True)
        archive(stage, dest)
    dest.with_name(dest.name + ".sha256").write_text(f"{sha256(dest)}  {dest.name}\n", encoding="utf-8", newline="\n")
    print(f"wrote {dest} ({dest.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
