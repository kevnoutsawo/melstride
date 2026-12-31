#!/usr/bin/env python3
"""Build the native alpha archive (Windows x86_64 .zip, macOS arm64 .tar.gz).

Run from the checked-out release commit:
  python scripts/native_package.py [--with-vulkan] [--release-base-url HTTPS]

Needs scripts/notices.py, scripts/omit_kestrel.cmake, and
scripts/native_windows_vulkan.py beside it. Publishes nothing.
Set RELEASE_TAG (e.g. v0.1.0-alpha.3) to fail unless it matches the workspace
version. On Windows with --with-vulkan (or MELSTRIDE_PACKAGE_VULKAN=1), builds
and stages the separate opt-in Vulkan runner (melstride-runner-transcribe-vulkan.exe)
alongside the CPU .zip and embeds the pinned HTTPS GPU catalog into melstride.exe.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import json
import os
import platform
import shutil
import struct
import subprocess
import sys
import tarfile
import tempfile
import tomllib
import zipfile
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
ROOT = SCRIPTS.parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import native_windows_vulkan as winvk  # noqa: E402

HOOK = SCRIPTS / "omit_kestrel.cmake"
EMBEDDED_CATALOG = ROOT / "crates" / "melstride" / "backends.json"
# (sys.platform, machine) -> (os name, arch name, archive suffix, exe suffix)
TARGETS = {
    ("win32", "AMD64"): ("windows", "x86_64", ".zip", ".exe"),
    ("darwin", "arm64"): ("macos", "arm64", ".tar.gz", ""),
}
# Same pins as scripts/package.sh. Only AVX2-class x86 flags would need them; a
# generic x86_64 build (the "baseline" there) is the portable choice for a download.
X86_FLAGS = ["SSE42", "AVX", "AVX2", "BMI2", "FMA", "F16C"]
X86_OFF = [
    "AVX_VNNI",
    "AVX512",
    "AVX512_VBMI",
    "AVX512_VNNI",
    "AVX512_BF16",
    "AMX_TILE",
    "AMX_INT8",
    "AMX_BF16",
]
EXTRAS = ("LICENSE", "NOTICE", "THIRD_PARTY_NOTICES.md")
LONGFORM_OMITTED = b"parakeet: long-form segmentation is omitted from this build"
LONGFORM_ORIGINAL = b"parakeet long-form: %d scan blocks"
FORBIDDEN_ENV = (
    ("CMAKE_ARGS", "it can override the portable CPU settings"),
    ("TRANSCRIBE_DIR", "a prebuilt library bypasses them"),
    ("TRANSCRIBE_CMAKE_ARGS", "it can override the portable CPU settings"),
    ("TRANSCRIBE_VULKAN", "packaging controls Vulkan explicitly"),
    ("GGML_VULKAN", "packaging controls Vulkan explicitly"),
    ("RUSTFLAGS", "it can override portable target settings"),
    ("CARGO_ENCODED_RUSTFLAGS", "it can override portable target settings"),
)
VULKAN_ENV_KEYS = (
    "VULKAN_SDK",
    "VK_SDK_PATH",
    "VK_ICD_FILENAMES",
    "VK_DRIVER_FILES",
    "MELSTRIDE_VULKAN_DEVICE",
    "MELSTRIDE_BACKEND_CATALOG",
)


def die(message: str) -> None:
    sys.exit(f"native_package: {message}")


def run(*cmd, capture: bool = False, env: dict[str, str] | None = None):
    print("+", " ".join(map(str, cmd)), flush=True)
    done = subprocess.run(
        cmd,
        cwd=ROOT,
        env=env,
        check=False,
        text=capture,
        stdout=subprocess.PIPE if capture else None,
    )
    if done.returncode:
        die(f"{cmd[0]} failed with exit code {done.returncode}")
    return done.stdout


def workspace_info() -> tuple[str, str]:
    data = tomllib.loads((ROOT / "Cargo.toml").read_text(encoding="utf-8"))
    pkg = data["workspace"]["package"]
    found = pkg["version"]
    repo = pkg.get("repository", "")
    tag = os.environ.get("RELEASE_TAG")
    if tag and tag != f"v{found}":
        die(f"RELEASE_TAG {tag} does not match workspace version {found}")
    return found, repo


def version() -> str:
    ver, _ = workspace_info()
    return ver


def default_release_base_url(ver: str, repo: str) -> str:
    override = os.environ.get("RELEASE_BASE_URL")
    if override:
        return winvk.validate_https_url(override)
    if not repo:
        die("missing workspace.package.repository; pass --release-base-url")
    return winvk.validate_https_url(f"{repo.rstrip('/')}/releases/download/v{ver}")


def cmake_args(machine: str, *, vulkan: bool = False) -> list[str]:
    args = ["-DGGML_NATIVE=OFF"]  # never inherit the CI host's CPU
    if machine in ("AMD64", "x86_64"):
        args += [f"-DGGML_{f}=OFF" for f in X86_FLAGS + X86_OFF]
    if not vulkan:
        args += ["-DTRANSCRIBE_VULKAN=OFF", "-DGGML_VULKAN=OFF"]
    return args


def _strip_path_entries(path_value: str, strip_roots: tuple[Path, ...]) -> str:
    if not path_value or not strip_roots:
        return path_value
    roots = [str(r.resolve()).lower() for r in strip_roots]
    kept = []
    for entry in path_value.split(os.pathsep):
        if not entry:
            continue
        norm = os.path.normcase(os.path.abspath(entry)).lower()
        if any(norm == root or norm.startswith(root + os.sep) for root in roots):
            continue
        kept.append(entry)
    return os.pathsep.join(kept)


def make_cpu_env(base_env: dict[str, str], *, extra_strip_roots: tuple[Path, ...] = ()) -> dict[str, str]:
    """Return a clean CPU build environment with Vulkan SDK variables removed."""
    env = dict(base_env)
    strip_roots: list[Path] = list(extra_strip_roots)
    for var in ("VULKAN_SDK", "VK_SDK_PATH"):
        val = env.get(var)
        if val:
            try:
                strip_roots.append(Path(val))
            except OSError:
                pass
    for var in VULKAN_ENV_KEYS:
        for k in list(env):
            if k.upper() == var:
                env.pop(k, None)
    if strip_roots:
        for k in list(env):
            if k.upper() == "PATH":
                env[k] = _strip_path_entries(env[k], tuple(strip_roots))
    remap = [f"--remap-path-prefix={ROOT}=melstride"]
    cargo_home = env.get("CARGO_HOME")
    if cargo_home:
        remap.append(f"--remap-path-prefix={cargo_home}=cargo")
    env["CARGO_ENCODED_RUSTFLAGS"] = "\x1f".join(remap)
    return env


def make_vulkan_env(
    cpu_env: dict[str, str],
    sdk: winvk.VulkanSdkLayout,
    *,
    hook_path: Path,
    hook_digest: str,
    spirv_headers_dir: Path,
    machine: str,
) -> dict[str, str]:
    """Return an isolated Windows Vulkan runner build environment."""
    env = dict(cpu_env)
    env["VULKAN_SDK"] = str(sdk.root)
    path_key = next((k for k in env if k.upper() == "PATH"), "PATH")
    env[path_key] = f"{sdk.bin_dir}{os.pathsep}{env.get(path_key, '')}"
    cmake_list = [
        f'"-DCMAKE_PROJECT_transcribe_INCLUDE={hook_path.as_posix()}"',
        f"-DOMIT_KESTREL_SHA256={hook_digest}",
        *cmake_args(machine, vulkan=True),
        f'"-DCMAKE_PREFIX_PATH={sdk.root.as_posix()}"',
        f'"-DSPIRV-Headers_DIR={spirv_headers_dir.as_posix()}"',
    ]
    env["TRANSCRIBE_CMAKE_ARGS"] = " ".join(cmake_list)
    rustflags = [
        f"--remap-path-prefix={ROOT}=melstride",
        f"--remap-path-prefix={sdk.root}=vulkan-sdk",
    ]
    cargo_home = env.get("CARGO_HOME")
    if cargo_home:
        rustflags.append(f"--remap-path-prefix={cargo_home}=cargo")
    # Pass Vulkan SDK Lib via -L native= instead of mutating LIB (which can break
    # rustc's automatic Windows SDK / kernel32.lib discovery outside VS Dev Prompt).
    rustflags += ["-L", f"native={sdk.lib_dir}"]
    env["CARGO_ENCODED_RUSTFLAGS"] = "\x1f".join(rustflags)
    return env


def build(
    name: str,
    *,
    features: tuple[str, ...] = (),
    target_dir: Path | None = None,
    jobs: int | None = None,
    env: dict[str, str] | None = None,
) -> Path:
    """Build one runner or the CLI; return its executable path."""
    cmd = ["cargo", "build", "--locked", "--release", "-p", name, "--bin", name]
    if features:
        cmd += ["--features", ",".join(features)]
    if target_dir is not None:
        cmd += ["--target-dir", str(target_dir)]
    if jobs is not None:
        cmd += ["-j", str(jobs)]
    cmd += ["--message-format=json-render-diagnostics"]
    out = run(*cmd, capture=True, env=env)
    for line in reversed(out.splitlines()):
        msg = json.loads(line) if line.startswith("{") else {}
        if (
            msg.get("reason") == "compiler-artifact"
            and msg["target"]["name"] == name
            and msg.get("executable")
        ):
            return Path(msg["executable"])
    die(f"no executable produced for {name}")


def default_target_dir(env: dict[str, str] | None = None) -> Path:
    meta = json.loads(
        run(
            "cargo",
            "metadata",
            "--locked",
            "--offline",
            "--format-version",
            "1",
            "--no-deps",
            capture=True,
            env=env,
        )
    )
    return Path(meta["target_directory"])


def check_generated_source(target_dir: Path | None = None, env: dict[str, str] | None = None) -> None:
    """The CMake hook must have written its parakeet_model.cpp copy without long-form."""
    tdir = default_target_dir(env=env) if target_dir is None else Path(target_dir)
    found = list(tdir.glob("release/build/**/omit_kestrel/parakeet_model.cpp"))
    if not found:
        die(f"CMake did not generate omit_kestrel/parakeet_model.cpp under {tdir}; hook not applied")
    for path in found:
        text = path.read_text(encoding="utf-8", errors="replace")
        if "longform::" in text or '"longform.h"' in text:
            die(f"{path} still refers to longform")
    print(f"ok: generated {len(found)} parakeet_model.cpp without long-form ({tdir})")


def check_runner(path: Path) -> None:
    data = path.read_bytes()
    if LONGFORM_OMITTED not in data or LONGFORM_ORIGINAL in data:
        die(f"{path.name} still contains the Kestrel long-form driver")


def check_arch(path: Path, os_name: str) -> None:
    """Must be the target's native format: PE x86_64 or little-endian Mach-O arm64."""
    head = path.read_bytes()[:4096]
    if os_name == "windows":
        off = struct.unpack_from("<I", head, 0x3C)[0] if len(head) >= 0x40 else 0
        ok = (
            head[:2] == b"MZ"
            and off + 6 <= len(head)
            and head[off : off + 4] == b"PE\0\0"
            and struct.unpack_from("<H", head, off + 4)[0] == 0x8664
        )  # IMAGE_FILE_MACHINE_AMD64
    else:
        ok = (
            head[:4] == b"\xcf\xfa\xed\xfe"  # MH_MAGIC_64, little-endian
            and struct.unpack_from("<I", head, 4)[0] == 0x0100000C
        )  # CPU_TYPE_ARM64
    if not ok:
        die(f"{path.name} is not a {os_name} {arch_label(os_name)} executable")


def arch_label(os_name: str) -> str:
    return "x86_64 PE" if os_name == "windows" else "arm64 Mach-O"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_sha256_sidecar(path: Path) -> Path:
    sidecar = path.with_name(path.name + ".sha256")
    sidecar.write_text(f"{sha256(path)}  {path.name}\n", encoding="utf-8", newline="\n")
    return sidecar


def archive(stage: Path, dest: Path) -> None:
    files = sorted(p for p in stage.rglob("*") if p.is_file())
    if dest.name.endswith(".zip"):
        with zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED) as z:
            for p in files:
                z.write(p, p.relative_to(stage.parent).as_posix())
    else:
        with tarfile.open(dest, "w:gz") as t:
            for p in files:
                t.add(p, p.relative_to(stage.parent).as_posix(), recursive=False)


@contextmanager
def temporary_embedded_catalog(catalog_text: str, catalog_path: Path = EMBEDDED_CATALOG):
    """Temporarily replace crates/melstride/backends.json and always restore exact bytes."""
    if not catalog_path.is_file():
        die(f"missing embedded catalog file: {catalog_path}")
    original = catalog_path.read_bytes()
    try:
        json.loads(original.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as err:
        die(f"existing {catalog_path} is not valid JSON: {err}")
    try:
        catalog_path.write_text(catalog_text, encoding="utf-8", newline="\n")
        yield catalog_path
    finally:
        catalog_path.write_bytes(original)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--with-vulkan",
        action="store_true",
        default=os.environ.get("MELSTRIDE_PACKAGE_VULKAN") == "1",
        help="Windows x86_64 only: build separate Vulkan runner and embed GPU catalog in CLI",
    )
    parser.add_argument(
        "--release-base-url",
        default=None,
        help="HTTPS release base URL for the embedded Windows GPU catalog",
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=None,
        help="Limit parallel cargo jobs (-j N)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    key = (sys.platform, platform.machine())
    if key not in TARGETS:
        die(f"unsupported platform {key}")
    os_name, arch, suffix, exe = TARGETS[key]
    if args.with_vulkan and os_name != "windows":
        die("--with-vulkan is only supported on Windows x86_64")
    if args.jobs is not None and args.jobs < 1:
        die(f"--jobs must be >= 1, got {args.jobs}")

    ver, repo = workspace_info()
    for var, why in FORBIDDEN_ENV:
        if var in os.environ:
            die(f"unset {var}: {why}")
    if not HOOK.is_file():
        die(f"missing {HOOK}")

    sdk_layout = None
    base_url = None
    if args.with_vulkan:
        raw_sdk = os.environ.get("VULKAN_SDK", "").strip()
        if not raw_sdk:
            die("VULKAN_SDK must be set when packaging Windows Vulkan (--with-vulkan)")
        try:
            sdk_layout = winvk.verify_vulkan_sdk(raw_sdk, repo_root=ROOT)
            base_url = (
                winvk.validate_https_url(args.release_base_url)
                if args.release_base_url
                else default_release_base_url(ver, repo)
            )
        except ValueError as err:
            die(str(err))
        glslc_check = subprocess.run(
            [str(sdk_layout.glslc), "--version"],
            check=False,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=30,
        )
        if glslc_check.returncode:
            die(f"glslc --version failed: {glslc_check.stderr.strip()}")
        print(f"ok: verified Vulkan SDK at {sdk_layout.root}", flush=True)

    # Quoted so a space in the path survives the build script's word splitting.
    hook = HOOK.as_posix()
    digest = hashlib.sha256(HOOK.read_bytes()).hexdigest()  # reruns native build if hook changes
    cpu_env = make_cpu_env(
        dict(os.environ),
        extra_strip_roots=(sdk_layout.root,) if sdk_layout else (),
    )
    cpu_env["TRANSCRIBE_CMAKE_ARGS"] = " ".join([
        f'"-DCMAKE_PROJECT_transcribe_INCLUDE={hook}"',
        f"-DOMIT_KESTREL_SHA256={digest}",
        *cmake_args(key[1], vulkan=False),
    ])

    run("cargo", "fetch", "--locked", env=cpu_env)
    cpu_target_dir = default_target_dir(env=cpu_env)

    # 1. Build and verify the portable baseline CPU runner (always zero Vulkan deps).
    cpu_runner = build("melstride-runner-transcribe", jobs=args.jobs, env=cpu_env)
    check_generated_source(cpu_target_dir, env=cpu_env)
    check_runner(cpu_runner)
    check_arch(cpu_runner, os_name)
    if os_name == "windows":
        try:
            winvk.verify_windows_pe_imports(cpu_runner, role="cpu_runner")
        except ValueError as err:
            die(str(err))
        print(f"ok: {cpu_runner.name} PE imports verified (CPU-only, no Vulkan)", flush=True)

    dist = ROOT / "dist"
    dist.mkdir(exist_ok=True)
    base = f"melstride-v{ver}-{os_name}-{arch}"
    dest = dist / (base + suffix)

    with tempfile.TemporaryDirectory(dir=dist) as tmp:
        tmp_path = Path(tmp)
        stage = tmp_path / base
        stage.mkdir()
        staged_cpu_runner = stage / f"melstride-runner-transcribe{exe}"
        shutil.copy2(cpu_runner, staged_cpu_runner)

        catalog_text = None
        if args.with_vulkan:
            assert sdk_layout is not None and base_url is not None
            spirv_dir = winvk.ensure_spirv_headers_dir(sdk_layout, tmp_path / "cmake")
            vk_target_dir = cpu_target_dir / "vk"
            vk_env = make_vulkan_env(
                cpu_env,
                sdk_layout,
                hook_path=HOOK,
                hook_digest=digest,
                spirv_headers_dir=spirv_dir,
                machine=key[1],
            )
            vk_runner = build(
                "melstride-runner-transcribe",
                features=("vulkan",),
                target_dir=vk_target_dir,
                jobs=args.jobs,
                env=vk_env,
            )
            check_generated_source(vk_target_dir, env=vk_env)
            check_runner(vk_runner)
            check_arch(vk_runner, "windows")
            try:
                vk_dlls = winvk.verify_windows_pe_imports(vk_runner, role="vulkan_runner")
            except ValueError as err:
                die(str(err))
            print(
                f"ok: {vk_runner.name} (vulkan) PE imports verified ({len(vk_dlls)} DLLs, links vulkan-1.dll)",
                flush=True,
            )
            # Build-host sanity: the runner parses --help. vk_env puts the SDK Bin (with
            # its own vulkan-1.dll) on PATH for this probe only; runners without any
            # Vulkan loader exit 0xC0000135, which the PE audit above already covers.
            help_run = subprocess.run(
                [str(vk_runner), "--help"],
                check=False,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=30,
                env=vk_env,
            )
            if help_run.returncode in winvk.STATUS_DLL_NOT_FOUND:
                print("warn: Vulkan runner --help skipped (no vulkan-1.dll loader on build host)", flush=True)
            elif help_run.returncode:
                die(f"Vulkan runner --help exited {help_run.returncode}: {help_run.stderr.strip()}")
            try:
                winvk.check_binary_no_paths(
                    vk_runner,
                    (sdk_layout.root,),  # ROOT is legitimately in C++ __FILE__ of generated sources
                    label=vk_runner.name,
                )
            except ValueError as err:
                die(str(err))

            staged_vk = dist / winvk.WINDOWS_VULKAN_RUNNER_BIN
            staged_vk.unlink(missing_ok=True)
            shutil.copy2(vk_runner, staged_vk)
            write_sha256_sidecar(staged_vk)
            print(f"wrote {staged_vk} ({staged_vk.stat().st_size} bytes)", flush=True)

            forbidden_paths = (
                ROOT,
                sdk_layout.root,
                os.environ.get("RUNNER_TEMP", ""),
                os.environ.get("USERPROFILE", ""),
                os.environ.get("CARGO_HOME", ""),
            )
            try:
                catalog = winvk.build_windows_gpu_catalog(
                    staged_vk, version=ver, base_url=base_url
                )
                catalog_text = winvk.format_catalog_json(catalog)
                winvk.verify_release_catalog(
                    catalog_text,
                    expected_version=ver,
                    expected_runner_path=staged_vk,
                    expected_base_url=base_url,
                    forbidden_paths=forbidden_paths,
                )
            except ValueError as err:
                die(str(err))
            staged_catalog = dist / "backends-windows-x86_64.json"
            staged_catalog.write_text(catalog_text, encoding="utf-8", newline="\n")
            write_sha256_sidecar(staged_catalog)
            print(f"wrote {staged_catalog} ({staged_catalog.stat().st_size} bytes)", flush=True)

        # 2. Build the CLI in the clean CPU environment (with Windows GPU catalog embedded if enabled).
        if catalog_text is not None:
            with temporary_embedded_catalog(catalog_text):
                cli = build("melstride", jobs=args.jobs, env=cpu_env)
            if catalog_text.encode("utf-8") not in cli.read_bytes():
                die("melstride.exe does not embed the staged Windows GPU catalog")
            print("ok: melstride.exe embeds the staged Windows GPU catalog", flush=True)
        else:
            cli = build("melstride", jobs=args.jobs, env=cpu_env)

        check_arch(cli, os_name)
        if os_name == "windows":
            try:
                winvk.verify_windows_pe_imports(cli, role="cli")
            except ValueError as err:
                die(str(err))
            print(f"ok: {cli.name} PE imports verified (CPU-only, no Vulkan)", flush=True)

        # 3. Generate and verify third-party notices in the clean CPU environment.
        run(sys.executable, str(SCRIPTS / "notices.py"), env=cpu_env)
        for name in EXTRAS:
            if not (ROOT / name).is_file() or not (ROOT / name).stat().st_size:
                die(f"missing or empty {name}")
        notices_text = (ROOT / "THIRD_PARTY_NOTICES.md").read_text(encoding="utf-8")
        if "src/arch/parakeet/longform.cpp" in notices_text:
            die("THIRD_PARTY_NOTICES.md lists excluded Parakeet segmenter as bundled")
        leak_paths = [ROOT, os.environ.get("CARGO_HOME", ""), os.environ.get("RUNNER_TEMP", "")]
        if sdk_layout is not None:
            leak_paths.append(sdk_layout.root)
        try:
            winvk.check_no_leaks(
                notices_text,
                forbidden_paths=tuple(leak_paths),
                label="THIRD_PARTY_NOTICES.md",
                check_local_paths=False,
            )
        except ValueError as err:
            die(str(err))

        shutil.copy2(cli, stage / f"melstride{exe}")
        for name in EXTRAS:
            shutil.copy2(ROOT / name, stage / name)

        expected_files = sorted([f"melstride{exe}", f"melstride-runner-transcribe{exe}", *EXTRAS])
        actual_files = sorted(p.name for p in stage.iterdir())
        if actual_files != expected_files:
            die(f"unexpected archive contents: {actual_files} != {expected_files}")

        dest.unlink(missing_ok=True)
        archive(stage, dest)

    write_sha256_sidecar(dest)
    print(f"wrote {dest} ({dest.stat().st_size} bytes)", flush=True)


if __name__ == "__main__":
    main()
