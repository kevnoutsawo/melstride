#!/usr/bin/env python3
"""Windows x86_64 Vulkan SDK verification, PE32+ import audit, and catalog helpers.

Pure Python stdlib so packaging guards and import checks run identically on
Windows release hosts and Linux/macOS CI unit tests. Publishes nothing.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import stat
import struct
import subprocess
import sys
import tempfile
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path

# Pinned official LunarG Windows x64 Vulkan SDK release (verified SHA-256).
VULKAN_SDK_VERSION = "1.4.370.0"
VULKAN_SDK_FILENAME = f"vulkansdk-windows-X64-{VULKAN_SDK_VERSION}.exe"
VULKAN_SDK_SHA256 = "05b984f7279c82b5e4cee9db326ade1f759230fa07a37f5f1f486f158f3a4102"
VULKAN_SDK_URL = (
    f"https://sdk.lunarg.com/sdk/download/{VULKAN_SDK_VERSION}/windows/{VULKAN_SDK_FILENAME}"
)
VULKAN_SDK_SHA_JSON_URL = (
    f"https://sdk.lunarg.com/sdk/sha/{VULKAN_SDK_VERSION}/windows/vulkan_sdk.exe.json"
)
ALLOWED_SDK_HOSTS = frozenset({"sdk.lunarg.com"})
HTTP_USER_AGENT = "melstride-release/1.0"
MAX_SDK_INSTALLER_BYTES = 1 << 30  # 1 GiB ceiling on SDK installer download

WINDOWS_VULKAN_RUNNER_KEY = "transcribe-vulkan"
WINDOWS_VULKAN_RUNNER_BIN = "melstride-runner-transcribe-vulkan.exe"
MAX_RUNNER_BYTES = 1 << 30  # Engine rejects binaries over 1 GiB.
CHUNK_BYTES = 1 << 20

# Standard Windows OS DLLs and MSVC 14.x release runtime DLLs only.
ALLOWED_WINDOWS_SYSTEM_DLLS = frozenset({
    "advapi32.dll",
    "bcrypt.dll",
    "bcryptprimitives.dll",
    "cfgmgr32.dll",
    "combase.dll",
    "concrt140.dll",
    "crypt32.dll",
    "cryptbase.dll",
    "cryptsp.dll",
    "dbghelp.dll",
    "dnsapi.dll",
    "dwmapi.dll",
    "dxgi.dll",
    "gdi32.dll",
    "imm32.dll",
    "iphlpapi.dll",
    "kernel32.dll",
    "kernelbase.dll",
    "mpr.dll",
    "msvcp140.dll",
    "msvcp140_1.dll",
    "msvcp140_2.dll",
    "msvcp140_atomic_wait.dll",
    "msvcp140_codecvt_ids.dll",
    "mswsock.dll",
    "ncrypt.dll",
    "netapi32.dll",
    "netutils.dll",
    "normaliz.dll",
    "ntdll.dll",
    "ole32.dll",
    "oleacc.dll",
    "oleaut32.dll",
    "pdh.dll",
    "powrprof.dll",
    "propsys.dll",
    "psapi.dll",
    "rpcrt4.dll",
    "samcli.dll",
    "sechost.dll",
    "secur32.dll",
    "setupapi.dll",
    "shell32.dll",
    "shlwapi.dll",
    "srvcli.dll",
    "sspicli.dll",
    "ucrtbase.dll",
    "user32.dll",
    "userenv.dll",
    "uxtheme.dll",
    "vcruntime140.dll",
    "vcruntime140_1.dll",
    "version.dll",
    "winhttp.dll",
    "winmm.dll",
    "winspool.drv",
    "wintrust.dll",
    "wkscli.dll",
    "ws2_32.dll",
    "wtsapi32.dll",
})

# API set forwarders provided by Windows (excluding debug variants).
API_SET_DLL_RE = re.compile(r"^(?:api|ext)-ms-win-[a-z0-9-]+\.dll$")

# Explicit denials for clearer diagnostics on common packaging mistakes.
FORBIDDEN_DLL_PATTERNS = (
    (re.compile(r"^(?:ucrtbase|vcruntime140(?:_1)?|msvcp140(?:_[12])?|concrt140)d\.dll$"),
     "debug MSVC CRT"),
    (re.compile(r"^(?:vcomp\d+d?|libgomp.*|libomp.*)\.dll$"), "OpenMP runtime"),
    (re.compile(r"^(?:shaderc|glslang|spirv|vklayer_|vkconfig|dxcompiler|dxil).*\.dll$"),
     "Vulkan SDK development/layer library"),
)

CREDENTIAL_PATTERNS = (
    re.compile(r"\b(?:ghp|gho|ghs|ghu)_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"BEGIN [A-Z ]*PRIVATE KEY"),
    re.compile(r"\bMELSTRIDE_API_KEY\b"),
    re.compile(r"https?://[^/\s@]+:[^/\s@]+@"),
)

LOCAL_PATH_PATTERNS = (
    re.compile(r"[A-Za-z]:\\(?:Users|VulkanSDK|a\\|Windows\\Temp)\\", re.I),
    re.compile(r"[A-Za-z]:/(?:Users|VulkanSDK|a/|Windows/Temp)/", re.I),
    re.compile(r"(?:^|[\s\"'])/(?:home|Users|tmp)/"),
)

VULKAN_LOADER_DLL = "vulkan-1.dll"


@dataclass(frozen=True)
class VulkanSdkLayout:
    root: Path
    bin_dir: Path
    lib_dir: Path
    include_dir: Path
    glslc: Path
    vulkan_lib: Path
    spirv_headers_dir: Path | None


def validate_https_url(url: str, *, allowed_hosts: frozenset[str] | None = None) -> str:
    """Validate an HTTPS URL with no credentials, query, fragment, or unsafe chars."""
    if not isinstance(url, str) or not re.fullmatch(r"[!-~]+", url) or any(
        c in url for c in '\\?#"<>'
    ):
        raise ValueError("URL has unsafe characters, a query or a fragment")
    parts = urllib.parse.urlsplit(url)
    _ = parts.port  # Raises ValueError when the port is invalid.
    if not url.startswith("https://") or not parts.hostname or "@" in parts.netloc:
        raise ValueError("URL must be HTTPS with a host and no credentials")
    if allowed_hosts is not None and parts.hostname.lower() not in allowed_hosts:
        raise ValueError(
            f"URL host {parts.hostname!r} is not in allowed hosts {sorted(allowed_hosts)}"
        )
    return url.rstrip("/")


class _HttpsOnlyRedirectHandler(urllib.request.HTTPRedirectHandler):
    max_redirections = 5

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        resolved = urllib.parse.urljoin(req.full_url, newurl)
        parts = urllib.parse.urlsplit(resolved)
        if parts.scheme != "https" or not parts.hostname or "@" in parts.netloc:
            raise ValueError(f"refusing unsafe redirect target: {resolved}")
        return super().redirect_request(req, fp, code, msg, headers, resolved)


def _https_opener() -> urllib.request.OpenerDirector:
    opener = urllib.request.build_opener(_HttpsOnlyRedirectHandler())
    opener.addheaders = [("User-Agent", HTTP_USER_AGENT)]
    return opener


def verify_lunarg_manifest(
    raw_json: bytes,
    *,
    expected_version: str = VULKAN_SDK_VERSION,
    expected_file: str = VULKAN_SDK_FILENAME,
    expected_sha256: str = VULKAN_SDK_SHA256,
) -> dict:
    """Verify LunarG's official SHA JSON matches our pinned version and SHA-256."""
    data = json.loads(raw_json.decode("utf-8"))
    if not isinstance(data, dict):
        raise ValueError("LunarG SHA manifest must be a JSON object")
    if data.get("version") != expected_version:
        raise ValueError(
            f"LunarG manifest version {data.get('version')!r} != pinned {expected_version!r}"
        )
    if data.get("platform") != "windows":
        raise ValueError(f"LunarG manifest platform {data.get('platform')!r} != 'windows'")
    if data.get("file") != expected_file:
        raise ValueError(
            f"LunarG manifest file {data.get('file')!r} != pinned {expected_file!r}"
        )
    sha = str(data.get("sha", "")).lower()
    if not re.fullmatch(r"[0-9a-f]{64}", sha) or sha != expected_sha256.lower():
        raise ValueError(
            f"LunarG manifest SHA-256 {sha!r} != pinned {expected_sha256.lower()!r}"
        )
    return data


def _find_child_ci(parent: Path, name: str) -> Path | None:
    """Locate a direct child path matching `name` case-insensitively."""
    direct = parent / name
    if direct.exists():
        return direct
    target = name.lower()
    try:
        for entry in parent.iterdir():
            if entry.name.lower() == target:
                return entry
    except OSError:
        return None
    return None


def _is_within(path: Path, ancestor: Path) -> bool:
    try:
        path.resolve().relative_to(ancestor.resolve())
        return True
    except ValueError:
        return False


def verify_vulkan_sdk(sdk_root: Path | str, *, repo_root: Path | None = None) -> VulkanSdkLayout:
    """Verify an installed Windows Vulkan SDK contains required build assets."""
    if not sdk_root:
        raise ValueError("VULKAN_SDK is empty")
    raw_path = Path(sdk_root)
    if not raw_path.is_absolute():
        raise ValueError(f"VULKAN_SDK must be an absolute path: {raw_path}")
    if raw_path.is_symlink():
        raise ValueError(f"VULKAN_SDK must not be a symlink: {raw_path}")
    if not raw_path.is_dir():
        raise ValueError(f"VULKAN_SDK directory does not exist: {raw_path}")
    root = raw_path.resolve()
    if repo_root is not None:
        resolved_repo = repo_root.resolve()
        if _is_within(root, resolved_repo) or _is_within(resolved_repo, root):
            raise ValueError(
                f"VULKAN_SDK ({root}) must not overlap repository root ({resolved_repo})"
            )

    bin_dir = _find_child_ci(root, "Bin")
    lib_dir = _find_child_ci(root, "Lib")
    include_dir = _find_child_ci(root, "Include")
    if not (bin_dir and bin_dir.is_dir()):
        raise ValueError(f"VULKAN_SDK missing Bin directory: {root}")
    if not (lib_dir and lib_dir.is_dir()):
        raise ValueError(f"VULKAN_SDK missing Lib directory: {root}")
    if not (include_dir and include_dir.is_dir()):
        raise ValueError(f"VULKAN_SDK missing Include directory: {root}")

    glslc = _find_child_ci(bin_dir, "glslc.exe")
    if not (glslc and glslc.is_file()):
        raise ValueError(f"VULKAN_SDK missing glslc.exe in {bin_dir}")

    vulkan_lib = _find_child_ci(lib_dir, "vulkan-1.lib")
    if not (vulkan_lib and vulkan_lib.is_file()):
        raise ValueError(f"VULKAN_SDK missing vulkan-1.lib in {lib_dir}")

    vk_inc = _find_child_ci(include_dir, "vulkan")
    vk_h = _find_child_ci(vk_inc, "vulkan.h") if (vk_inc and vk_inc.is_dir()) else None
    if not (vk_h and vk_h.is_file()):
        raise ValueError(f"VULKAN_SDK missing Include/vulkan/vulkan.h under {include_dir}")

    # Same header layouts ggml-vulkan-types.h accepts via __has_include.
    spirv_hpp = None
    for parts in (("spirv", "unified1", "spirv.hpp"), ("spirv-headers", "spirv.hpp"), ("spirv.hpp",)):
        cur: Path | None = include_dir
        for part in parts:
            cur = _find_child_ci(cur, part) if cur and cur.is_dir() else None
        if cur and cur.is_file():
            spirv_hpp = cur
            break
    if spirv_hpp is None:
        raise ValueError(
            f"VULKAN_SDK missing spirv.hpp (spirv/unified1, spirv-headers or top level) "
            f"under {include_dir}"
        )

    spirv_headers_dir = None
    candidates = (
        root / "share" / "cmake" / "SPIRV-Headers",
        root / "lib" / "cmake" / "SPIRV-Headers",
        root / "Lib" / "cmake" / "SPIRV-Headers",
        root / "cmake" / "SPIRV-Headers",
    )
    for cand in candidates:
        if cand.is_dir() and (
            (cand / "SPIRV-HeadersConfig.cmake").is_file()
            or (cand / "spirv-headers-config.cmake").is_file()
        ):
            spirv_headers_dir = cand
            break

    return VulkanSdkLayout(
        root=root,
        bin_dir=bin_dir,
        lib_dir=lib_dir,
        include_dir=include_dir,
        glslc=glslc,
        vulkan_lib=vulkan_lib,
        spirv_headers_dir=spirv_headers_dir,
    )


def ensure_spirv_headers_dir(layout: VulkanSdkLayout, scratch_dir: Path) -> Path:
    """Return an existing SDK SPIRV-Headers CMake config dir, or write a verified shim."""
    if layout.spirv_headers_dir is not None:
        return layout.spirv_headers_dir
    shim_dir = Path(scratch_dir) / "SPIRV-Headers"
    shim_dir.mkdir(parents=True, exist_ok=True)
    inc = layout.include_dir.as_posix().replace('"', "")
    content = (
        "# Generated from verified Windows Vulkan SDK Include directory.\n"
        "if(NOT TARGET SPIRV-Headers::SPIRV-Headers)\n"
        "    add_library(SPIRV-Headers::SPIRV-Headers INTERFACE IMPORTED)\n"
        "    set_target_properties(SPIRV-Headers::SPIRV-Headers PROPERTIES\n"
        f'        INTERFACE_INCLUDE_DIRECTORIES "{inc}"\n'
        "    )\n"
        "endif()\n"
        "set(SPIRV-Headers_FOUND TRUE)\n"
    )
    (shim_dir / "SPIRV-HeadersConfig.cmake").write_text(
        content, encoding="utf-8", newline="\n"
    )
    return shim_dir


def download_and_verify_file(
    url: str,
    dest: Path,
    *,
    expected_sha256: str,
    allowed_hosts: frozenset[str],
    max_bytes: int = MAX_SDK_INSTALLER_BYTES,
    timeout: int = 300,
) -> int:
    """Download a file from an allowlisted HTTPS host and verify its SHA-256."""
    validated = validate_https_url(url, allowed_hosts=allowed_hosts)
    expected = expected_sha256.lower()
    if not re.fullmatch(r"[0-9a-f]{64}", expected):
        raise ValueError(f"invalid expected SHA-256: {expected_sha256!r}")
    opener = _https_opener()
    digest = hashlib.sha256()
    size = 0
    try:
        with opener.open(validated, timeout=timeout) as resp, open(dest, "wb") as out:
            while chunk := resp.read(CHUNK_BYTES):
                size += len(chunk)
                if size > max_bytes:
                    raise ValueError(f"download exceeded maximum allowed size ({max_bytes} bytes)")
                digest.update(chunk)
                out.write(chunk)
        got = digest.hexdigest()
        if size == 0 or got != expected:
            raise ValueError(f"SHA-256 mismatch for {validated}: got {got}, expected {expected}")
    except Exception:
        dest.unlink(missing_ok=True)
        raise
    return size


def install_verified_vulkan_sdk(
    root: Path | str,
    *,
    version: str = VULKAN_SDK_VERSION,
    expected_sha256: str = VULKAN_SDK_SHA256,
    repo_root: Path | None = None,
    platform_name: str | None = None,
) -> VulkanSdkLayout:
    """Download, SHA-256-verify, and silently install the pinned Windows Vulkan SDK."""
    plat = sys.platform if platform_name is None else platform_name
    if plat != "win32":
        raise ValueError(f"Windows Vulkan SDK installation is Windows-only (got {plat})")
    target = Path(root)
    if not target.is_absolute():
        raise ValueError(f"SDK install root must be absolute: {target}")
    if target.is_symlink():
        raise ValueError(f"SDK install root must not be a symlink: {target}")
    if repo_root is not None:
        resolved_repo = repo_root.resolve()
        if _is_within(target, resolved_repo) or _is_within(resolved_repo, target):
            raise ValueError(f"SDK install root ({target}) must not overlap repo ({resolved_repo})")

    filename = f"vulkansdk-windows-X64-{version}.exe"
    installer_url = f"https://sdk.lunarg.com/sdk/download/{version}/windows/{filename}"
    manifest_url = f"https://sdk.lunarg.com/sdk/sha/{version}/windows/vulkan_sdk.exe.json"
    validate_https_url(installer_url, allowed_hosts=ALLOWED_SDK_HOSTS)
    validate_https_url(manifest_url, allowed_hosts=ALLOWED_SDK_HOSTS)

    if target.is_dir():
        try:
            layout = verify_vulkan_sdk(target, repo_root=repo_root)
            subprocess.run(
                [str(layout.glslc), "--version"],
                check=True,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=30,
            )
            print(f"ok: verified existing Vulkan SDK at {layout.root}", flush=True)
            return layout
        except (ValueError, OSError, subprocess.SubprocessError):
            pass

    opener = _https_opener()
    with opener.open(manifest_url, timeout=60) as resp:
        manifest_bytes = resp.read(65536)
    verify_lunarg_manifest(
        manifest_bytes,
        expected_version=version,
        expected_file=filename,
        expected_sha256=expected_sha256,
    )
    print(f"ok: LunarG SHA manifest matches pinned {filename}", flush=True)

    with tempfile.TemporaryDirectory(prefix="melstride-vksdk-", ignore_cleanup_errors=True) as tmp:
        installer = Path(tmp) / filename
        nbytes = download_and_verify_file(
            installer_url,
            installer,
            expected_sha256=expected_sha256,
            allowed_hosts=ALLOWED_SDK_HOSTS,
        )
        print(f"ok: verified {filename} ({nbytes} bytes, sha256={expected_sha256})", flush=True)
        cmd = [
            str(installer),
            "--root",
            str(target),
            "--accept-licenses",
            "--default-answer",
            "--confirm-command",
            "install",
        ]
        done = subprocess.run(cmd, check=False, stdin=subprocess.DEVNULL, timeout=1800)
        if done.returncode:
            raise RuntimeError(f"Vulkan SDK installer failed with exit code {done.returncode}")

    layout = verify_vulkan_sdk(target, repo_root=repo_root)
    ver_run = subprocess.run(
        [str(layout.glslc), "--version"],
        check=False,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=30,
    )
    if ver_run.returncode:
        raise RuntimeError(f"glslc --version failed: {ver_run.stderr.strip()}")
    print(f"ok: installed Vulkan SDK {version} at {layout.root}", flush=True)
    return layout


def _read_cstring(data: bytes, offset: int, limit: int = 260) -> str:
    if offset < 0 or offset >= len(data):
        raise ValueError(f"PE string offset out of bounds: {offset}")
    end = data.find(b"\0", offset, min(len(data), offset + limit))
    if end == -1:
        raise ValueError(f"unterminated PE import name at offset {offset}")
    raw = data[offset:end]
    if not raw:
        raise ValueError(f"empty PE import name at offset {offset}")
    return raw.decode("ascii")


def parse_pe64_imports(source: Path | bytes) -> tuple[list[str], list[str]]:
    """Parse an x86_64 PE32+ executable and return (regular_dlls, delay_dlls)."""
    data = source.read_bytes() if isinstance(source, Path) else bytes(source)
    if len(data) < 0x40 or data[:2] != b"MZ":
        raise ValueError("not a PE executable (missing MZ header)")
    pe_off = struct.unpack_from("<I", data, 0x3C)[0]
    if pe_off + 24 > len(data) or data[pe_off : pe_off + 4] != b"PE\0\0":
        raise ValueError("not a PE executable (missing PE signature)")

    machine, num_sections, _, _, _, opt_size, _ = struct.unpack_from(
        "<HHIIIHH", data, pe_off + 4
    )
    if machine != 0x8664:
        raise ValueError(f"not an x86_64 PE executable (machine=0x{machine:04x})")

    opt_off = pe_off + 24
    if opt_size < 112 or opt_off + opt_size > len(data):
        raise ValueError("truncated PE optional header")
    magic = struct.unpack_from("<H", data, opt_off)[0]
    if magic != 0x20B:
        raise ValueError(f"not a PE32+ (64-bit) executable (optional magic=0x{magic:04x})")

    image_base = struct.unpack_from("<Q", data, opt_off + 24)[0]
    num_rvas = struct.unpack_from("<I", data, opt_off + 108)[0]
    dd_off = opt_off + 112
    if dd_off + num_rvas * 8 > opt_off + opt_size:
        raise ValueError("PE data directories exceed optional header")

    sec_off = opt_off + opt_size
    if sec_off + num_sections * 40 > len(data):
        raise ValueError("truncated PE section table")

    sections: list[tuple[int, int, int, int]] = []
    for i in range(num_sections):
        entry_off = sec_off + i * 40
        vsize, vaddr, raw_size, raw_ptr = struct.unpack_from("<IIII", data, entry_off + 8)
        sections.append((vaddr, vsize, raw_ptr, raw_size))

    def rva_to_offset(rva: int) -> int:
        for vaddr, vsize, raw_ptr, raw_size in sections:
            span = max(vsize, raw_size)
            if vaddr <= rva < vaddr + span:
                delta = rva - vaddr
                if delta >= raw_size or raw_ptr + delta >= len(data):
                    raise ValueError(f"RVA 0x{rva:x} outside raw section data")
                return raw_ptr + delta
        raise ValueError(f"RVA 0x{rva:x} not mapped by any PE section")

    def data_dir(index: int) -> tuple[int, int]:
        if index >= num_rvas:
            return (0, 0)
        return struct.unpack_from("<II", data, dd_off + index * 8)

    regular: list[str] = []
    imp_rva, _ = data_dir(1)  # IMAGE_DIRECTORY_ENTRY_IMPORT
    if imp_rva:
        cur = rva_to_offset(imp_rva)
        seen: set[str] = set()
        while cur + 20 <= len(data):
            orig_thunk, ts, fwd, name_rva, first_thunk = struct.unpack_from("<IIIII", data, cur)
            if orig_thunk == 0 and ts == 0 and fwd == 0 and name_rva == 0 and first_thunk == 0:
                break
            name = _read_cstring(data, rva_to_offset(name_rva))
            key = name.lower()
            if key not in seen:
                seen.add(key)
                regular.append(name)
            cur += 20

    delay: list[str] = []
    delay_rva, _ = data_dir(13)  # IMAGE_DIRECTORY_ENTRY_DELAY_IMPORT
    if delay_rva:
        cur = rva_to_offset(delay_rva)
        seen_d: set[str] = set()
        while cur + 32 <= len(data):
            fields = struct.unpack_from("<IIIIIIII", data, cur)
            if all(v == 0 for v in fields):
                break
            attrs, name_field = fields[0], fields[1]
            # Bit 0 (dlattrRva) means RVA; otherwise VA relative to image_base.
            name_rva = name_field if (attrs & 1) else (name_field - image_base)
            name = _read_cstring(data, rva_to_offset(int(name_rva)))
            key = name.lower()
            if key not in seen_d:
                seen_d.add(key)
                delay.append(name)
            cur += 32

    return regular, delay


def _is_allowed_system_dll(name_lower: str) -> bool:
    if name_lower in ALLOWED_WINDOWS_SYSTEM_DLLS:
        return True
    if API_SET_DLL_RE.fullmatch(name_lower) and "-debug-" not in name_lower:
        return True
    return False


def verify_windows_pe_imports(path: Path | str, *, role: str) -> list[str]:
    """Audit PE32+ x86_64 imports for role in {'cli', 'cpu_runner', 'vulkan_runner'}."""
    if role not in ("cli", "cpu_runner", "vulkan_runner"):
        raise ValueError(f"unknown PE audit role: {role!r}")
    p = Path(path)
    regular, delay = parse_pe64_imports(p)
    all_dlls = regular + delay
    if not all_dlls:
        raise ValueError(f"{p.name}: PE import table is empty")

    lower_set = {d.lower() for d in all_dlls}
    for dll in all_dlls:
        dl = dll.lower()
        for pat, desc in FORBIDDEN_DLL_PATTERNS:
            if pat.fullmatch(dl):
                raise ValueError(f"{p.name}: imports disallowed {desc}: {dll}")

    has_vulkan = any("vulkan" in d for d in lower_set)
    if role in ("cli", "cpu_runner"):
        if has_vulkan:
            vk = sorted(d for d in all_dlls if "vulkan" in d.lower())
            raise ValueError(f"{p.name} ({role}): unexpectedly imports Vulkan DLL(s): {vk}")
        disallowed = [d for d in all_dlls if not _is_allowed_system_dll(d.lower())]
        if disallowed:
            raise ValueError(
                f"{p.name} ({role}): imports non-system / unapproved DLL(s): {disallowed}"
            )
    else:
        if VULKAN_LOADER_DLL not in lower_set:
            raise ValueError(
                f"{p.name} ({role}): missing required {VULKAN_LOADER_DLL} import (found {all_dlls})"
            )
        disallowed = [
            d
            for d in all_dlls
            if d.lower() != VULKAN_LOADER_DLL and not _is_allowed_system_dll(d.lower())
        ]
        if disallowed:
            raise ValueError(
                f"{p.name} ({role}): imports non-system / SDK-only DLL(s): {disallowed}"
            )
    return all_dlls


def sha256_file(path: Path) -> tuple[str, int]:
    """Stream-hash a regular non-symlink file, returning (hex_digest, byte_size)."""
    if path.is_symlink():
        raise ValueError(f"{path}: must not be a symlink")
    info = path.stat()
    if not stat.S_ISREG(info.st_mode):
        raise ValueError(f"{path}: not a regular file")
    if not 0 < info.st_size <= MAX_RUNNER_BYTES:
        raise ValueError(f"{path}: size {info.st_size} must be between 1 byte and 1 GiB")
    digest = hashlib.sha256()
    size = 0
    with open(path, "rb") as f:
        while chunk := f.read(CHUNK_BYTES):
            digest.update(chunk)
            size += len(chunk)
    if size != info.st_size:
        raise ValueError(f"{path}: changed while reading")
    return digest.hexdigest(), size


def build_windows_gpu_catalog(
    runner_path: Path | str,
    *,
    version: str,
    base_url: str | None = None,
) -> list[dict]:
    """Build the pinned Windows x86_64 GPU backend catalog entry."""
    if not version or not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+(?:[-+][0-9A-Za-z.+-]+)?", version):
        raise ValueError(f"invalid engine version: {version!r}")
    path = Path(runner_path)
    verify_windows_pe_imports(path, role="vulkan_runner")
    digest, size = sha256_file(path)
    if base_url is not None:
        clean_base = validate_https_url(base_url)
        source = f"{clean_base}/{WINDOWS_VULKAN_RUNNER_BIN}"
    else:
        resolved = path.resolve(strict=True)
        source = str(resolved)
    return [
        {
            "engine": version,
            "os": "windows",
            "arch": "x86_64",
            "runners": {
                WINDOWS_VULKAN_RUNNER_KEY: {
                    "source": source,
                    "bytes": size,
                    "sha256": digest,
                }
            },
        }
    ]


def check_no_leaks(
    text: str,
    *,
    forbidden_paths: tuple[Path | str, ...] = (),
    label: str = "artifact",
    check_local_paths: bool = True,
) -> None:
    """Reject credentials, build paths, or SDK paths in release metadata/notices."""
    for pat in CREDENTIAL_PATTERNS:
        if pat.search(text):
            raise ValueError(f"{label}: contains credential-like pattern ({pat.pattern})")
    if check_local_paths:
        for pat in LOCAL_PATH_PATTERNS:
            if pat.search(text):
                raise ValueError(f"{label}: contains local filesystem path ({pat.pattern})")
    lowered = text.lower()
    for raw in forbidden_paths:
        if not raw:
            continue
        p = Path(raw)
        forms = {str(raw), str(p), p.as_posix()}
        for form in forms:
            cleaned = form.strip()
            if len(cleaned) >= 4 and cleaned.lower() in lowered:
                raise ValueError(f"{label}: leaks local/build path {cleaned!r}")


STATUS_DLL_NOT_FOUND = (0xC0000135, -1073741515)


def check_binary_no_paths(path: Path | str, forbidden_paths: tuple[Path | str, ...], *, label: str) -> None:
    """Reject an executable that embeds a build/SDK directory (ASCII, either slash)."""
    data = Path(path).read_bytes().lower()
    for raw in forbidden_paths:
        if not raw or len(str(raw)) < 4:
            continue
        text = str(raw)
        for form in {text, text.replace("\\", "/"), text.replace("/", "\\")}:
            if form.lower().encode("utf-8", "replace") in data:
                raise ValueError(f"{label}: embeds local/build path {form!r}")


def verify_release_catalog(
    catalog_text: str,
    *,
    expected_version: str,
    expected_runner_path: Path | None = None,
    expected_base_url: str | None = None,
    forbidden_paths: tuple[Path | str, ...] = (),
) -> list[dict]:
    """Validate a Windows release GPU catalog JSON against the cross-agent contract."""
    check_no_leaks(catalog_text, forbidden_paths=forbidden_paths, label="windows catalog")
    data = json.loads(catalog_text)
    if not isinstance(data, list) or len(data) != 1 or not isinstance(data[0], dict):
        raise ValueError("windows catalog must be a 1-element JSON array")
    entry = data[0]
    if set(entry.keys()) != {"engine", "os", "arch", "runners"}:
        raise ValueError(f"unexpected catalog fields: {sorted(entry.keys())}")
    if entry["engine"] != expected_version:
        raise ValueError(
            f"catalog engine {entry['engine']!r} != expected {expected_version!r}"
        )
    if entry["os"] != "windows" or entry["arch"] != "x86_64":
        raise ValueError(
            f"catalog platform {entry['os']}/{entry['arch']} != windows/x86_64"
        )
    runners = entry["runners"]
    if not isinstance(runners, dict) or set(runners.keys()) != {WINDOWS_VULKAN_RUNNER_KEY}:
        raise ValueError(
            f"catalog runners must contain only {WINDOWS_VULKAN_RUNNER_KEY!r}, got {runners!r}"
        )
    pkg = runners[WINDOWS_VULKAN_RUNNER_KEY]
    if not isinstance(pkg, dict) or set(pkg.keys()) != {"source", "bytes", "sha256"}:
        raise ValueError(f"unexpected package fields: {pkg!r}")
    src = validate_https_url(pkg["source"])
    if not src.endswith(f"/{WINDOWS_VULKAN_RUNNER_BIN}"):
        raise ValueError(f"catalog source must end with /{WINDOWS_VULKAN_RUNNER_BIN}: {src}")
    if expected_base_url is not None:
        want_src = f"{validate_https_url(expected_base_url)}/{WINDOWS_VULKAN_RUNNER_BIN}"
        if src != want_src:
            raise ValueError(f"catalog source {src!r} != expected {want_src!r}")
    size = pkg["bytes"]
    sha = pkg["sha256"]
    if not isinstance(size, int) or isinstance(size, bool) or not 0 < size <= MAX_RUNNER_BYTES:
        raise ValueError(f"invalid catalog runner bytes: {size!r}")
    if not isinstance(sha, str) or not re.fullmatch(r"[0-9a-f]{64}", sha):
        raise ValueError(f"invalid catalog runner sha256: {sha!r}")

    if expected_runner_path is not None:
        actual_sha, actual_size = sha256_file(expected_runner_path)
        if actual_size != size or actual_sha != sha:
            raise ValueError(
                f"catalog pin ({size} bytes, {sha}) does not match "
                f"{expected_runner_path.name} ({actual_size} bytes, {actual_sha})"
            )
    return data


def format_catalog_json(catalog: list[dict]) -> str:
    return json.dumps(catalog, indent=2) + "\n"


def _cli() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_sdk = sub.add_parser("install-sdk", help="Download, verify, and install pinned Vulkan SDK")
    p_sdk.add_argument("--root", required=True, help="Absolute destination directory")
    p_sdk.add_argument("--version", default=VULKAN_SDK_VERSION)
    p_sdk.add_argument("--sha256", default=VULKAN_SDK_SHA256)

    p_pe = sub.add_parser("verify-pe", help="Audit PE32+ x86_64 DLL imports")
    p_pe.add_argument("--role", required=True, choices=("cli", "cpu_runner", "vulkan_runner"))
    p_pe.add_argument("exe", type=Path)

    p_cat = sub.add_parser("verify-catalog", help="Validate Windows GPU release catalog JSON")
    p_cat.add_argument("--version", required=True)
    p_cat.add_argument("--runner", type=Path)
    p_cat.add_argument("--base-url")
    p_cat.add_argument("catalog", type=Path)

    args = parser.parse_args()
    repo_root = Path(__file__).resolve().parent.parent
    try:
        if args.cmd == "install-sdk":
            install_verified_vulkan_sdk(
                args.root,
                version=args.version,
                expected_sha256=args.sha256,
                repo_root=repo_root,
            )
        elif args.cmd == "verify-pe":
            dlls = verify_windows_pe_imports(args.exe, role=args.role)
            print(f"ok: {args.exe.name} ({args.role}) imports {len(dlls)} approved DLL(s)")
        elif args.cmd == "verify-catalog":
            text = args.catalog.read_text(encoding="utf-8")
            verify_release_catalog(
                text,
                expected_version=args.version,
                expected_runner_path=args.runner,
                expected_base_url=args.base_url,
            )
            print(f"ok: verified {args.catalog.name}")
    except (OSError, ValueError, RuntimeError) as err:
        sys.exit(f"native_windows_vulkan: {err}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())
