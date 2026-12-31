"""Unit and integration tests for Windows Vulkan native packaging, smoke checks, and workflow.

Run with: python3 -B -m unittest scripts/test_native_windows.py -v
Works offline on Linux, macOS, and Windows (no Windows host or network required).
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import stat
import struct
import sys
import tempfile
import unittest
import urllib.error
import zipfile
from pathlib import Path
from unittest import mock

SCRIPTS = Path(__file__).resolve().parent
ROOT = SCRIPTS.parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import native_package  # noqa: E402
import native_smoke  # noqa: E402
import native_windows_vulkan as winvk  # noqa: E402


def build_pe64(
    imports: list[str],
    *,
    delay_imports: list[str] = (),
    machine: int = 0x8664,
    opt_magic: int = 0x20B,
    extra_payload: bytes = b"",
    delay_use_rva: bool = True,
) -> bytes:
    """Build a minimal, valid PE32+ binary with regular and optional delay-load imports."""
    pe_off = 0x80
    image_base = 0x140000000
    num_rvas = 16
    opt_size = 112 + num_rvas * 8  # 240 bytes
    sec_rva = 0x1000
    sec_raw_ptr = 0x200

    # Layout inside .rdata section:
    # [regular import descriptors][delay import descriptors][ASCII DLL names][extra_payload]
    reg_desc_size = (len(imports) + 1) * 20 if imports else 0
    delay_desc_size = (len(delay_imports) + 1) * 32 if delay_imports else 0
    names_base_rel = reg_desc_size + delay_desc_size

    names_blob = bytearray()
    reg_name_rvas: list[int] = []
    for dll in imports:
        reg_name_rvas.append(sec_rva + names_base_rel + len(names_blob))
        names_blob.extend(dll.encode("ascii") + b"\0")

    delay_name_rvas: list[int] = []
    for dll in delay_imports:
        delay_name_rvas.append(sec_rva + names_base_rel + len(names_blob))
        names_blob.extend(dll.encode("ascii") + b"\0")

    sec_data = bytearray()
    if imports:
        for rva in reg_name_rvas:
            sec_data.extend(struct.pack("<IIIII", 0, 0, 0, rva, 0))
        sec_data.extend(b"\0" * 20)
    if delay_imports:
        attrs = 1 if delay_use_rva else 0
        for rva in delay_name_rvas:
            name_field = rva if delay_use_rva else (image_base + rva)
            sec_data.extend(struct.pack("<IIIIIIII", attrs, name_field & 0xFFFFFFFF, 0, 0, 0, 0, 0, 0))
        sec_data.extend(b"\0" * 32)
    sec_data.extend(names_blob)
    sec_data.extend(extra_payload)
    if len(sec_data) < 0x200:
        sec_data.extend(b"\0" * (0x200 - len(sec_data)))

    buf = bytearray(sec_raw_ptr + len(sec_data))
    buf[0:2] = b"MZ"
    struct.pack_into("<I", buf, 0x3C, pe_off)
    buf[pe_off : pe_off + 4] = b"PE\0\0"
    struct.pack_into("<HHIIIHH", buf, pe_off + 4, machine, 1, 0, 0, 0, opt_size, 0x0022)

    opt_off = pe_off + 24
    struct.pack_into("<H", buf, opt_off, opt_magic)
    struct.pack_into("<Q", buf, opt_off + 24, image_base)
    struct.pack_into("<I", buf, opt_off + 108, num_rvas)

    dd_off = opt_off + 112
    if imports:
        struct.pack_into("<II", buf, dd_off + 1 * 8, sec_rva, reg_desc_size)
    if delay_imports:
        struct.pack_into("<II", buf, dd_off + 13 * 8, sec_rva + reg_desc_size, delay_desc_size)

    sec_hdr = opt_off + opt_size
    buf[sec_hdr : sec_hdr + 8] = b".rdata\0\0"
    struct.pack_into("<IIII", buf, sec_hdr + 8, len(sec_data), sec_rva, len(sec_data), sec_raw_ptr)
    buf[sec_raw_ptr : sec_raw_ptr + len(sec_data)] = sec_data
    return bytes(buf)


def create_fake_vulkan_sdk(root: Path, *, with_spirv_cmake: bool = False, lowercase: bool = False) -> Path:
    bname = "bin" if lowercase else "Bin"
    lname = "lib" if lowercase else "Lib"
    iname = "include" if lowercase else "Include"
    (root / bname).mkdir(parents=True, exist_ok=True)
    (root / lname).mkdir(parents=True, exist_ok=True)
    (root / iname / "vulkan").mkdir(parents=True, exist_ok=True)
    (root / iname / "spirv" / "unified1").mkdir(parents=True, exist_ok=True)
    (root / bname / "glslc.exe").write_bytes(b"fake glslc")
    (root / lname / "vulkan-1.lib").write_bytes(b"fake import lib")
    (root / iname / "vulkan" / "vulkan.h").write_text("/* vulkan.h */\n", encoding="utf-8")
    (root / iname / "spirv" / "unified1" / "spirv.hpp").write_text("// spirv.hpp\n", encoding="utf-8")
    if with_spirv_cmake:
        cfg = root / "share" / "cmake" / "SPIRV-Headers"
        cfg.mkdir(parents=True, exist_ok=True)
        (cfg / "SPIRV-HeadersConfig.cmake").write_text("# sdk spirv config\n", encoding="utf-8")
    return root


class WindowsPeAuditTest(unittest.TestCase):
    def setUp(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.dir = Path(td.name)

    def test_parse_regular_and_delay_imports(self):
        raw = build_pe64(
            ["KERNEL32.dll", "VCRUNTIME140.dll", "api-ms-win-crt-runtime-l1-1-0.dll"],
            delay_imports=["bcryptprimitives.dll"],
        )
        reg, delay = winvk.parse_pe64_imports(raw)
        self.assertEqual(reg, ["KERNEL32.dll", "VCRUNTIME140.dll", "api-ms-win-crt-runtime-l1-1-0.dll"])
        self.assertEqual(delay, ["bcryptprimitives.dll"])

    def test_rejects_bad_pe_headers_and_wrong_arch(self):
        for bad in (
            b"",
            b"not a pe",
            build_pe64(["KERNEL32.dll"], machine=0x014C),  # x86 32-bit
            build_pe64(["KERNEL32.dll"], machine=0xAA64),  # ARM64
            build_pe64(["KERNEL32.dll"], opt_magic=0x10B),  # PE32 instead of PE32+
        ):
            with self.assertRaises(ValueError):
                winvk.parse_pe64_imports(bad)

    def test_cpu_and_cli_roles_enforce_isolation(self):
        good = self.dir / "melstride.exe"
        good.write_bytes(
            build_pe64([
                "KERNEL32.dll",
                "ADVAPI32.dll",
                "WS2_32.dll",
                "bcrypt.dll",
                "WTSAPI32.dll",
                "VCRUNTIME140.dll",
                "api-ms-win-crt-heap-l1-1-0.dll",
            ])
        )
        for role in ("cli", "cpu_runner"):
            dlls = winvk.verify_windows_pe_imports(good, role=role)
            self.assertIn("KERNEL32.dll", dlls)

        # Importing vulkan-1.dll (regular or delay-loaded) must fail for CLI and CPU runner.
        for bad_imports, bad_delay in (
            (["KERNEL32.dll", "vulkan-1.dll"], []),
            (["KERNEL32.dll"], ["vulkan-1.dll"]),
            (["KERNEL32.dll", "ucrtbased.dll"], []),
            (["KERNEL32.dll", "vcruntime140d.dll"], []),
            (["KERNEL32.dll", "vcomp140.dll"], []),
            (["KERNEL32.dll", "shaderc_shared.dll"], []),
            (["KERNEL32.dll", "unknown_vendor.dll"], []),
            ([], []),
        ):
            bad = self.dir / "bad.exe"
            bad.write_bytes(build_pe64(bad_imports, delay_imports=bad_delay))
            for role in ("cli", "cpu_runner"):
                with self.subTest(role=role, imports=bad_imports, delay=bad_delay):
                    with self.assertRaises(ValueError):
                        winvk.verify_windows_pe_imports(bad, role=role)

    def test_vulkan_runner_role_requires_vulkan_loader_only(self):
        good_vk = self.dir / "melstride-runner-transcribe-vulkan.exe"
        good_vk.write_bytes(
            build_pe64([
                "KERNEL32.dll",
                "ADVAPI32.dll",
                "VCRUNTIME140.dll",
                "MSVCP140.dll",
                "vulkan-1.dll",
                "api-ms-win-crt-runtime-l1-1-0.dll",
            ])
        )
        dlls = winvk.verify_windows_pe_imports(good_vk, role="vulkan_runner")
        self.assertIn("vulkan-1.dll", dlls)

        for bad_imports in (
            ["KERNEL32.dll", "ADVAPI32.dll"],  # missing vulkan-1.dll
            ["KERNEL32.dll", "vulkan-1.dll", "shaderc_shared.dll"],
            ["KERNEL32.dll", "vulkan-1.dll", "VkLayer_khronos_validation.dll"],
            ["KERNEL32.dll", "vulkan-1.dll", "vcomp140.dll"],
            ["KERNEL32.dll", "vulkan-1.dll", "msvcp140d.dll"],
        ):
            bad = self.dir / "bad_vk.exe"
            bad.write_bytes(build_pe64(bad_imports))
            with self.subTest(imports=bad_imports):
                with self.assertRaises(ValueError):
                    winvk.verify_windows_pe_imports(bad, role="vulkan_runner")


class VulkanSdkAndCatalogTest(unittest.TestCase):
    def setUp(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.dir = Path(td.name).resolve()

    def test_url_and_lunarg_manifest_guards(self):
        self.assertEqual(
            winvk.validate_https_url(
                "https://sdk.lunarg.com/sdk/download/1.4.370.0/windows/file.exe/",
                allowed_hosts=winvk.ALLOWED_SDK_HOSTS,
            ),
            "https://sdk.lunarg.com/sdk/download/1.4.370.0/windows/file.exe",
        )
        for bad_url in (
            "http://sdk.lunarg.com/file.exe",
            "https://evil.example.com/file.exe",
            "https://user:pass@sdk.lunarg.com/file.exe",
            "https://sdk.lunarg.com/file.exe?x=1",
            "https://sdk.lunarg.com/file.exe#frag",
        ):
            with self.subTest(url=bad_url), self.assertRaises(ValueError):
                winvk.validate_https_url(bad_url, allowed_hosts=winvk.ALLOWED_SDK_HOSTS)

        good_manifest = json.dumps({
            "version": winvk.VULKAN_SDK_VERSION,
            "platform": "windows",
            "file": winvk.VULKAN_SDK_FILENAME,
            "sha": winvk.VULKAN_SDK_SHA256,
        }).encode("utf-8")
        self.assertEqual(winvk.verify_lunarg_manifest(good_manifest)["sha"], winvk.VULKAN_SDK_SHA256)

        for mutate in (
            {"version": "1.0.0.0"},
            {"platform": "linux"},
            {"file": "other.exe"},
            {"sha": "0" * 64},
            {"sha": "not-hex"},
        ):
            bad = json.loads(good_manifest)
            bad.update(mutate)
            with self.subTest(mutate=mutate), self.assertRaises(ValueError):
                winvk.verify_lunarg_manifest(json.dumps(bad).encode("utf-8"))

    def test_download_verify_rejects_mismatch_and_deletes_file(self):
        payload = b"fake-installer-bytes"
        expected_sha = hashlib.sha256(payload).hexdigest()
        dest = self.dir / "installer.exe"

        class FakeResp(io.BytesIO):
            def __enter__(self):
                return self
            def __exit__(self, *args):
                return False

        class FakeOpener:
            def open(self, url, timeout=None):
                return FakeResp(payload)

        with mock.patch.object(winvk, "_https_opener", return_value=FakeOpener()):
            size = winvk.download_and_verify_file(
                winvk.VULKAN_SDK_URL,
                dest,
                expected_sha256=expected_sha,
                allowed_hosts=winvk.ALLOWED_SDK_HOSTS,
            )
            self.assertEqual(size, len(payload))
            self.assertTrue(dest.is_file())

            dest.unlink()
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                winvk.download_and_verify_file(
                    winvk.VULKAN_SDK_URL,
                    dest,
                    expected_sha256="f" * 64,
                    allowed_hosts=winvk.ALLOWED_SDK_HOSTS,
                )
            self.assertFalse(dest.exists())

            with self.assertRaisesRegex(ValueError, "maximum allowed size"):
                winvk.download_and_verify_file(
                    winvk.VULKAN_SDK_URL,
                    dest,
                    expected_sha256=expected_sha,
                    allowed_hosts=winvk.ALLOWED_SDK_HOSTS,
                    max_bytes=5,
                )
            self.assertFalse(dest.exists())

    def test_https_opener_sets_user_agent_for_manifest_and_installer(self):
        opener = winvk._https_opener()
        self.assertEqual(opener.addheaders, [("User-Agent", winvk.HTTP_USER_AGENT)])
        self.assertNotIn("python-urllib", winvk.HTTP_USER_AGENT.lower())
        self.assertTrue(any(isinstance(h, winvk._HttpsOnlyRedirectHandler) for h in opener.handlers))

        payload = b"MZfake-installer"
        payload_sha = hashlib.sha256(payload).hexdigest()
        manifest = json.dumps({
            "version": winvk.VULKAN_SDK_VERSION,
            "platform": "windows",
            "file": winvk.VULKAN_SDK_FILENAME,
            "sha": payload_sha,
        }).encode("utf-8")
        sdk_root = self.dir / "VulkanSDK" / winvk.VULKAN_SDK_VERSION
        seen: list[tuple[str, str | None]] = []

        class FakeResp(io.BytesIO):
            code = 200
            msg = "OK"

            def info(self):
                return {}

            def __enter__(self):
                return self
            def __exit__(self, *args):
                return False

        def fake_https_open(_handler, req):
            seen.append((req.full_url, req.get_header("User-agent")))
            if req.full_url == winvk.VULKAN_SDK_SHA_JSON_URL:
                return FakeResp(manifest)
            if req.full_url == winvk.VULKAN_SDK_URL:
                return FakeResp(payload)
            raise AssertionError(f"unexpected URL: {req.full_url}")

        def fake_run(cmd, **kwargs):
            if Path(cmd[0]).name == winvk.VULKAN_SDK_FILENAME:
                create_fake_vulkan_sdk(sdk_root)
            return mock.Mock(returncode=0, stdout="shaderc\n", stderr="")

        with mock.patch.object(
            winvk.urllib.request.HTTPSHandler, "https_open", fake_https_open
        ), mock.patch.object(winvk.subprocess, "run", side_effect=fake_run):
            layout = winvk.install_verified_vulkan_sdk(
                sdk_root, expected_sha256=payload_sha, repo_root=ROOT, platform_name="win32"
            )
        self.assertEqual(layout.root, sdk_root.resolve())
        self.assertEqual(
            seen,
            [
                (winvk.VULKAN_SDK_SHA_JSON_URL, winvk.HTTP_USER_AGENT),
                (winvk.VULKAN_SDK_URL, winvk.HTTP_USER_AGENT),
            ],
        )

    def test_install_sdk_guards(self):
        with self.assertRaisesRegex(ValueError, "Windows-only"):
            winvk.install_verified_vulkan_sdk(self.dir / "sdk", platform_name="linux")
        with self.assertRaisesRegex(ValueError, "absolute"):
            winvk.install_verified_vulkan_sdk("relative/sdk", platform_name="win32")
        with self.assertRaisesRegex(ValueError, "overlap repo"):
            winvk.install_verified_vulkan_sdk(ROOT / "sdk", repo_root=ROOT, platform_name="win32")

    def test_verify_vulkan_sdk_and_spirv_shim(self):
        sdk_dir = create_fake_vulkan_sdk(self.dir / "vksdk-no-cmake", with_spirv_cmake=False)
        layout = winvk.verify_vulkan_sdk(sdk_dir, repo_root=ROOT)
        self.assertIsNone(layout.spirv_headers_dir)
        shim_dir = winvk.ensure_spirv_headers_dir(layout, self.dir / "scratch")
        cfg = (shim_dir / "SPIRV-HeadersConfig.cmake").read_text(encoding="utf-8")
        self.assertIn("SPIRV-Headers::SPIRV-Headers", cfg)
        self.assertIn(layout.include_dir.as_posix(), cfg)

        sdk_with_cfg = create_fake_vulkan_sdk(
            self.dir / "vksdk-with-cmake", with_spirv_cmake=True, lowercase=True
        )
        layout2 = winvk.verify_vulkan_sdk(sdk_with_cfg, repo_root=ROOT)
        self.assertEqual(layout2.spirv_headers_dir, sdk_with_cfg / "share" / "cmake" / "SPIRV-Headers")
        self.assertEqual(winvk.ensure_spirv_headers_dir(layout2, self.dir / "scratch2"), layout2.spirv_headers_dir)

        # Missing spirv.hpp must fail closed.
        (sdk_dir / "Include" / "spirv" / "unified1" / "spirv.hpp").unlink()
        with self.assertRaisesRegex(ValueError, "spirv.hpp"):
            winvk.verify_vulkan_sdk(sdk_dir, repo_root=ROOT)

        # Symlink SDK root must fail closed.
        link = self.dir / "sdk-link"
        link.symlink_to(sdk_with_cfg)
        with self.assertRaisesRegex(ValueError, "symlink"):
            winvk.verify_vulkan_sdk(link, repo_root=ROOT)

    def test_spirv_header_layouts_and_binary_path_scan(self):
        # ggml-vulkan accepts spirv/unified1, spirv-headers/ or a top-level spirv.hpp.
        for parts in (("spirv-headers", "spirv.hpp"), ("spirv.hpp",)):
            sdk = create_fake_vulkan_sdk(self.dir / ("vksdk-" + "-".join(parts)))
            (sdk / "Include" / "spirv" / "unified1" / "spirv.hpp").unlink()
            with self.assertRaisesRegex(ValueError, "spirv.hpp"):
                winvk.verify_vulkan_sdk(sdk, repo_root=ROOT)
            target = sdk.joinpath("Include", *parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text("// spirv.hpp\n", encoding="utf-8")
            self.assertEqual(winvk.verify_vulkan_sdk(sdk, repo_root=ROOT).root, sdk.resolve())

        exe = self.dir / "r.exe"
        exe.write_bytes(b"MZ clean runner")
        winvk.check_binary_no_paths(exe, (r"C:\VulkanSDK\1.4.370.0", ""), label="r.exe")
        exe.write_bytes(b"MZ x c:\\vulkansdk\\1.4.370.0\\Lib\\vulkan-1.lib y")
        with self.assertRaisesRegex(ValueError, "embeds local/build path"):
            winvk.check_binary_no_paths(exe, (r"C:\VulkanSDK\1.4.370.0",), label="r.exe")
        exe.write_bytes(b"MZ x C:/VulkanSDK/1.4.370.0/Include y")
        with self.assertRaisesRegex(ValueError, "embeds local/build path"):
            winvk.check_binary_no_paths(exe, (r"C:\VulkanSDK\1.4.370.0",), label="r.exe")

    def test_windows_gpu_catalog_contract_and_leak_checks(self):
        vk_exe = self.dir / "melstride-runner-transcribe-vulkan.exe"
        vk_bytes = build_pe64(
            ["KERNEL32.dll", "ADVAPI32.dll", "vulkan-1.dll", "VCRUNTIME140.dll"],
            extra_payload=native_package.LONGFORM_OMITTED,
        )
        vk_exe.write_bytes(vk_bytes)

        base_url = "https://github.com/kevnoutsawo/melstride/releases/download/v0.1.0-alpha.3"
        cat = winvk.build_windows_gpu_catalog(vk_exe, version="0.1.0-alpha.3", base_url=base_url)
        text = winvk.format_catalog_json(cat)
        parsed = winvk.verify_release_catalog(
            text,
            expected_version="0.1.0-alpha.3",
            expected_runner_path=vk_exe,
            expected_base_url=base_url,
            forbidden_paths=(ROOT, self.dir),
        )
        self.assertEqual(len(parsed), 1)
        pkg = parsed[0]["runners"]["transcribe-vulkan"]
        self.assertEqual(pkg["bytes"], len(vk_bytes))
        self.assertEqual(pkg["sha256"], hashlib.sha256(vk_bytes).hexdigest())
        self.assertEqual(
            pkg["source"],
            f"{base_url}/melstride-runner-transcribe-vulkan.exe",
        )

        # Rejects unknown fields (matches serde deny_unknown_fields in backend.rs).
        bad_field = json.loads(text)
        bad_field[0]["extra"] = True
        with self.assertRaisesRegex(ValueError, "unexpected catalog fields"):
            winvk.verify_release_catalog(json.dumps(bad_field), expected_version="0.1.0-alpha.3")

        # Rejects local path or credential leaks.
        for bad_text in (
            text.replace("https://github.com", "https://user:secret@github.com"),
            text + " # ghp_1234567890abcdefghij1234567890",
            text + f" # {self.dir}",
            text + r" # C:\Users\runneradmin\work",
        ):
            with self.assertRaises(ValueError):
                winvk.check_no_leaks(bad_text, forbidden_paths=(self.dir,))


class NativePackageGuardsTest(unittest.TestCase):
    def setUp(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.dir = Path(td.name).resolve()

    def test_cmake_args_preserve_portable_baseline_and_cpu_isolation(self):
        cpu_args = native_package.cmake_args("AMD64", vulkan=False)
        self.assertIn("-DGGML_NATIVE=OFF", cpu_args)
        self.assertIn("-DGGML_AVX2=OFF", cpu_args)
        self.assertIn("-DGGML_AVX512=OFF", cpu_args)
        self.assertIn("-DTRANSCRIBE_VULKAN=OFF", cpu_args)
        self.assertIn("-DGGML_VULKAN=OFF", cpu_args)

        vk_args = native_package.cmake_args("AMD64", vulkan=True)
        self.assertIn("-DGGML_NATIVE=OFF", vk_args)
        self.assertIn("-DGGML_AVX2=OFF", vk_args)
        self.assertIn("-DGGML_AVX512=OFF", vk_args)
        self.assertNotIn("-DTRANSCRIBE_VULKAN=OFF", vk_args)
        self.assertNotIn("-DGGML_VULKAN=OFF", vk_args)

    def test_cpu_and_vulkan_env_isolation(self):
        sdk_dir = create_fake_vulkan_sdk(self.dir / "vksdk")
        base_env = {
            "PATH": os.pathsep.join([str(sdk_dir / "Bin"), "/usr/bin"]),
            "VULKAN_SDK": str(sdk_dir),
            "VK_ICD_FILENAMES": "/fake/icd.json",
            "MELSTRIDE_VULKAN_DEVICE": "0",
            "MELSTRIDE_BACKEND_CATALOG": "/fake/cat.json",
            "CARGO_HOME": str(self.dir / "cargo"),
        }
        cpu_env = native_package.make_cpu_env(base_env)
        for forbidden in ("VULKAN_SDK", "VK_ICD_FILENAMES", "MELSTRIDE_VULKAN_DEVICE", "MELSTRIDE_BACKEND_CATALOG"):
            self.assertNotIn(forbidden, cpu_env)
        self.assertNotIn(str(sdk_dir), cpu_env["PATH"])
        self.assertIn("--remap-path-prefix=", cpu_env["CARGO_ENCODED_RUSTFLAGS"])

        layout = winvk.verify_vulkan_sdk(sdk_dir, repo_root=ROOT)
        shim_dir = winvk.ensure_spirv_headers_dir(layout, self.dir / "shim")
        vk_env = native_package.make_vulkan_env(
            cpu_env,
            layout,
            hook_path=native_package.HOOK,
            hook_digest="deadbeef",
            spirv_headers_dir=shim_dir,
            machine="AMD64",
        )
        self.assertEqual(vk_env["VULKAN_SDK"], str(layout.root))
        self.assertNotIn("LIB", vk_env)
        self.assertIn(f"-L\x1fnative={layout.lib_dir}", vk_env["CARGO_ENCODED_RUSTFLAGS"])
        self.assertIn("omit_kestrel.cmake", vk_env["TRANSCRIBE_CMAKE_ARGS"])
        self.assertIn("-DSPIRV-Headers_DIR=", vk_env["TRANSCRIBE_CMAKE_ARGS"])
        self.assertIn("-DGGML_NATIVE=OFF", vk_env["TRANSCRIBE_CMAKE_ARGS"])

    def test_temporary_embedded_catalog_always_restores_on_error(self):
        cat_file = self.dir / "backends.json"
        cat_file.write_bytes(b"[]\n")
        with self.assertRaises(RuntimeError):
            with native_package.temporary_embedded_catalog('[{"engine":"0.1.0-alpha.3"}]\n', cat_file):
                self.assertIn("0.1.0-alpha.3", cat_file.read_text(encoding="utf-8"))
                raise RuntimeError("simulated build failure")
        self.assertEqual(cat_file.read_bytes(), b"[]\n")

    def test_main_rejects_vulkan_on_macos_and_forbidden_env(self):
        with mock.patch.object(sys, "platform", "darwin"), mock.patch.object(
            native_package.platform, "machine", return_value="arm64"
        ):
            with self.assertRaises(SystemExit) as ctx:
                native_package.main(["--with-vulkan"])
            self.assertIn("only supported on Windows", str(ctx.exception))

        with mock.patch.object(sys, "platform", "win32"), mock.patch.object(
            native_package.platform, "machine", return_value="AMD64"
        ), mock.patch.dict(os.environ, {"TRANSCRIBE_VULKAN": "ON"}, clear=False):
            with self.assertRaises(SystemExit) as ctx:
                native_package.main([])
            self.assertIn("unset TRANSCRIBE_VULKAN", str(ctx.exception))


class NativeSmokeWindowsTest(unittest.TestCase):
    def setUp(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.dir = Path(td.name).resolve()

    def test_clean_cpu_env_and_managed_path(self):
        sdk = self.dir / "vksdk"
        sdk.mkdir()
        sdk_root_only = self.dir / "vksdk-root"
        sdk_root_only.mkdir()
        env = native_smoke.clean_cpu_env(
            self.dir,
            base_env={
                "PATH": os.pathsep.join([
                    str(sdk / "Bin"),
                    f'"{sdk_root_only / "Bin"}"',
                    "/usr/bin",
                ]),
                "VULKAN_SDK": str(sdk),
                "VULKAN_SDK_ROOT": str(sdk_root_only),
                "VK_DRIVER_FILES": "/tmp/icd.json",
                "VK_LAYER_PATH": "/tmp/layers",
                "TRANSCRIBE_VULKAN": "1",
                "GGML_VK_VISIBLE_DEVICES": "0",
                "MELSTRIDE_VULKAN_DEVICE": "0",
                "MELSTRIDE_API_KEY": "secret",
                "APPDATA": r"C:\Users\ci\AppData\Roaming",
            },
        )
        for k in (
            "VULKAN_SDK",
            "VULKAN_SDK_ROOT",
            "VK_DRIVER_FILES",
            "VK_LAYER_PATH",
            "TRANSCRIBE_VULKAN",
            "GGML_VK_VISIBLE_DEVICES",
            "MELSTRIDE_VULKAN_DEVICE",
            "MELSTRIDE_API_KEY",
        ):
            self.assertNotIn(k, env)
        self.assertNotIn(str(sdk), env["PATH"])
        self.assertNotIn(str(sdk_root_only), env["PATH"])
        self.assertIn("/usr/bin", env["PATH"])
        self.assertEqual(env["APPDATA"], r"C:\Users\ci\AppData\Roaming")

        win_path = native_smoke.managed_vulkan_runner_path("0.1.0-alpha.3", env, platform_name="win32")
        self.assertIsNotNone(win_path)
        self.assertTrue(
            win_path.as_posix().endswith(
                "melstride/runners/0.1.0-alpha.3/windows-x86_64/melstride-runner-transcribe-vulkan.exe"
            )
        )
        linux_path = native_smoke.managed_vulkan_runner_path("0.1.0-alpha.3", env, platform_name="linux")
        self.assertIsNotNone(linux_path)
        self.assertTrue(
            linux_path.as_posix().endswith(
                "melstride/runners/0.1.0-alpha.3/linux-x86_64/melstride-runner-transcribe-vulkan"
            )
        )
        self.assertIsNone(
            native_smoke.managed_vulkan_runner_path("0.1.0-alpha.3", env, platform_name="darwin")
        )

    def test_end_to_end_windows_smoke_flow_with_mocked_cli(self):
        """Exercise full native_smoke.py CPU isolation + Vulkan install + fail-closed checks."""
        ver = "0.1.0-alpha.3"
        base_url = f"https://github.com/kevnoutsawo/melstride/releases/download/v{ver}"

        # Build standalone Vulkan runner PE32+ with Kestrel omitted marker.
        vk_runner = self.dir / "melstride-runner-transcribe-vulkan.exe"
        vk_bytes = build_pe64(
            ["KERNEL32.dll", "ADVAPI32.dll", "VCRUNTIME140.dll", "vulkan-1.dll"],
            extra_payload=native_package.LONGFORM_OMITTED,
        )
        vk_runner.write_bytes(vk_bytes)
        native_package.write_sha256_sidecar(vk_runner)

        catalog = winvk.build_windows_gpu_catalog(vk_runner, version=ver, base_url=base_url)
        cat_text = winvk.format_catalog_json(catalog)
        cat_file = self.dir / "backends-windows-x86_64.json"
        cat_file.write_text(cat_text, encoding="utf-8")
        native_package.write_sha256_sidecar(cat_file)

        # Build CPU zip containing melstride.exe (embedding cat_text), CPU runner, and notices.
        pkg_dir = self.dir / "stage" / f"melstride-v{ver}-windows-x86_64"
        pkg_dir.mkdir(parents=True)
        (pkg_dir / "melstride.exe").write_bytes(
            build_pe64(
                ["KERNEL32.dll", "ADVAPI32.dll", "WS2_32.dll", "VCRUNTIME140.dll"],
                extra_payload=cat_text.encode("utf-8"),
            )
        )
        (pkg_dir / "melstride-runner-transcribe.exe").write_bytes(
            build_pe64(
                ["KERNEL32.dll", "ADVAPI32.dll", "VCRUNTIME140.dll"],
                extra_payload=native_package.LONGFORM_OMITTED,
            )
        )
        for extra in native_smoke.EXTRAS:
            (pkg_dir / extra).write_text(f"{extra} text\n", encoding="utf-8")

        zip_path = self.dir / f"melstride-v{ver}-windows-x86_64.zip"
        native_package.archive(pkg_dir, zip_path)
        native_package.write_sha256_sidecar(zip_path)

        # Fake jfk.wav payload whose sha256 matches WAV_SHA256 via mock.
        fake_wav = b"RIFFfakewav"
        fake_wav_sha = hashlib.sha256(fake_wav).hexdigest()

        class FakeUrlResp(io.BytesIO):
            def __enter__(self):
                return self
            def __exit__(self, *args):
                return False

        # Simulate melstride.exe subprocess responses for every step of native_smoke.py.
        fake_appdata = self.dir / "appdata"
        fake_appdata.mkdir()
        dirty_sdk = self.dir / "dirty-vksdk"
        dirty_sdk.mkdir()
        dirty_path = os.pathsep.join([str(dirty_sdk / "Bin"), os.environ.get("PATH", "")])

        calls_seen: list[tuple[list[str], dict[str, str]]] = []
        installed_managed: list[Path] = []

        def fake_subprocess_run(args, cwd=None, env=None, **kwargs):
            cmd = list(args[1:])
            env_map = dict(env or {})
            calls_seen.append((cmd, env_map))
            managed = native_smoke.managed_vulkan_runner_path(ver, env_map, platform_name="win32")
            self.assertIsNotNone(managed)
            self.assertTrue(managed.is_relative_to(fake_appdata))

            if cmd == ["--version"]:
                return mock.Mock(returncode=0, stdout=f"melstride {ver}\n", stderr="")
            if cmd[:2] == ["pull", "whisper:tiny"]:
                return mock.Mock(returncode=0, stdout="", stderr="success\n")
            if cmd[:2] == ["run", "whisper:tiny"]:
                vk_dev = env_map.get("MELSTRIDE_VULKAN_DEVICE")
                if vk_dev == "0":
                    return mock.Mock(
                        returncode=1,
                        stdout="",
                        stderr="error: Vulkan device 0 requested, no hardware Vulkan device available; refusing CPU fallback\n",
                    )
                if vk_dev == "invalid":
                    return mock.Mock(
                        returncode=1,
                        stdout="",
                        stderr="error: invalid MELSTRIDE_VULKAN_DEVICE='invalid': expected non-negative integer\n",
                    )
                return mock.Mock(returncode=0, stdout="And so my fellow Americans ask not what your country can do for you\n", stderr="")
            if cmd == ["backend", "install", "transcribe-vulkan"]:
                if managed.is_file():
                    return mock.Mock(returncode=0, stdout="", stderr=f"verified {managed}\n")
                cat_env = env_map.get("MELSTRIDE_BACKEND_CATALOG")
                self.assertIsNotNone(cat_env)
                cat_data = json.loads(Path(cat_env).read_text(encoding="utf-8"))
                src = Path(cat_data[0]["runners"]["transcribe-vulkan"]["source"])
                managed.parent.mkdir(parents=True, exist_ok=True)
                managed.write_bytes(src.read_bytes())
                installed_managed.append(managed)
                return mock.Mock(returncode=0, stdout="", stderr=f"verified {managed}\n")
            if cmd == ["backend", "list"]:
                return mock.Mock(
                    returncode=0,
                    stdout=f"Melstride {ver} (windows/x86_64)\ntranscribe-vulkan  {len(vk_bytes)} bytes  {managed}\n",
                    stderr="",
                )
            raise AssertionError(f"unexpected CLI invocation: {cmd}")

        with mock.patch.object(native_smoke, "WAV_SHA256", fake_wav_sha), mock.patch.object(
            native_smoke.urllib.request, "urlopen", return_value=FakeUrlResp(fake_wav)
        ), mock.patch.object(native_smoke.subprocess, "run", side_effect=fake_subprocess_run), mock.patch.dict(
            os.environ,
            {
                "APPDATA": str(fake_appdata),
                "RELEASE_TAG": f"v{ver}",
                "VULKAN_SDK_ROOT": str(dirty_sdk),
                "VK_LAYER_PATH": str(dirty_sdk / "Bin"),
                "MELSTRIDE_VULKAN_DEVICE": "0",
                "TRANSCRIBE_VULKAN": "1",
                "PATH": dirty_path,
            },
            clear=False,
        ):
            native_smoke.main([
                str(zip_path),
                "--vulkan-runner",
                str(vk_runner),
                "--expected-catalog",
                str(cat_file),
            ])

        self.assertEqual(len(installed_managed), 1)
        self.assertTrue(
            installed_managed[0]
            .as_posix()
            .endswith(
                f"melstride/runners/{ver}/windows-x86_64/melstride-runner-transcribe-vulkan.exe"
            )
        )
        # Smoke test must clean up the managed runner it installed so host %APPDATA% stays clean.
        self.assertFalse(installed_managed[0].exists())
        for _, call_env in calls_seen:
            for leaked in ("VULKAN_SDK", "VULKAN_SDK_ROOT", "VK_LAYER_PATH", "TRANSCRIBE_VULKAN"):
                self.assertNotIn(leaked, call_env)
            path_val = next((v for k, v in call_env.items() if k.upper() == "PATH"), "")
            self.assertNotIn(str(dirty_sdk).lower(), path_val.lower())
        cmds = [c for c, _ in calls_seen]
        self.assertIn(["backend", "install", "transcribe-vulkan"], cmds)
        self.assertIn(["backend", "list"], cmds)
        # Verify at least 3 CPU runs (2 initial + 1 post-GPU-install) and 2 Vulkan fail-closed runs.
        run_calls = [(c, e) for c, e in calls_seen if c[:2] == ["run", "whisper:tiny"]]
        self.assertEqual(len(run_calls), 5)
        self.assertEqual([e.get("MELSTRIDE_VULKAN_DEVICE") for _, e in run_calls], [None, None, "0", "invalid", None])

    def test_smoke_rejects_silent_vulkan_fallback_and_zip_contamination(self):
        # Silent fallback (exit 0) must fail call_expect_failure.
        with mock.patch.object(
            native_smoke.subprocess,
            "run",
            return_value=mock.Mock(returncode=0, stdout="country", stderr=""),
        ):
            with self.assertRaises(SystemExit) as ctx:
                native_smoke.call_expect_failure("vk", ["melstride"], {}, self.dir)
            self.assertIn("unexpectedly succeeded", str(ctx.exception))

        # Rust panic on stderr must fail call_expect_failure.
        with mock.patch.object(
            native_smoke.subprocess,
            "run",
            return_value=mock.Mock(returncode=101, stdout="", stderr="thread 'main' panicked at x"),
        ):
            with self.assertRaises(SystemExit) as ctx:
                native_smoke.call_expect_failure("vk", ["melstride"], {}, self.dir)
            self.assertIn("panicked", str(ctx.exception))

        # Zip containing the GPU runner must be rejected as unexpected contents.
        ver = "0.1.0-alpha.3"
        pkg_dir = self.dir / "badstage" / f"melstride-v{ver}-windows-x86_64"
        pkg_dir.mkdir(parents=True)
        for name in (
            "melstride.exe",
            "melstride-runner-transcribe.exe",
            "melstride-runner-transcribe-vulkan.exe",
            *native_smoke.EXTRAS,
        ):
            (pkg_dir / name).write_bytes(b"data")
        bad_zip = self.dir / f"melstride-v{ver}-windows-x86_64.zip"
        native_package.archive(pkg_dir, bad_zip)
        native_package.write_sha256_sidecar(bad_zip)
        with self.assertRaises(SystemExit) as ctx:
            native_smoke.main([str(bad_zip)])
        self.assertIn("unexpected contents", str(ctx.exception))

    def test_smoke_embedded_catalog_mode_does_not_set_override(self):
        ver = "0.1.0-alpha.3"
        base_url = f"https://github.com/kevnoutsawo/melstride/releases/download/v{ver}"
        vk_runner = self.dir / "melstride-runner-transcribe-vulkan.exe"
        vk_bytes = build_pe64(
            ["KERNEL32.dll", "ADVAPI32.dll", "VCRUNTIME140.dll", "vulkan-1.dll"],
            extra_payload=native_package.LONGFORM_OMITTED,
        )
        vk_runner.write_bytes(vk_bytes)
        native_package.write_sha256_sidecar(vk_runner)

        pkg_dir = self.dir / "embstage" / f"melstride-v{ver}-windows-x86_64"
        pkg_dir.mkdir(parents=True)
        cat_text = winvk.format_catalog_json(
            winvk.build_windows_gpu_catalog(vk_runner, version=ver, base_url=base_url)
        )
        (pkg_dir / "melstride.exe").write_bytes(
            build_pe64(["KERNEL32.dll", "VCRUNTIME140.dll"], extra_payload=cat_text.encode("utf-8"))
        )
        (pkg_dir / "melstride-runner-transcribe.exe").write_bytes(
            build_pe64(["KERNEL32.dll", "VCRUNTIME140.dll"], extra_payload=native_package.LONGFORM_OMITTED)
        )
        for extra in native_smoke.EXTRAS:
            (pkg_dir / extra).write_text("notice\n", encoding="utf-8")
        zip_path = self.dir / f"melstride-v{ver}-windows-x86_64.zip"
        native_package.archive(pkg_dir, zip_path)
        native_package.write_sha256_sidecar(zip_path)

        fake_appdata = self.dir / "appdata-embedded"
        fake_appdata.mkdir()
        fake_wav = b"RIFFfake"
        fake_wav_sha = hashlib.sha256(fake_wav).hexdigest()
        install_envs: list[dict[str, str]] = []
        installed_paths: list[Path] = []

        class FakeUrlResp(io.BytesIO):
            def __enter__(self):
                return self
            def __exit__(self, *args):
                return False

        def fake_run(args, cwd=None, env=None, **kwargs):
            cmd = list(args[1:])
            env_map = dict(env or {})
            managed = native_smoke.managed_vulkan_runner_path(ver, env_map, platform_name="win32")
            self.assertIsNotNone(managed)
            self.assertTrue(managed.is_relative_to(fake_appdata))
            if cmd == ["--version"]:
                return mock.Mock(returncode=0, stdout=f"melstride {ver}\n", stderr="")
            if cmd[:2] == ["pull", "whisper:tiny"]:
                return mock.Mock(returncode=0, stdout="", stderr="")
            if cmd[:2] == ["run", "whisper:tiny"]:
                if env_map.get("MELSTRIDE_VULKAN_DEVICE"):
                    return mock.Mock(returncode=1, stdout="", stderr="error: vulkan-1.dll missing (0xc0000135)\n")
                return mock.Mock(returncode=0, stdout="ask not what your country can do\n", stderr="")
            if cmd == ["backend", "install", "transcribe-vulkan"]:
                install_envs.append(env_map)
                managed.parent.mkdir(parents=True, exist_ok=True)
                managed.write_bytes(vk_bytes)
                installed_paths.append(managed)
                return mock.Mock(returncode=0, stdout="", stderr=f"verified {managed}\n")
            if cmd == ["backend", "list"]:
                return mock.Mock(
                    returncode=0,
                    stdout=f"Melstride {ver} (windows/x86_64)\ntranscribe-vulkan  {len(vk_bytes)} bytes  {managed}\n",
                    stderr="",
                )
            raise AssertionError(f"unexpected cmd: {cmd}")

        with mock.patch.object(native_smoke, "WAV_SHA256", fake_wav_sha), mock.patch.object(
            native_smoke.urllib.request, "urlopen", return_value=FakeUrlResp(fake_wav)
        ), mock.patch.object(native_smoke.subprocess, "run", side_effect=fake_run), mock.patch.dict(
            os.environ,
            {
                "APPDATA": str(fake_appdata),
                "RELEASE_TAG": f"v{ver}",
                "NO_PROXY": "*",
            },
            clear=False,
        ):
            native_smoke.main([
                str(zip_path),
                "--vulkan-runner",
                str(vk_runner),
                "--use-embedded-catalog",
            ])

        # First install (online via embedded HTTPS catalog) and second (offline reuse) must NOT set override.
        self.assertEqual(len(install_envs), 2)
        for env in install_envs:
            self.assertNotIn("MELSTRIDE_BACKEND_CATALOG", env)
        self.assertIn("HTTPS_PROXY", install_envs[1])
        self.assertFalse(any(k.upper() == "NO_PROXY" for k in install_envs[1]))
        self.assertTrue(installed_paths)
        self.assertFalse(installed_paths[0].exists())

    def test_smoke_preexisting_managed_runner_and_cleanup_on_failure(self):
        ver = "0.1.0-alpha.3"
        vk_runner = self.dir / "melstride-runner-transcribe-vulkan.exe"
        vk_bytes = build_pe64(
            ["KERNEL32.dll", "VCRUNTIME140.dll", "vulkan-1.dll"],
            extra_payload=native_package.LONGFORM_OMITTED,
        )
        vk_runner.write_bytes(vk_bytes)
        native_package.write_sha256_sidecar(vk_runner)

        pkg_dir = self.dir / "prestage" / f"melstride-v{ver}-windows-x86_64"
        pkg_dir.mkdir(parents=True)
        (pkg_dir / "melstride.exe").write_bytes(build_pe64(["KERNEL32.dll", "VCRUNTIME140.dll"]))
        (pkg_dir / "melstride-runner-transcribe.exe").write_bytes(
            build_pe64(["KERNEL32.dll", "VCRUNTIME140.dll"], extra_payload=native_package.LONGFORM_OMITTED)
        )
        for extra in native_smoke.EXTRAS:
            (pkg_dir / extra).write_text("notice\n", encoding="utf-8")
        zip_path = self.dir / f"melstride-v{ver}-windows-x86_64.zip"
        native_package.archive(pkg_dir, zip_path)
        native_package.write_sha256_sidecar(zip_path)

        fake_wav = b"RIFFfake"
        fake_wav_sha = hashlib.sha256(fake_wav).hexdigest()

        class FakeUrlResp(io.BytesIO):
            def __enter__(self):
                return self
            def __exit__(self, *args):
                return False

        # 1. Pre-existing runner must fail closed before CPU checks and MUST NOT be deleted.
        dirty_appdata = self.dir / "appdata-dirty"
        preexisting = (
            dirty_appdata
            / "melstride"
            / "runners"
            / ver
            / "windows-x86_64"
            / winvk.WINDOWS_VULKAN_RUNNER_BIN
        )
        preexisting.parent.mkdir(parents=True)
        preexisting.write_bytes(b"preexisting-user-binary")

        def fake_ver_only(args, cwd=None, env=None, **kwargs):
            if list(args[1:]) == ["--version"]:
                return mock.Mock(returncode=0, stdout=f"melstride {ver}\n", stderr="")
            raise AssertionError(f"should fail before running {args[1:]}")

        with mock.patch.object(native_smoke, "WAV_SHA256", fake_wav_sha), mock.patch.object(
            native_smoke.urllib.request, "urlopen", return_value=FakeUrlResp(fake_wav)
        ), mock.patch.object(native_smoke.subprocess, "run", side_effect=fake_ver_only), mock.patch.dict(
            os.environ, {"APPDATA": str(dirty_appdata), "RELEASE_TAG": f"v{ver}"}, clear=False
        ):
            with self.assertRaises(SystemExit) as ctx:
                native_smoke.main([str(zip_path), "--vulkan-runner", str(vk_runner)])
            self.assertIn("already exists before CPU checks", str(ctx.exception))
        self.assertTrue(preexisting.is_file())
        self.assertEqual(preexisting.read_bytes(), b"preexisting-user-binary")

        # 2. If a post-install check fails, the newly installed managed runner is still cleaned up.
        clean_appdata = self.dir / "appdata-fail-after-install"
        clean_appdata.mkdir()
        created: list[Path] = []

        def fake_fail_on_list(args, cwd=None, env=None, **kwargs):
            cmd = list(args[1:])
            env_map = dict(env or {})
            managed = native_smoke.managed_vulkan_runner_path(ver, env_map, platform_name="win32")
            self.assertIsNotNone(managed)
            if cmd == ["--version"]:
                return mock.Mock(returncode=0, stdout=f"melstride {ver}\n", stderr="")
            if cmd[:2] == ["pull", "whisper:tiny"]:
                return mock.Mock(returncode=0, stdout="", stderr="")
            if cmd[:2] == ["run", "whisper:tiny"]:
                return mock.Mock(returncode=0, stdout="country\n", stderr="")
            if cmd == ["backend", "install", "transcribe-vulkan"]:
                managed.parent.mkdir(parents=True, exist_ok=True)
                managed.write_bytes(vk_bytes)
                created.append(managed)
                return mock.Mock(returncode=0, stdout="", stderr="")
            if cmd == ["backend", "list"]:
                return mock.Mock(returncode=0, stdout="transcribe-vulkan  missing\n", stderr="")
            raise AssertionError(f"unexpected cmd: {cmd}")

        with mock.patch.object(native_smoke, "WAV_SHA256", fake_wav_sha), mock.patch.object(
            native_smoke.urllib.request, "urlopen", return_value=FakeUrlResp(fake_wav)
        ), mock.patch.object(native_smoke.subprocess, "run", side_effect=fake_fail_on_list), mock.patch.dict(
            os.environ, {"APPDATA": str(clean_appdata), "RELEASE_TAG": f"v{ver}"}, clear=False
        ):
            with self.assertRaises(SystemExit) as ctx:
                native_smoke.main([str(zip_path), "--vulkan-runner", str(vk_runner)])
            self.assertIn("backend list did not report installed", str(ctx.exception))
        self.assertTrue(created)
        self.assertFalse(created[0].exists())

    def test_helper_cli_subcommands(self):
        import subprocess
        vk_exe = self.dir / "melstride-runner-transcribe-vulkan.exe"
        vk_exe.write_bytes(build_pe64(["KERNEL32.dll", "VCRUNTIME140.dll", "vulkan-1.dll"]))
        cat = winvk.format_catalog_json(
            winvk.build_windows_gpu_catalog(
                vk_exe,
                version="0.1.0-alpha.3",
                base_url="https://github.com/kevnoutsawo/melstride/releases/download/v0.1.0-alpha.3",
            )
        )
        cat_path = self.dir / "backends-windows-x86_64.json"
        cat_path.write_text(cat, encoding="utf-8")

        subprocess.run(
            [sys.executable, "-B", str(SCRIPTS / "native_windows_vulkan.py"), "verify-pe", "--role", "vulkan_runner", str(vk_exe)],
            check=True,
            capture_output=True,
        )
        subprocess.run(
            [
                sys.executable,
                "-B",
                str(SCRIPTS / "native_windows_vulkan.py"),
                "verify-catalog",
                "--version",
                "0.1.0-alpha.3",
                "--runner",
                str(vk_exe),
                str(cat_path),
            ],
            check=True,
            capture_output=True,
        )


class NativeAlphaWorkflowTest(unittest.TestCase):
    def test_workflow_contract_and_isolation(self):
        wf = (ROOT / ".github" / "workflows" / "native-alpha.yml").read_text(encoding="utf-8")
        self.assertIn("release/alpha-3", wf)
        self.assertIn("release/verify-alpha-3", wf)
        self.assertIn("RELEASE_TAG: v0.1.0-alpha.3", wf)
        self.assertNotIn("release/alpha-2", wf)
        self.assertNotIn("release/verify-alpha-2", wf)
        self.assertIn("contents: read", wf)
        self.assertNotRegex(wf, r"\bsecrets\.[A-Za-z0-9_]+")
        self.assertIn(winvk.VULKAN_SDK_VERSION, wf)
        self.assertIn("native_windows_vulkan.py install-sdk", wf)
        self.assertIn("native_package.py --with-vulkan", wf)
        self.assertIn("melstride-runner-transcribe-vulkan.exe", wf)
        self.assertIn("backends-windows-x86_64.json", wf)
        self.assertIn("--use-embedded-catalog", wf)
        self.assertIn("macos-26", wf)
        self.assertIn("windows-2022", wf)
        # Verify job must never install the Vulkan SDK.
        build_part, verify_part = wf.split("\n  verify:\n", 1)
        self.assertIn("install-sdk", build_part)
        self.assertNotIn("install-sdk", verify_part)
        self.assertNotIn("VULKAN_SDK", verify_part)


if __name__ == "__main__":
    unittest.main()
