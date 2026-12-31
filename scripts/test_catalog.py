import contextlib
import hashlib
import io
import json
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import catalog


def elf(machine=62):
    header = b"\x7fELF\x02\x01\x01".ljust(16, b"\0") + struct.pack("<HH", 3, machine)
    return header.ljust(64, b"\0") + b"payload"


class CatalogTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.dir = Path(temp.name).resolve()
        self.manifest = self.dir / "Cargo.toml"
        self.manifest.write_text(
            '[other]\nversion = "9.9.9"\n[workspace.package]\nversion = "1.2.3-rc.1" # x\n'
        )
        self.runner = self.dir / "melstride-runner-transcribe"

    def build(self, base_url=None, **kwargs):
        with contextlib.redirect_stderr(io.StringIO()):
            return catalog.build_catalog(self.dir, base_url, self.manifest, **kwargs)

    def test_local_catalog(self):
        data = elf() + b"x" * catalog.CHUNK_BYTES
        for name in catalog.RUNNERS:
            (self.dir / f"melstride-runner-{name}").write_bytes(data)
        result = self.build()
        self.assertEqual(
            (result["engine"], result["os"], result["arch"]),
            ("1.2.3-rc.1", "linux", "x86_64"),
        )
        self.assertEqual(set(result["runners"]), set(catalog.RUNNERS))
        self.assertEqual(
            result["runners"]["transcribe"],
            {
                "source": str(self.runner),
                "bytes": len(data),
                "sha256": hashlib.sha256(data).hexdigest(),
            },
        )

    def test_base_url(self):
        self.runner.write_bytes(elf())
        result = self.build("https://example.com/v1/")
        self.assertEqual(
            result["runners"]["transcribe"]["source"],
            "https://example.com/v1/melstride-runner-transcribe",
        )
        for url in (
            "",
            "http://example.com",
            "HTTPS://example.com",
            "https://",
            "https://user:pw@example.com",
            "https://example.com/?q",
            "https://example.com/#f",
            "https://example.com:bad",
            "https://example.com/a\nb",
        ):
            with self.subTest(url=url), self.assertRaises(ValueError):
                self.build(url)

    def test_rejects_invalid_files(self):
        with self.assertRaises(ValueError):
            self.build()
        for data in (b"", b"#!/bin/sh\n", elf(machine=183)):
            self.runner.write_bytes(data)
            with self.subTest(data=data[:20]), self.assertRaises(ValueError):
                self.build()

    def test_rejects_symlink_and_directory(self):
        target = self.dir / "target"
        target.write_bytes(elf())
        self.runner.symlink_to(target)
        with self.assertRaises(OSError):
            self.build()
        self.runner.unlink()
        self.runner.mkdir()
        with self.assertRaises((OSError, ValueError)):
            self.build()

    def test_rejects_missing_version(self):
        self.runner.write_bytes(elf())
        self.manifest.write_text('[workspace.package]\nversion = ""\n')
        with self.assertRaises(ValueError):
            self.build()

    def test_cli(self):
        command = [sys.executable, catalog.__file__, str(self.dir)]
        failed = subprocess.run(command, capture_output=True, text=True)
        self.assertEqual((failed.returncode, failed.stdout), (2, ""))
        self.runner.write_bytes(elf())
        passed = subprocess.run(command, capture_output=True, text=True, check=True)
        [result] = json.loads(passed.stdout)
        self.assertEqual(result["engine"], catalog.workspace_version(catalog.MANIFEST))
        self.assertEqual(list(result["runners"]), ["transcribe"])
        mapped = subprocess.run(
            [*command, "--transcribe-v3"], capture_output=True, text=True, check=True
        )
        [result] = json.loads(mapped.stdout)
        self.assertEqual(list(result["runners"]), ["transcribe-x86-64-v3"])

    def test_transcribe_variants(self):
        v3 = self.dir / "melstride-runner-transcribe-x86-64-v3"
        v4 = self.dir / "melstride-runner-transcribe-x86-64-v4"
        v4.write_bytes(elf())
        with self.assertRaises(FileNotFoundError):
            self.build(transcribe_v3=True)
        self.runner.write_bytes(elf())
        runners = self.build(transcribe_v3=True)["runners"]
        self.assertEqual(set(runners), {"transcribe-x86-64-v3", "transcribe-x86-64-v4"})
        self.assertEqual(runners["transcribe-x86-64-v3"]["source"], str(self.runner))
        v3.write_bytes(elf())
        runners = self.build()["runners"]
        self.assertEqual(
            set(runners), {"transcribe", "transcribe-x86-64-v3", "transcribe-x86-64-v4"}
        )
        self.assertEqual(runners["transcribe-x86-64-v3"]["source"], str(v3))
        with self.assertRaisesRegex(ValueError, "conflicts"):
            self.build(transcribe_v3=True)

    def test_vulkan_runner_is_separate_opt_in_entry(self):
        vulkan = self.dir / "melstride-runner-transcribe-vulkan"
        self.runner.write_bytes(elf())
        vulkan.write_bytes(elf() + b"vulkan")
        runners = self.build("https://example.com/v1")["runners"]
        self.assertEqual(set(runners), {"transcribe", "transcribe-vulkan"})
        self.assertEqual(
            runners["transcribe-vulkan"],
            {
                "source": "https://example.com/v1/melstride-runner-transcribe-vulkan",
                "bytes": vulkan.stat().st_size,
                "sha256": hashlib.sha256(vulkan.read_bytes()).hexdigest(),
            },
        )
        # The CPU entry keeps its own bytes, and --transcribe-v3 never touches the GPU key.
        self.assertNotEqual(runners["transcribe"]["sha256"], runners["transcribe-vulkan"]["sha256"])
        mapped = self.build(transcribe_v3=True)["runners"]
        self.assertEqual(set(mapped), {"transcribe-x86-64-v3", "transcribe-vulkan"})

    def test_vulkan_alone_is_a_valid_catalog(self):
        (self.dir / "melstride-runner-transcribe-vulkan").write_bytes(elf())
        self.assertEqual(set(self.build()["runners"]), {"transcribe-vulkan"})


if __name__ == "__main__":
    unittest.main()
