"""Run with: python3 scripts/test_notices.py"""

import tempfile
import unittest
from pathlib import Path
from unittest import mock

import notices


class NoticesTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def package(self, name="demo", version="1.0.0", license="MIT"):
        return {
            "name": name,
            "version": version,
            "license": license,
            "source": "registry+x",
            "manifest_path": str(self.root / "Cargo.toml"),
        }

    def test_parse_tree(self):
        output = "a v1.0.0 (/x)\nb v2.0.0+spec-1.1.0 (proc-macro) (*)\n\na v1.0.0 (*)\n"
        self.assertEqual(
            notices.parse_tree(output), {("a", "1.0.0"), ("b", "2.0.0+spec-1.1.0")}
        )

    def test_render_includes_nested_text_without_local_paths(self):
        (self.root / "vendor").mkdir()
        (self.root / "vendor" / "license").write_text("nested ``` text\n")
        (self.root / "license.rs").write_text("code")
        output = notices.render([self.package()], [], "rustc 1", "hash")
        self.assertIn("- demo 1.0.0: vendor/license", output)
        self.assertIn("````text\nnested ``` text\n````", output)
        self.assertNotIn("license.rs", output)
        self.assertNotIn(str(self.root), output)

    def test_render_names_target(self):
        (self.root / "license").write_text("text")
        for target in notices.OS_NAMES:
            output = notices.render([self.package()], [], "rustc 1", "hash", target)
            self.assertIn(f"For the {target} CPU", output)
        self.assertIn(f"For the {notices.TARGET} CPU", notices.render([self.package()], [], "r", "h"))

    def test_missing_text_or_moved_excerpt_fails(self):
        for name in ("demo", "transcribe-cpp-sys"):
            with self.subTest(name=name), self.assertRaises(SystemExit):
                notices.render([self.package(name)], [], "rustc 1", "hash")

    def test_html_text(self):
        self.assertEqual(notices.html_text("<p>A &amp; B</p>\n\n \n<b>C</b>"), "A & B\n\nC")

    def test_objc2_bundled_apache_fallback(self):
        packages = [
            self.package("objc2-core-foundation", "0.3.2", "Zlib OR Apache-2.0 OR MIT"),
            self.package("objc2-io-kit", "0.3.2", "Zlib OR Apache-2.0 OR MIT"),
        ]
        output = notices.render(packages, [], "rustc 1", "hash", "aarch64-apple-darwin")
        for name in ("objc2-core-foundation", "objc2-io-kit"):
            self.assertIn(
                f"| [{name} 0.3.2](https://crates.io/crates/{name}/0.3.2) "
                "| Apache-2.0 (selected from Zlib OR Apache-2.0 OR MIT) |",
                output,
            )
            self.assertIn(f"- {name} 0.3.2: docs/notices/objc2.md (upstream LICENSE.md)", output)
            self.assertIn(f"- {name} 0.3.2: {notices.APACHE_SELECTED_LABEL}", output)
        objc2_text = notices.read(notices.ROOT / "docs/notices/objc2.md")
        apache_text = notices.read(notices.ROOT / "LICENSE")
        self.assertIn("7b1abfd750a2cacaea71d6a56ecfb83cb7de560b", objc2_text)
        self.assertEqual(output.count(objc2_text), 1)
        self.assertEqual(output.count(apache_text), 1)
        self.assertNotIn(str(self.root), output)
        self.assertNotIn(str(notices.ROOT), output)

    def test_objc2_fallback_fails_closed(self):
        cases = [
            ("objc2-core-foundation", "0.3.2", "MIT"),
            ("objc2-core-foundation", "0.3.2", "Apache-2.0"),
            ("objc2-core-foundation", "0.3.2", "Zlib OR MIT"),
            ("objc2-core-foundation", "0.3.2", None),
            ("objc2-io-kit", "0.3.2", "MIT"),
            ("objc2-core-foundation", "0.3.3", "Zlib OR Apache-2.0 OR MIT"),
            ("objc2-io-kit", "0.3.1", "Zlib OR Apache-2.0 OR MIT"),
            ("objc2-foundation", "0.3.2", "Zlib OR Apache-2.0 OR MIT"),
        ]
        for name, version, license in cases:
            with self.subTest(name=name, version=version, license=license):
                with self.assertRaises(SystemExit):
                    notices.render([self.package(name, version, license)], [], "rustc 1", "hash")

    def test_objc2_fallback_requires_valid_bundled_files(self):
        repo = self.root / "repo"
        crate = self.root / "crate"
        repo.mkdir()
        crate.mkdir()
        pkg = self.package("objc2-core-foundation", "0.3.2", "Zlib OR Apache-2.0 OR MIT")
        pkg["manifest_path"] = str(crate / "Cargo.toml")
        apache = (notices.ROOT / "LICENSE").read_text(encoding="utf-8")
        with mock.patch.object(notices, "ROOT", repo):
            with self.assertRaises(SystemExit):
                notices.render([pkg], [], "rustc 1", "hash")
            (repo / "docs" / "notices").mkdir(parents=True)
            (repo / "docs" / "notices" / "objc2.md").write_text("upstream text\n")
            (repo / "LICENSE").write_text("Not Apache\n")
            with self.assertRaises(SystemExit):
                notices.render([pkg], [], "rustc 1", "hash")
            (repo / "docs" / "notices" / "objc2.md").write_text("")
            (repo / "LICENSE").write_text(apache)
            with self.assertRaises(SystemExit):
                notices.render([pkg], [], "rustc 1", "hash")

    def test_objc2_prefers_shipped_license_file(self):
        (self.root / "LICENSE").write_text("crate-shipped text\n")
        pkg = self.package("objc2-core-foundation", "0.3.2", "Zlib OR Apache-2.0 OR MIT")
        output = notices.render([pkg], [], "rustc 1", "hash")
        self.assertIn("- objc2-core-foundation 0.3.2: LICENSE", output)
        self.assertIn("crate-shipped text", output)
        self.assertNotIn(notices.APACHE_SELECTED_LABEL, output)


if __name__ == "__main__":
    unittest.main()
