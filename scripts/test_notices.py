"""Run with: python3 scripts/test_notices.py"""

import tempfile
import unittest
from pathlib import Path

import notices


class NoticesTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def package(self, name="demo"):
        return {
            "name": name,
            "version": "1.0.0",
            "license": "MIT",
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


if __name__ == "__main__":
    unittest.main()
