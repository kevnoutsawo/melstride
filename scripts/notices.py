#!/usr/bin/env python3
"""Write THIRD_PARTY_NOTICES.md for the Linux x86_64 CPU binaries.

Covers melstride and melstride-runner-transcribe with default features. Run it
with the toolchain that builds the release, after `cargo fetch --locked`. It
works offline and fails instead of writing an incomplete file.
"""

import hashlib
import json
import re
import subprocess
import sys
from collections import defaultdict
from html.parser import HTMLParser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "THIRD_PARTY_NOTICES.md"
TARGET = "x86_64-unknown-linux-gnu"
OS_NAMES = {  # Supported rustc hosts and the name used in the notices.
    TARGET: "Linux",
    "x86_64-pc-windows-msvc": "Windows",
    "aarch64-apple-darwin": "macOS",
}
BINARIES = ("melstride", "melstride-runner-transcribe")
LICENSE_NAME = re.compile(
    r"(licen[sc]e|copying|copyright|notice|unlicense|third[-_]party)([-_.].*)?", re.I
)
CODE_SUFFIXES = {".c", ".cpp", ".h", ".html", ".py", ".rs", ".toml"}

# Notices that exist only in the comments of compiled native sources, as
# (file, first words, last words). An upgrade that moves one must be reviewed.
EXCERPTS = {
    "transcribe-cpp-sys": (
        (
            "ggml/src/ggml-cpu/llamafile/sgemm.cpp",
            "// Copyright 2024 Mozilla Foundation",
            "// SOFTWARE.",
        ),
        ("ggml/src/ggml-cpu/ops.cpp", "// YaRN algorithm based on", "Bowen Peng."),
        (
            "src/arch/nemotron3_diar/torch_logf.h",
            "// Sleef is Copyright",
            "LICENSE_1_0.txt).",
        ),
    ),
}
# These name their copyright holders in source headers, not in a license file.
HEADER_COPYRIGHTS = {"ring"}
APACHE_SELECTED_LABEL = "LICENSE (Apache-2.0, selected)"
# Crates whose published tarballs omit their license file, pinned by exact
# (name, version) and expected SPDX expression; any change fails closed.
OBJC2_NOTICES = (
    "Zlib OR Apache-2.0 OR MIT",
    (
        ("docs/notices/objc2.md (upstream LICENSE.md)", Path("docs/notices/objc2.md")),
        (APACHE_SELECTED_LABEL, Path("LICENSE")),
    ),
)
BUNDLED_LICENSES = {
    ("objc2-core-foundation", "0.3.2"): OBJC2_NOTICES,
    ("objc2-io-kit", "0.3.2"): OBJC2_NOTICES,
}


def run(*command):
    return subprocess.run(
        command, cwd=ROOT, check=True, stdout=subprocess.PIPE, encoding="utf-8"
    ).stdout


def read(path):
    text = path.read_text(encoding="utf-8", errors="replace")
    return "\n".join(line.rstrip() for line in text.splitlines()).strip("\n")


def parse_tree(output):
    """Return the (name, version) pairs in `cargo tree --prefix none --format {p}`."""
    fields = (line.split() for line in output.splitlines() if line.strip())
    return {(name, version.removeprefix("v")) for name, version, *_ in fields}


def license_files(root):
    return sorted(
        path
        for path in root.rglob("*")
        if LICENSE_NAME.fullmatch(path.name)
        and path.suffix.lower() not in CODE_SUFFIXES
        and path.is_file()
    )


def excerpt(text, first, last):
    start = text.index(first)
    return text[start : text.index(last, start) + len(last)]


def header_copyrights(root):
    lines = set()
    for path in root.rglob("*"):
        if path.suffix in {".c", ".h", ".inl", ".pl", ".S"} and path.is_file():
            for line in read(path).splitlines():
                if re.search(r"\bCopyright\b.*\d{4}", line):
                    lines.add(line.strip(" \t/*#"))
    return "\n".join(sorted(lines))


def html_text(html):
    parts = []
    parser = HTMLParser()
    parser.handle_data = parts.append
    parser.feed(html)
    parser.close()
    return re.sub(r"\n([ \t]*\n)+", "\n\n", "".join(parts)).strip()


def fenced(text):
    longest = max(map(len, re.findall(r"`+", text)), default=0)
    fence = "`" * max(3, longest + 1)
    return f"{fence}text\n{text}\n{fence}"


def crate_texts(package):
    """Yield (label, text) for every notice shipped in one crate."""
    name = package["name"]
    root = Path(package["manifest_path"]).parent
    files = license_files(root)
    declared = package.get("license_file")
    if declared and root / declared not in files:
        files.append(root / declared)
    for path in files:
        label = path.relative_to(root) if path.is_relative_to(root) else path.name
        yield Path(label).as_posix(), read(path)
    if not files and (entry := BUNDLED_LICENSES.get((name, package["version"]))):
        expected_license, bundled = entry
        if package.get("license") != expected_license:
            sys.exit(
                f"notices.py: {name} {package['version']} license "
                f"{package.get('license')!r} != {expected_license!r}"
            )
        for label, relpath in bundled:
            try:
                text = read(ROOT / relpath)
            except OSError as error:
                sys.exit(f"notices.py: missing bundled notice {relpath}: {error}")
            if not text:
                sys.exit(f"notices.py: empty bundled notice {relpath}")
            if label == APACHE_SELECTED_LABEL and (
                "Apache License" not in text or "Version 2.0, January 2004" not in text
            ):
                sys.exit(f"notices.py: {relpath} is not Apache-2.0 license text")
            yield label, text
    for file, first, last in EXCERPTS.get(name, ()):
        try:
            yield f"{file} (excerpt)", excerpt(read(root / file), first, last)
        except (OSError, ValueError) as error:
            sys.exit(f"notices.py: review the {name} notice in {file}: {error}")
    if name in HEADER_COPYRIGHTS:
        yield "source file headers", header_copyrights(root)


def std_texts():
    """Yield (label, text) for the statically linked Rust standard library."""
    docs = Path(run("rustc", "--print", "sysroot").strip()) / "share/doc/rust"
    notices = html_text(read(docs / "COPYRIGHT-library.html"))
    yield "COPYRIGHT-library.html", notices
    for path in sorted((docs / "licenses").glob("*.txt")):
        if path.stem in notices:
            yield f"licenses/{path.name}", read(path)


def render(packages, std, rustc, lock_hash, target=TARGET):
    rows = []
    users = defaultdict(list)  # Identical texts are printed once.
    missing = []
    for package in packages:
        title = f"{package['name']} {package['version']}"
        texts = [(label, text) for label, text in crate_texts(package) if text]
        if not texts:
            missing.append(title)
        for label, text in texts:
            users[text].append(f"{title}: {label}")
        source = f"https://crates.io/crates/{package['name']}/{package['version']}"
        if not (package["source"] or "").startswith("registry+"):
            source = package["source"]
        license_label = package["license"] or "see text"
        if any(label == APACHE_SELECTED_LABEL for label, _ in texts):
            license_label = f"Apache-2.0 (selected from {license_label})"
        rows.append(f"| [{title}]({source}) | {license_label} |")
    if missing:
        sys.exit(f"notices.py: no license text shipped by: {', '.join(missing)}")
    for label, text in std:
        users[text].append(f"Rust standard library: {label}")
    parts = [
        "# Third-party notices",
        f"For the {target} CPU builds of {' and '.join(BINARIES)}.\n"
        "Generated by `scripts/notices.py`; do not edit. Each link leads to the\n"
        "source code of that exact version.",
        f"- Cargo.lock SHA-256: `{lock_hash}`\n- Standard library: `{rustc}`",
        "## Components",
        "\n".join(["| Component | License |", "| --- | --- |", *rows]),
        "## Texts",
    ]
    for text, labels in users.items():
        parts += ["\n".join(f"- {label}" for label in labels), fenced(text)]
    return "\n\n".join(parts) + "\n"


def main():
    target = re.search(r"^host: (\S+)", run("rustc", "-vV"), re.M)[1]
    if target not in OS_NAMES:
        sys.exit(f"notices.py: unsupported host {target}; need one of {sorted(OS_NAMES)}")
    selected = [arg for name in BINARIES for arg in ("-p", name)]
    # cargo tree applies the features of these two binaries only; cargo
    # metadata resolves the whole workspace but knows licenses and paths.
    linked = parse_tree(
        run(
            *("cargo", "tree", "--locked", "--offline", "--target", target),
            *("--edges", "normal", "--prefix", "none", "--format", "{p}"),
            *selected,
        )
    )
    metadata = json.loads(
        run(
            *("cargo", "metadata", "--locked", "--offline", "--format-version", "1"),
            *("--filter-platform", target),
        )
    )
    found = {(p["name"], p["version"]): p for p in metadata["packages"]}
    if unknown := linked - found.keys():
        sys.exit(f"notices.py: not in cargo metadata: {sorted(unknown)}")
    # Workspace crates have no source; the project LICENSE and NOTICE cover them.
    packages = [found[key] for key in sorted(linked) if found[key]["source"]]
    lock_hash = hashlib.sha256((ROOT / "Cargo.lock").read_bytes()).hexdigest()
    rustc = run("rustc", "--version").strip()
    text = render(packages, std_texts(), rustc, lock_hash, target)
    # Transcribe.cpp contains adapted code whose notices live upstream.
    for name in ("native.md", "model-ports.md"):
        notice = read(ROOT / "docs" / "notices" / name)
        if not notice.strip():
            sys.exit(f"notices.py: empty attribution file: {name}")
        # The attribution text names the Linux runners; name the built OS instead.
        text += "\n\n" + notice.replace("The Linux alpha", f"The {OS_NAMES[target]} alpha")
    OUTPUT.write_text(text.rstrip() + "\n", encoding="utf-8", newline="\n")
    print(f"{OUTPUT.name}: {len(packages)} crates and the Rust standard library")


if __name__ == "__main__":
    main()
