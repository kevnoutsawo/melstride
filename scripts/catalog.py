#!/usr/bin/env python3
"""Print a Melstride backend catalog for the Linux x86_64 runners in a directory.

Nothing is uploaded. With --base-url, publish the same files there yourself.
"""

import argparse
import hashlib
import json
import os
import re
import stat
import struct
import sys
from pathlib import Path
from urllib.parse import urlsplit

TRANSCRIBE_V3 = "transcribe-x86-64-v3"
# transcribe-vulkan is the opt-in GPU runner (baseline x86-64, selected only by
# MELSTRIDE_VULKAN_DEVICE). It is an ordinary optional entry: a CPU install
# never downloads it, because the engine installs one catalog key at a time.
RUNNERS = (
    "transcribe",
    TRANSCRIBE_V3,
    "transcribe-x86-64-v4",
    "transcribe-vulkan",
    "llama",
    "onnx",
)
MAX_BYTES = 1 << 30  # The engine rejects binaries over 1 GiB.
CHUNK_BYTES = 1 << 20
MANIFEST = Path(__file__).resolve().parents[1] / "Cargo.toml"


def workspace_version(manifest):
    # Python 3.10 has no tomllib, so read the one line we need.
    section = None
    for line in manifest.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line.startswith("["):
            section = line.split("#")[0].strip()
        elif section == "[workspace.package]":
            match = re.fullmatch(
                r'version\s*=\s*"([0-9]+\.[0-9]+\.[0-9]+(?:[-+][0-9A-Za-z.+-]+)?)"\s*(?:#.*)?',
                line,
            )
            if match:
                return match[1]
    raise ValueError(f"no valid [workspace.package] version in {manifest}")


def check_base_url(url):
    # Check raw characters first: urlsplit silently strips some of them.
    if not re.fullmatch(r"[!-~]+", url) or any(c in url for c in '\\?#"<>'):
        raise ValueError("base URL has unsafe characters, a query or a fragment")
    parts = urlsplit(url)
    _ = parts.port  # Raises ValueError when the port is invalid.
    if not url.startswith("https://") or not parts.hostname or "@" in parts.netloc:
        raise ValueError("base URL must be HTTPS with a host and no credentials")
    return url.rstrip("/")


def is_linux_x86_64(header):
    if len(header) < 64 or header[:6] != b"\x7fELF\x02\x01":
        return False
    kind, machine = struct.unpack_from("<HH", header, 16)
    return kind in (2, 3) and machine == 62  # ET_EXEC or ET_DYN, EM_X86_64


def package(path, source):
    source.encode("utf-8")  # The engine needs valid Unicode paths.
    # O_NOFOLLOW rejects symlinks; O_NONBLOCK avoids hanging on a FIFO.
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC)
    with open(fd, "rb") as file:
        info = os.fstat(file.fileno())
        if not stat.S_ISREG(info.st_mode):
            raise ValueError(f"{path}: not a regular file")
        if not 0 < info.st_size <= MAX_BYTES:
            raise ValueError(f"{path}: size must be between 1 byte and 1 GiB")
        if not is_linux_x86_64(file.read(64)):
            raise ValueError(f"{path}: not a Linux x86_64 ELF binary")
        file.seek(0)
        digest = hashlib.sha256()
        size = 0
        while size <= info.st_size and (chunk := file.read(CHUNK_BYTES)):
            digest.update(chunk)
            size += len(chunk)
    if size != info.st_size:
        raise ValueError(f"{path}: changed while reading")
    return {"source": source, "bytes": size, "sha256": digest.hexdigest()}


def build_catalog(directory, base_url=None, manifest=MANIFEST, transcribe_v3=False):
    directory = Path(directory).resolve(strict=True)
    if base_url is not None:
        base_url = check_base_url(base_url)
    runners = {}
    for name in RUNNERS:
        path = directory / f"melstride-runner-{name}"
        source = str(path) if base_url is None else f"{base_url}/{path.name}"
        key = TRANSCRIBE_V3 if transcribe_v3 and name == "transcribe" else name
        try:
            entry = package(path, source)
        except FileNotFoundError:
            if key != name:  # Explicitly requested, so it must exist.
                raise
            print(f"note: {path.name} not found, omitted", file=sys.stderr)
            continue
        if key in runners:
            raise ValueError(f"{path}: conflicts with --transcribe-v3, both provide {key}")
        runners[key] = entry
    if not runners:
        raise ValueError(f"no melstride-runner-NAME files in {directory}")
    return {
        "engine": workspace_version(manifest),
        "os": "linux",
        "arch": "x86_64",
        "runners": runners,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", metavar="DIR", help="directory of raw runner binaries")
    parser.add_argument(
        "--base-url", metavar="HTTPS", help="HTTPS prefix (default: absolute local paths)"
    )
    parser.add_argument(
        "--transcribe-v3",
        action="store_true",
        help=f"list melstride-runner-transcribe as {TRANSCRIBE_V3} (for AVX2-only builds)",
    )
    args = parser.parse_args()
    try:
        catalog = build_catalog(
            args.directory, args.base_url, transcribe_v3=args.transcribe_v3
        )
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps([catalog], indent=2))


if __name__ == "__main__":
    main()
