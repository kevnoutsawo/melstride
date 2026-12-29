#!/usr/bin/env python3
"""Transcribe one or more local WAV files with a reusable Melstride Session."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

_SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from melstride import ENV_LIBRARY_PATH, MelstrideError, Session  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Transcribe local WAV files using melstride_ffi."
    )
    parser.add_argument("model", help="Model identifier (for example, whisper:tiny)")
    parser.add_argument(
        "wav",
        nargs="+",
        type=Path,
        help="Path(s) to local WAV file(s)",
    )
    args = parser.parse_args(argv)

    try:
        with Session(args.model) as session:
            for wav_path in args.wav:
                text = session.transcribe_wav(wav_path)
                if len(args.wav) > 1:
                    print(f"{wav_path}: {text}")
                else:
                    print(text)
    except (MelstrideError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        if ENV_LIBRARY_PATH not in os.environ:
            print(
                f"hint: set {ENV_LIBRARY_PATH} to the absolute path of libmelstride_ffi",
                file=sys.stderr,
            )
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
