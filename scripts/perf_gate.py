#!/usr/bin/env python3
"""Compare two JSON run reports; exit 1 on a failed gate, 2 on invalid input."""

import argparse
import json
import math
import re
import sys

MIN_RUNS = 10
MAX_IPC_P50_MS = 1.0
WORKLOAD = ("machine", "model_sha256", "wav_sha256", "threads", "runs")
HASHES = ("model_sha256", "wav_sha256", "transcript_sha256")
RELATIVE = ("p50_ms", "p95_ms", "peak_rss_kib")


def is_number(value):
    # bool is an int subclass, so exclude it explicitly.
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def validate(report):
    """Raise ValueError unless report is a well-formed run report."""
    if not isinstance(report, dict):
        raise ValueError("report must be a JSON object")
    machine = report.get("machine")
    if not isinstance(machine, str) or not machine.strip():
        raise ValueError("machine must be a non-empty string")
    for key in HASHES:
        value = report.get(key)
        if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
            raise ValueError(f"{key} must be 64 lowercase hex digits")
    for key, minimum in (("threads", 1), ("runs", MIN_RUNS)):
        value = report.get(key)
        if type(value) is not int or value < minimum:
            raise ValueError(f"{key} must be an integer >= {minimum}")
    for key in RELATIVE:
        if not is_number(report.get(key)) or report[key] <= 0:
            raise ValueError(f"{key} must be a finite number > 0")
    if not is_number(report.get("ipc_p50_ms")) or report["ipc_p50_ms"] < 0:
        raise ValueError("ipc_p50_ms must be a finite number >= 0")
    if report["p95_ms"] < report["p50_ms"]:
        raise ValueError("p95_ms must be >= p50_ms")
    backend = report.get("backend")
    if backend is not None:
        if backend not in ("cpu", "vulkan"):
            raise ValueError("backend must be 'cpu' or 'vulkan'")
        if backend == "vulkan":
            if report.get("backend_verified") is not True:
                raise ValueError("vulkan report must have backend_verified=True")
            marker = report.get("backend_marker")
            if not isinstance(marker, dict) or marker.get("hardware_gpu") is not True:
                raise ValueError("vulkan report must include hardware_gpu=True marker")


def compare(baseline, candidate, max_regression=10.0):
    """Return gate failures for two validated reports."""
    failures = [
        f"{key} mismatch: {baseline[key]!r} != {candidate[key]!r}"
        for key in WORKLOAD
        if baseline[key] != candidate[key]
    ]
    if baseline.get("backend") != candidate.get("backend"):
        failures.append(
            f"backend mismatch: {baseline.get('backend')!r} != {candidate.get('backend')!r}"
        )
    if failures:
        return failures  # Different workloads: metrics are not comparable.
    if baseline["transcript_sha256"] != candidate["transcript_sha256"]:
        failures.append("transcript changed")
    for key in RELATIVE:
        old, new = baseline[key], candidate[key]
        if new * 100 > old * (100 + max_regression):
            failures.append(
                f"{key} regressed {(new / old - 1) * 100:.2f}%: {old} -> {new}"
                f" (limit {max_regression:g}%)"
            )
    if candidate["ipc_p50_ms"] > MAX_IPC_P50_MS:
        failures.append(
            f"ipc_p50_ms {candidate['ipc_p50_ms']} exceeds {MAX_IPC_P50_MS:g} ms"
        )
    return failures


def load(path):
    try:
        with open(path, encoding="utf-8") as file:
            report = json.load(file)
        validate(report)
    except (OSError, ValueError) as error:
        raise ValueError(f"{path}: {error}") from error
    return report


def percentage(text):
    value = float(text)
    if not math.isfinite(value) or value < 0:
        raise argparse.ArgumentTypeError("must be a finite number >= 0")
    return value


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline")
    parser.add_argument("candidate")
    parser.add_argument(
        "--max-regression",
        type=percentage,
        default=10.0,
        metavar="PERCENT",
        help="allowed p50, p95 and peak RSS increase (default: %(default)s)",
    )
    args = parser.parse_args(argv)
    try:
        baseline, candidate = load(args.baseline), load(args.candidate)
    except ValueError as error:
        print(f"INVALID: {error}", file=sys.stderr)
        return 2
    failures = compare(baseline, candidate, args.max_regression)
    for failure in failures:
        print(f"FAIL: {failure}", file=sys.stderr)
    if failures:
        return 1
    print("PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
