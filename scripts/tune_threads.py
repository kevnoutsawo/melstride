#!/usr/bin/env python3
"""Recommend a CPU thread count for a runner/model pair. Never changes settings."""
import argparse
import json
import os
from pathlib import Path

from perf_runner import measure, cpu_identifier, sha256_file


def positive_int(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return value


def thread_list(text):
    return [positive_int(part) for part in text.split(",")]


def existing_file(text):
    path = Path(text)
    if not path.is_file():
        raise argparse.ArgumentTypeError(f"not a file: {text}")
    return path.resolve()


def file_stamp(name, path):
    stat = path.stat()
    return {
        name + "_path": str(path.resolve()),
        name + "_size": str(stat.st_size),
        name + "_mtime_ns": str(stat.st_mtime_ns),
    }


def recommend(runner, model, wav, threads, runs):
    available = len(os.sched_getaffinity(0))
    # Keep the requested order: the first entry is the transcript baseline.
    candidates = list(dict.fromkeys(min(count, available) for count in threads))
    results = [
        {"threads": count, **measure(runner, model, wav, count, runs)}
        for count in candidates
    ]
    baseline = results[0]["transcript_sha256"]
    for result in results:
        result["accepted"] = result["transcript_sha256"] == baseline
    best = min(
        (result for result in results if result["accepted"]),
        key=lambda result: (result["p50_ms"], result["threads"]),
    )
    return {
        **file_stamp("runner", runner),
        **file_stamp("model", model),
        "recommended_threads": best["threads"],
        "cpu": cpu_identifier(),
        "available_cpus": available,
        "model_sha256": sha256_file(model),
        "runner_sha256": sha256_file(runner),
        "runs": runs,
        "baseline_threads": results[0]["threads"],
        "results": results,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runner", type=existing_file)
    parser.add_argument("model", type=existing_file)
    parser.add_argument("wav", type=existing_file)
    parser.add_argument(
        "--threads",
        type=thread_list,
        default=[2, 4, 6],
        help="comma-separated counts; the first is the transcript baseline",
    )
    parser.add_argument("--runs", type=positive_int, default=5)
    args = parser.parse_args(argv)
    print(json.dumps(recommend(**vars(args)), indent=2))


if __name__ == "__main__":
    main()
