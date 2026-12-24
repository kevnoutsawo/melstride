#!/usr/bin/env python3
"""Benchmark one melstride transcription runner process over its stdio protocol.

cold_ms spans process spawn through the first (warmup) transcript. ipc_p50_ms is
the median of wall round trip minus timings.run_ms, so it covers framing, JSON parsing
and other work the runner does outside session.run().
"""
import argparse
import hashlib
import json
import math
import os
import platform
import signal
import statistics
import struct
import subprocess
import sys
import threading
import time
import wave
from array import array
from contextlib import suppress
from pathlib import Path

HEADER = struct.Struct("<IB")
KIND_JSON, KIND_PCM = 1, 2
SAMPLE_RATE = 16_000
MAX_SAMPLES = SAMPLE_RATE * 600
MAX_JSON_BYTES = 1 << 20
MAX_THREADS = 1024
MAX_RUNS = 10_000


def load_pcm(path):
    """Return a 16 kHz mono s16 WAV as f32LE bytes."""
    with wave.open(str(path), "rb") as wav:
        if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) != (1, 2, SAMPLE_RATE):
            raise ValueError("WAV must be 16 kHz mono s16")
        count = wav.getnframes()
        if not 0 < count <= MAX_SAMPLES:
            raise ValueError(f"WAV must contain 1..{MAX_SAMPLES} samples")
        raw = wav.readframes(count)
    if len(raw) != count * 2:
        raise ValueError("WAV is truncated")
    samples = array("h", raw)
    if sys.byteorder == "big":
        samples.byteswap()
    pcm = array("f", (s / 32768.0 for s in samples))
    if sys.byteorder == "big":
        pcm.byteswap()
    return pcm.tobytes()


def write_frame(pipe, kind, payload):
    pipe.write(HEADER.pack(len(payload), kind))
    pipe.write(payload)


def read_exact(pipe, size):
    data = pipe.read(size)
    if len(data) != size:
        raise EOFError("runner closed its output early")
    return data


def read_json(pipe):
    size, kind = HEADER.unpack(read_exact(pipe, HEADER.size))
    if kind != KIND_JSON or not 0 < size <= MAX_JSON_BYTES:
        raise RuntimeError(f"unexpected runner frame: kind={kind}, size={size}")
    message = json.loads(read_exact(pipe, size))
    if not isinstance(message, dict):
        raise RuntimeError("runner sent a non-object JSON frame")
    if message.get("ok") is False or message.get("error"):
        raise RuntimeError("runner reported an error")
    return message


def transcribe(proc, request_id, pcm):
    """Return (wall_ms, run_ms, transcript digest) for one request."""
    request = json.dumps({"id": request_id, "op": "transcribe"}).encode()
    start = time.perf_counter()
    write_frame(proc.stdin, KIND_JSON, request)
    write_frame(proc.stdin, KIND_PCM, pcm)
    proc.stdin.flush()
    reply = read_json(proc.stdout)
    wall_ms = (time.perf_counter() - start) * 1000
    text, timings = reply.get("text"), reply.get("timings")
    if reply.get("id") != request_id or reply.get("ok") is not True or not isinstance(text, str):
        raise RuntimeError("malformed transcribe response")
    run_ms = timings.get("run_ms") if isinstance(timings, dict) else None
    if type(run_ms) not in (int, float) or not math.isfinite(run_ms) or run_ms < 0:
        raise RuntimeError("response lacks a valid timings.run_ms")
    return wall_ms, run_ms, hashlib.sha256(text.encode()).hexdigest()


def peak_rss_kib(pid):
    for line in Path(f"/proc/{pid}/status").read_text().splitlines():
        if line.startswith("VmHWM:"):
            return int(line.split()[1])
    raise RuntimeError("VmHWM is unavailable")


def measure(runner, model, wav, threads, runs, timeout=600.0):
    """Warm up once, then time `runs` requests; `timeout` bounds the whole session."""
    if not 1 <= threads <= MAX_THREADS or not 1 <= runs <= MAX_RUNS:
        raise ValueError(f"need threads 1..{MAX_THREADS} and runs 1..{MAX_RUNS}")
    if not 0 < timeout <= 86_400:
        raise ValueError("timeout must be in (0, 86400] seconds")
    runner, model = Path(runner).resolve(strict=True), Path(model).resolve(strict=True)
    pcm = load_pcm(wav)
    command = [str(runner), "--model", str(model), "--threads", str(threads)]
    expired = threading.Event()
    start = time.perf_counter()
    # stderr is discarded so runner logs can never leak transcript text.
    proc = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=subprocess.DEVNULL, start_new_session=True)

    def kill():
        with suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGKILL)

    def expire():
        expired.set()
        kill()

    watchdog = threading.Timer(timeout, expire)
    watchdog.daemon = True
    try:
        watchdog.start()
        ready = read_json(proc.stdout)
        if ready.get("ready") is not True or ready.get("protocol") != 1:
            raise RuntimeError("invalid runner handshake")
        digest = transcribe(proc, 1, pcm)[2]
        cold_ms = (time.perf_counter() - start) * 1000
        results = [transcribe(proc, i + 2, pcm) for i in range(runs)]
        rss = peak_rss_kib(proc.pid)
    except (EOFError, OSError, RuntimeError) as exc:
        if expired.is_set():
            raise TimeoutError(f"runner exceeded {timeout:g}s") from exc
        raise
    finally:
        watchdog.cancel()
        if watchdog.ident is not None:
            watchdog.join()
        with suppress(OSError):
            proc.stdin.close()
        try:
            status = proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            kill()
            proc.wait()
            raise RuntimeError("runner did not shut down")
        finally:
            proc.stdout.close()
    if status or expired.is_set():
        raise RuntimeError("runner exited abnormally")
    if any(result[2] != digest for result in results):
        raise RuntimeError("transcript changed between runs")
    walls = sorted(result[0] for result in results)
    return {
        "p50_ms": statistics.median(walls),
        "p95_ms": walls[math.ceil(0.95 * runs) - 1],
        "transcript_sha256": digest,
        "peak_rss_kib": rss,
        "ipc_p50_ms": statistics.median(wall - run for wall, run, _ in results),
        "cold_ms": cold_ms,
    }


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as source:
        while chunk := source.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def cpu_identifier():
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            key, _, value = line.partition(":")
            if key.strip() == "model name" and value.strip():
                return value.strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Benchmark a melstride runner")
    for name in ("runner", "model", "wav"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--runs", type=int, default=20)
    parser.add_argument("--timeout", type=float, default=600.0)
    try:
        args = parser.parse_args()
        report = measure(**vars(args))
        report.update(threads=args.threads, runs=args.runs,
                      machine=cpu_identifier() + "/" + str(len(os.sched_getaffinity(0))),
                      model_sha256=sha256_file(args.model), wav_sha256=sha256_file(args.wav),
                      runner_sha256=sha256_file(args.runner))
        print(json.dumps(report, indent=2))
    except (EOFError, OSError, RuntimeError, ValueError, wave.Error) as exc:
        sys.exit(f"error: {exc}")
