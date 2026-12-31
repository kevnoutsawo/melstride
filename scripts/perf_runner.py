#!/usr/bin/env python3
"""Benchmark a melstride transcription runner over its stdio protocol.

Supports single-backend measurement (CPU default, or opt-in Vulkan via
MELSTRIDE_VULKAN_DEVICE) and direct CPU vs Vulkan comparison on identical
model and clip digests.

cold_ms spans process spawn through the first (warmup) transcript. ready_ms
spans process spawn through the runner's ready handshake. ipc_p50_ms is the
median of wall round trip minus timings.run_ms, so it covers framing, JSON
parsing and other work the runner does outside session.run().
"""
import argparse
import hashlib
import json
import math
import os
import platform
import re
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
MAX_STDERR_LINE_BYTES = 64 * 1024
MAX_THREADS = 1024
MAX_RUNS = 10_000
VULKAN_ENV_VAR = "MELSTRIDE_VULKAN_DEVICE"
BACKEND_MARKER_PREFIX = "runner: backend_selected "
BACKEND_MARKER_PREFIX_BYTES = BACKEND_MARKER_PREFIX.encode("utf-8")
MARKER_WAIT_S = 0.5
SOFTWARE_RENDERER_SUBSTRINGS = (
    "llvmpipe",
    "lavapipe",
    "swiftshader",
    "softpipe",
    "microsoft basic render",
    "software",
    "paravirtual",
    "virtio",
    "svga3d",
    "emulated",
)
SOFTWARE_RENDERER_WORDS = frozenset(("cpu", "warp"))
HARDWARE_GPU_TYPES = frozenset(("gpu", "igpu"))
VALID_BACKENDS = ("cpu", "vulkan")


def _is_non_negative_int(value):
    return type(value) is int and value >= 0


def _is_finite_non_negative(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def _ratio(numerator, denominator):
    if not (_is_finite_non_negative(numerator) and _is_finite_non_negative(denominator)):
        return None
    if denominator <= 0:
        return None
    return numerator / denominator


def is_software_renderer(name):
    """Return True if a Vulkan device name looks like a CPU/software renderer."""
    lower = name.lower()
    if any(token in lower for token in SOFTWARE_RENDERER_SUBSTRINGS):
        return True
    words = re.findall(r"[a-z0-9]+", lower)
    return any(word in SOFTWARE_RENDERER_WORDS for word in words)


def normalize_transcript(text):
    """Normalize text for case/punctuation-insensitive digest comparison."""
    return " ".join(re.findall(r"\w+", text.lower()))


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


def read_json(pipe, *, allow_ready_error=False):
    size, kind = HEADER.unpack(read_exact(pipe, HEADER.size))
    if kind != KIND_JSON or not 0 < size <= MAX_JSON_BYTES:
        raise RuntimeError(f"unexpected runner frame: kind={kind}, size={size}")
    message = json.loads(read_exact(pipe, size))
    if not isinstance(message, dict):
        raise RuntimeError("runner sent a non-object JSON frame")
    if allow_ready_error and message.get("ready") is False:
        err = message.get("error")
        if isinstance(err, str) and err.strip():
            # Startup errors happen before any audio is sent; safe to surface concisely.
            raise RuntimeError(f"runner startup failed: {err.strip()[:240]}")
        raise RuntimeError("runner startup failed")
    if message.get("ok") is False or message.get("error"):
        raise RuntimeError("runner reported an error")
    return message


def transcribe(proc, request_id, pcm):
    """Return (wall_ms, run_ms, sha256, normalized_sha256, chars, words)."""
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
    digest = hashlib.sha256(text.encode()).hexdigest()
    norm_digest = hashlib.sha256(normalize_transcript(text).encode()).hexdigest()
    return wall_ms, run_ms, digest, norm_digest, len(text), len(text.split())


def peak_rss_kib(pid):
    for line in Path(f"/proc/{pid}/status").read_text().splitlines():
        if line.startswith("VmHWM:"):
            return int(line.split()[1])
    raise RuntimeError("VmHWM is unavailable")


def _parse_marker_object(raw):
    """Validate and return a sanitized dict for `runner: backend_selected`."""
    if not isinstance(raw, dict):
        raise RuntimeError("backend stderr marker must be a JSON object")
    backend = raw.get("backend")
    if backend not in VALID_BACKENDS:
        raise RuntimeError(f"invalid backend in stderr marker: {backend!r}")
    device_index = raw.get("device_index")
    if device_index is not None and not _is_non_negative_int(device_index):
        raise RuntimeError(f"invalid device_index in stderr marker: {device_index!r}")
    device_name = raw.get("device_name")
    if not isinstance(device_name, str) or not device_name.strip():
        raise RuntimeError("stderr marker missing non-empty device_name")
    device = raw.get("device")
    if not isinstance(device, str) or not device.strip():
        raise RuntimeError("stderr marker missing non-empty device")
    device_type = raw.get("device_type")
    if not isinstance(device_type, str) or not device_type.strip():
        raise RuntimeError("stderr marker missing non-empty device_type")
    hardware_gpu = raw.get("hardware_gpu")
    if type(hardware_gpu) is not bool:
        raise RuntimeError(f"invalid hardware_gpu in stderr marker: {hardware_gpu!r}")
    vram_mb = raw.get("vram_mb")
    if not _is_non_negative_int(vram_mb):
        raise RuntimeError(f"invalid vram_mb in stderr marker: {vram_mb!r}")
    return {
        "backend": backend,
        "device_index": device_index,
        "device_name": device_name,
        "device": device,
        "device_type": device_type,
        "hardware_gpu": hardware_gpu,
        "vram_mb": vram_mb,
    }


def verify_backend(requested_backend, vulkan_device, ready, markers, marker_errors,
                   *, require_marker=False):
    """Verify runner handshake and stderr marker against requested backend; reject fallback."""
    if marker_errors:
        raise RuntimeError(marker_errors[0])
    if len(markers) > 1:
        raise RuntimeError(f"runner emitted multiple backend markers ({len(markers)})")
    marker = _parse_marker_object(markers[0]) if markers else None
    ready_backend = ready.get("backend")
    ready_device = ready.get("device")
    ready_vram = ready.get("vram_mb")

    if requested_backend == "vulkan":
        if ready_backend != "vulkan":
            raise RuntimeError(
                f"vulkan fallback detected: handshake reported backend={ready_backend!r}"
            )
        if marker is None:
            raise RuntimeError(
                "missing verified Vulkan stderr marker (fallback or unsupported runner)"
            )
        if marker["backend"] != "vulkan":
            raise RuntimeError(
                f"vulkan fallback detected: stderr marker reported backend={marker['backend']!r}"
            )
        if marker["hardware_gpu"] is not True:
            raise RuntimeError(
                f"vulkan fallback/non-hardware device rejected: hardware_gpu={marker['hardware_gpu']!r}"
            )
        if marker["device_type"].lower() not in HARDWARE_GPU_TYPES:
            raise RuntimeError(
                f"vulkan non-GPU device_type rejected: {marker['device_type']!r}"
            )
        if marker["device_index"] != vulkan_device:
            raise RuntimeError(
                f"vulkan device_index mismatch: expected {vulkan_device}, got {marker['device_index']!r}"
            )
        expected_device_name = f"vulkan{vulkan_device}"
        if marker["device_name"].lower() != expected_device_name:
            raise RuntimeError(
                f"vulkan device_name mismatch: expected 'Vulkan{vulkan_device}', "
                f"got {marker['device_name']!r}"
            )
        if is_software_renderer(marker["device"]) or is_software_renderer(marker["device_name"]):
            raise RuntimeError(
                f"vulkan software/virtual renderer rejected: {marker['device']!r}"
            )
        if isinstance(ready_device, str) and ready_device and ready_device != marker["device"]:
            raise RuntimeError(
                f"vulkan device mismatch between handshake ({ready_device!r}) "
                f"and stderr marker ({marker['device']!r})"
            )
        if _is_non_negative_int(ready_vram) and ready_vram != marker["vram_mb"]:
            raise RuntimeError(
                f"vulkan vram_mb mismatch between handshake ({ready_vram}) "
                f"and stderr marker ({marker['vram_mb']})"
            )
        return marker, True

    # CPU mode (explicit "cpu" or default None).
    if isinstance(ready_backend, str) and ready_backend and ready_backend != "cpu":
        raise RuntimeError(f"expected cpu backend, handshake reported backend={ready_backend!r}")
    if marker is None:
        if require_marker:
            raise RuntimeError("missing verified CPU stderr marker")
        return None, False
    if marker["backend"] != "cpu":
        raise RuntimeError(
            f"expected cpu backend, stderr marker reported backend={marker['backend']!r}"
        )
    if marker["hardware_gpu"] is not False:
        raise RuntimeError("expected cpu backend, stderr marker reported hardware_gpu=True")
    if marker["device_index"] is not None:
        raise RuntimeError(
            f"expected cpu device_index=None, stderr marker reported {marker['device_index']!r}"
        )
    if marker["device_type"].lower() != "cpu":
        raise RuntimeError(
            f"expected cpu device_type='cpu', stderr marker reported {marker['device_type']!r}"
        )
    if isinstance(ready_device, str) and ready_device and ready_device != marker["device"]:
        raise RuntimeError(
            f"cpu device mismatch between handshake ({ready_device!r}) "
            f"and stderr marker ({marker['device']!r})"
        )
    return marker, True


def _validate_backend_args(backend, vulkan_device):
    if backend is not None and backend not in VALID_BACKENDS:
        raise ValueError(f"backend must be one of {VALID_BACKENDS}, got {backend!r}")
    if backend == "vulkan":
        dev = 0 if vulkan_device is None else vulkan_device
        if not _is_non_negative_int(dev):
            raise ValueError("vulkan_device must be a non-negative integer")
        return "vulkan", dev
    if vulkan_device is not None:
        raise ValueError("vulkan_device is only valid with backend='vulkan'")
    return backend, None


def _child_env(backend, vulkan_device):
    env = os.environ.copy()
    if backend == "vulkan":
        env[VULKAN_ENV_VAR] = str(vulkan_device)
    else:
        env.pop(VULKAN_ENV_VAR, None)
    return env


def measure(runner, model, wav, threads, runs, timeout=600.0, *,
            backend=None, vulkan_device=None, require_marker=False):
    """Warm up once, then time `runs` requests; `timeout` bounds the whole session.

    When `backend` is None or 'cpu', MELSTRIDE_VULKAN_DEVICE is unset so the
    runner stays on its CPU default. When `backend` is 'vulkan',
    MELSTRIDE_VULKAN_DEVICE is set to `vulkan_device` (default 0) and both the
    handshake and stderr `runner: backend_selected` marker are strictly verified
    to reject CPU fallback or software renderers.
    """
    if not 1 <= threads <= MAX_THREADS or not 1 <= runs <= MAX_RUNS:
        raise ValueError(f"need threads 1..{MAX_THREADS} and runs 1..{MAX_RUNS}")
    if not 0 < timeout <= 86_400:
        raise ValueError("timeout must be in (0, 86400] seconds")
    backend, vulkan_device = _validate_backend_args(backend, vulkan_device)
    runner, model = Path(runner).resolve(strict=True), Path(model).resolve(strict=True)
    pcm = load_pcm(wav)
    audio_duration_s = len(pcm) / (4 * SAMPLE_RATE)
    command = [str(runner), "--model", str(model), "--threads", str(threads)]
    env = _child_env(backend, vulkan_device)
    expired = threading.Event()
    markers = []
    marker_errors = []
    marker_event = threading.Event()
    start = time.perf_counter()
    # Stderr is drained line-by-line only for the fixed backend marker; raw
    # stderr lines are never retained or emitted so transcript text cannot leak.
    proc = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, env=env, start_new_session=True)

    def drain_stderr():
        at_line_start = True
        try:
            while chunk := proc.stderr.readline(MAX_STDERR_LINE_BYTES):
                ended = chunk.endswith(b"\n")
                if at_line_start and chunk.startswith(BACKEND_MARKER_PREFIX_BYTES):
                    if not ended:
                        marker_errors.append("backend stderr marker exceeded line size limit")
                    else:
                        line = chunk.decode("utf-8", errors="replace").rstrip("\r\n")
                        payload = line[len(BACKEND_MARKER_PREFIX):]
                        try:
                            parsed = json.loads(payload)
                        except json.JSONDecodeError as exc:
                            marker_errors.append(f"invalid backend stderr marker JSON: {exc}")
                        else:
                            markers.append(parsed)
                    marker_event.set()
                at_line_start = ended
        finally:
            with suppress(OSError):
                proc.stderr.close()

    stderr_thread = threading.Thread(target=drain_stderr, daemon=True)
    stderr_thread.start()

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
        ready = read_json(proc.stdout, allow_ready_error=True)
        ready_ms = (time.perf_counter() - start) * 1000
        if ready.get("ready") is not True or ready.get("protocol") != 1:
            raise RuntimeError("invalid runner handshake")
        # Fail fast before timing runs if startup already fell back or emitted a bad marker.
        if backend == "vulkan":
            if ready.get("backend") != "vulkan":
                raise RuntimeError(
                    f"vulkan fallback detected: handshake reported backend={ready.get('backend')!r}"
                )
            if marker_event.wait(timeout=MARKER_WAIT_S):
                verify_backend("vulkan", vulkan_device, ready, list(markers), list(marker_errors),
                               require_marker=True)
        else:
            ready_backend = ready.get("backend")
            if isinstance(ready_backend, str) and ready_backend and ready_backend != "cpu":
                raise RuntimeError(
                    f"expected cpu backend, handshake reported backend={ready_backend!r}"
                )

        warmup = transcribe(proc, 1, pcm)
        digest, norm_digest, chars, words = warmup[2], warmup[3], warmup[4], warmup[5]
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
            stderr_thread.join(timeout=2)
            proc.stdout.close()
    if status or expired.is_set():
        raise RuntimeError("runner exited abnormally")
    if any(result[2] != digest for result in results):
        raise RuntimeError("transcript changed between runs")
    marker, verified = verify_backend(
        backend, vulkan_device, ready, markers, marker_errors,
        require_marker=(backend == "vulkan" or require_marker),
    )
    walls = sorted(result[0] for result in results)
    run_times = sorted(result[1] for result in results)
    p95_index = math.ceil(0.95 * runs) - 1
    p50_ms = statistics.median(walls)
    p95_ms = walls[p95_index]
    run_p50_ms = statistics.median(run_times)
    run_p95_ms = run_times[p95_index]
    rtf_p50 = (p50_ms / 1000.0) / audio_duration_s
    rtf_p95 = (p95_ms / 1000.0) / audio_duration_s
    effective_backend = "vulkan" if backend == "vulkan" else "cpu"
    device = marker["device"] if marker is not None else (
        ready.get("device") if isinstance(ready.get("device"), str) and ready.get("device") else None
    )
    ready_load_ms = ready.get("load_ms") if _is_finite_non_negative(ready.get("load_ms")) else None
    ready_warmup_ms = (
        ready.get("warmup_ms") if _is_finite_non_negative(ready.get("warmup_ms")) else None
    )
    ready_rss_mb = ready.get("rss_mb") if _is_non_negative_int(ready.get("rss_mb")) else None
    vram_mb = marker["vram_mb"] if marker is not None else (
        ready.get("vram_mb") if _is_non_negative_int(ready.get("vram_mb")) else None
    )
    return {
        "backend": effective_backend,
        "vulkan_device": vulkan_device,
        "backend_verified": verified,
        "backend_marker": marker,
        "device": device,
        "audio_duration_s": audio_duration_s,
        "cold_ms": cold_ms,
        "ready_ms": ready_ms,
        "ready_load_ms": ready_load_ms,
        "ready_warmup_ms": ready_warmup_ms,
        "p50_ms": p50_ms,
        "p95_ms": p95_ms,
        "run_p50_ms": run_p50_ms,
        "run_p95_ms": run_p95_ms,
        "rtf_p50": rtf_p50,
        "rtf_p95": rtf_p95,
        "realtime_speed_p50": _ratio(audio_duration_s, p50_ms / 1000.0),
        "realtime_speed_p95": _ratio(audio_duration_s, p95_ms / 1000.0),
        "ipc_p50_ms": statistics.median(wall - run for wall, run, *_ in results),
        "peak_rss_kib": rss,
        "peak_rss_mb": round(rss / 1024.0, 2),
        "ready_rss_mb": ready_rss_mb,
        "vram_mb": vram_mb,
        "transcript_sha256": digest,
        "transcript_normalized_sha256": norm_digest,
        "transcript_chars": chars,
        "transcript_words": words,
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


def _machine_id():
    return cpu_identifier() + "/" + str(len(os.sched_getaffinity(0)))


def _measure_report(runner, model, wav, threads, runs, timeout, *,
                    backend=None, vulkan_device=None, require_marker=False):
    model_sha_before = sha256_file(model)
    wav_sha_before = sha256_file(wav)
    runner_sha = sha256_file(runner)
    report = measure(
        runner, model, wav, threads, runs, timeout,
        backend=backend, vulkan_device=vulkan_device, require_marker=require_marker,
    )
    model_sha_after = sha256_file(model)
    wav_sha_after = sha256_file(wav)
    if model_sha_before != model_sha_after:
        raise RuntimeError("model file changed during benchmark")
    if wav_sha_before != wav_sha_after:
        raise RuntimeError("wav file changed during benchmark")
    report.update(
        threads=threads,
        runs=runs,
        machine=_machine_id(),
        model_sha256=model_sha_before,
        wav_sha256=wav_sha_before,
        runner_sha256=runner_sha,
    )
    return report


def _timing_delta(cpu_val, vk_val):
    if not (_is_finite_non_negative(cpu_val) and _is_finite_non_negative(vk_val)):
        return None
    return {
        "cpu": cpu_val,
        "vulkan": vk_val,
        "delta_ms": vk_val - cpu_val,
        "speedup": _ratio(cpu_val, vk_val),
    }


def compare_reports(cpu, vulkan, *, order="cpu-first"):
    """Build a verified CPU vs Vulkan comparison dict; reject hash or backend violations."""
    if cpu.get("backend") != "cpu":
        raise RuntimeError(f"cpu report has unexpected backend={cpu.get('backend')!r}")
    if vulkan.get("backend") != "vulkan":
        raise RuntimeError(f"vulkan report has unexpected backend={vulkan.get('backend')!r}")
    if vulkan.get("backend_verified") is not True:
        raise RuntimeError("vulkan report lacks verified stderr marker")
    vk_marker = vulkan.get("backend_marker")
    if not isinstance(vk_marker, dict) or vk_marker.get("hardware_gpu") is not True:
        raise RuntimeError("vulkan report lacks verified hardware_gpu=True marker")
    if cpu.get("model_sha256") != vulkan.get("model_sha256"):
        raise RuntimeError("model_sha256 mismatch between cpu and vulkan runs")
    if cpu.get("wav_sha256") != vulkan.get("wav_sha256"):
        raise RuntimeError("wav_sha256 mismatch between cpu and vulkan runs")
    if cpu.get("runs") != vulkan.get("runs"):
        raise RuntimeError("runs count mismatch between cpu and vulkan runs")
    if cpu.get("machine") != vulkan.get("machine"):
        raise RuntimeError("machine mismatch between cpu and vulkan runs")

    exact_match = cpu["transcript_sha256"] == vulkan["transcript_sha256"]
    norm_match = cpu["transcript_normalized_sha256"] == vulkan["transcript_normalized_sha256"]
    delta_rss_kib = vulkan["peak_rss_kib"] - cpu["peak_rss_kib"]
    return {
        "schema_version": 1,
        "order": order,
        "machine": cpu["machine"],
        "audio_duration_s": cpu["audio_duration_s"],
        "hashes": {
            "model_sha256": cpu["model_sha256"],
            "wav_sha256": cpu["wav_sha256"],
            "model_match": True,
            "wav_match": True,
            "cpu_runner_sha256": cpu["runner_sha256"],
            "vulkan_runner_sha256": vulkan["runner_sha256"],
            "same_runner_binary": cpu["runner_sha256"] == vulkan["runner_sha256"],
        },
        "cpu": cpu,
        "vulkan": vulkan,
        "comparison": {
            "cold_ms": _timing_delta(cpu["cold_ms"], vulkan["cold_ms"]),
            "ready_ms": _timing_delta(cpu.get("ready_ms"), vulkan.get("ready_ms")),
            "ready_load_ms": _timing_delta(cpu.get("ready_load_ms"), vulkan.get("ready_load_ms")),
            "ready_warmup_ms": _timing_delta(
                cpu.get("ready_warmup_ms"), vulkan.get("ready_warmup_ms")
            ),
            "p50_ms": _timing_delta(cpu["p50_ms"], vulkan["p50_ms"]),
            "p95_ms": _timing_delta(cpu["p95_ms"], vulkan["p95_ms"]),
            "run_p50_ms": _timing_delta(cpu.get("run_p50_ms"), vulkan.get("run_p50_ms")),
            "run_p95_ms": _timing_delta(cpu.get("run_p95_ms"), vulkan.get("run_p95_ms")),
            "rtf_p50": {
                "cpu": cpu["rtf_p50"],
                "vulkan": vulkan["rtf_p50"],
                "delta": vulkan["rtf_p50"] - cpu["rtf_p50"],
                "cpu_realtime": cpu["rtf_p50"] < 1.0,
                "vulkan_realtime": vulkan["rtf_p50"] < 1.0,
            },
            "rtf_p95": {
                "cpu": cpu["rtf_p95"],
                "vulkan": vulkan["rtf_p95"],
                "delta": vulkan["rtf_p95"] - cpu["rtf_p95"],
                "cpu_realtime": cpu["rtf_p95"] < 1.0,
                "vulkan_realtime": vulkan["rtf_p95"] < 1.0,
            },
            "memory": {
                "cpu_peak_rss_kib": cpu["peak_rss_kib"],
                "vulkan_peak_rss_kib": vulkan["peak_rss_kib"],
                "delta_peak_rss_kib": delta_rss_kib,
                "cpu_peak_rss_mb": cpu["peak_rss_mb"],
                "vulkan_peak_rss_mb": vulkan["peak_rss_mb"],
                "delta_peak_rss_mb": round(delta_rss_kib / 1024.0, 2),
                "cpu_ready_rss_mb": cpu.get("ready_rss_mb"),
                "vulkan_ready_rss_mb": vulkan.get("ready_rss_mb"),
                "cpu_vram_mb": cpu.get("vram_mb"),
                "vulkan_vram_mb": vulkan.get("vram_mb"),
            },
            "transcript": {
                "cpu_sha256": cpu["transcript_sha256"],
                "vulkan_sha256": vulkan["transcript_sha256"],
                "exact_match": exact_match,
                "cpu_normalized_sha256": cpu["transcript_normalized_sha256"],
                "vulkan_normalized_sha256": vulkan["transcript_normalized_sha256"],
                "normalized_match": norm_match,
                "cpu_words": cpu["transcript_words"],
                "vulkan_words": vulkan["transcript_words"],
                "cpu_chars": cpu["transcript_chars"],
                "vulkan_chars": vulkan["transcript_chars"],
            },
        },
    }


def compare_cpu_vulkan(runner, model, wav, threads, runs, timeout=600.0, *,
                       vulkan_runner=None, vulkan_device=0, vulkan_threads=None,
                       order="cpu-first", require_cpu_marker=True):
    """Benchmark CPU default vs opt-in Vulkan on identical model and clip."""
    if order not in ("cpu-first", "vulkan-first"):
        raise ValueError(f"order must be 'cpu-first' or 'vulkan-first', got {order!r}")
    vk_runner = runner if vulkan_runner is None else vulkan_runner
    vk_threads = threads if vulkan_threads is None else vulkan_threads

    def run_cpu():
        return _measure_report(
            runner, model, wav, threads, runs, timeout,
            backend="cpu", require_marker=require_cpu_marker,
        )

    def run_vulkan():
        return _measure_report(
            vk_runner, model, wav, vk_threads, runs, timeout,
            backend="vulkan", vulkan_device=vulkan_device, require_marker=True,
        )

    if order == "cpu-first":
        cpu = run_cpu()
        vulkan = run_vulkan()
    else:
        vulkan = run_vulkan()
        cpu = run_cpu()
    return compare_reports(cpu, vulkan, order=order)


def non_negative_int(text):
    try:
        value = int(text, 10)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a non-negative base-10 integer") from exc
    if value < 0:
        raise argparse.ArgumentTypeError("must be a non-negative base-10 integer")
    return value


def main(argv=None):
    parser = argparse.ArgumentParser(description="Benchmark a melstride runner (CPU or Vulkan)")
    for name in ("runner", "model", "wav"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--runs", type=int, default=20)
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument(
        "--backend",
        choices=VALID_BACKENDS,
        default=None,
        help="single-run backend: cpu (default) or vulkan (sets MELSTRIDE_VULKAN_DEVICE)",
    )
    parser.add_argument(
        "--vulkan-device",
        type=non_negative_int,
        default=None,
        help="0-based MELSTRIDE_VULKAN_DEVICE index (default 0 for Vulkan)",
    )
    parser.add_argument(
        "--require-marker",
        action="store_true",
        help="require verified stderr backend marker in CPU single-run mode",
    )
    parser.add_argument(
        "--compare-vulkan",
        action="store_true",
        help="run CPU default vs opt-in Vulkan comparison on identical model and WAV",
    )
    parser.add_argument(
        "--vulkan-runner",
        type=Path,
        default=None,
        help="separate runner binary for Vulkan side in --compare-vulkan mode",
    )
    parser.add_argument(
        "--vulkan-threads",
        type=int,
        default=None,
        help="override --threads for the Vulkan side in --compare-vulkan mode",
    )
    parser.add_argument(
        "--order",
        choices=("cpu-first", "vulkan-first"),
        default="cpu-first",
        help="execution order in --compare-vulkan mode (default: %(default)s)",
    )
    parser.add_argument(
        "--allow-missing-cpu-marker",
        action="store_true",
        help="allow legacy CPU runner without stderr marker in --compare-vulkan mode",
    )
    parser.add_argument(
        "--allow-transcript-diff",
        action="store_true",
        help="exit 0 even if CPU and Vulkan transcript digests differ in --compare-vulkan mode",
    )
    try:
        args = parser.parse_args(argv)
        if args.compare_vulkan:
            if args.backend is not None:
                raise ValueError("--backend cannot be combined with --compare-vulkan")
            report = compare_cpu_vulkan(
                args.runner,
                args.model,
                args.wav,
                args.threads,
                args.runs,
                args.timeout,
                vulkan_runner=args.vulkan_runner,
                vulkan_device=0 if args.vulkan_device is None else args.vulkan_device,
                vulkan_threads=args.vulkan_threads,
                order=args.order,
                require_cpu_marker=not args.allow_missing_cpu_marker,
            )
            print(json.dumps(report, indent=2))
            transcript = report["comparison"]["transcript"]
            if not transcript["exact_match"] and not args.allow_transcript_diff:
                print(
                    "error: transcript_sha256 mismatch between cpu and vulkan "
                    f"(normalized_match={transcript['normalized_match']})",
                    file=sys.stderr,
                )
                return 1
            return 0
        if args.vulkan_runner is not None or args.vulkan_threads is not None:
            raise ValueError("--vulkan-runner and --vulkan-threads require --compare-vulkan")
        report = _measure_report(
            args.runner,
            args.model,
            args.wav,
            args.threads,
            args.runs,
            args.timeout,
            backend=args.backend,
            vulkan_device=args.vulkan_device,
            require_marker=args.require_marker,
        )
        print(json.dumps(report, indent=2))
        return 0
    except (EOFError, OSError, RuntimeError, ValueError, wave.Error) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
