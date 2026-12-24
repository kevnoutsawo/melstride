# CPU inference benchmarks

Use a consistent power mode and CPU affinity. Stop other builds before timing
inference. These tools run locally on Linux and use Python 3.10+ with no extra
packages. They do not upload audio, models, profiles or results. Use trusted
runners and local fixtures only. Reports include file and transcript digests.
Calibration profiles also include absolute file paths. Keep them private.

## Compare native builds

Use a GNU x86-64 host, Rust, CMake, jq, binutils, GCC 13 and the compilers
being compared. Cache dependencies first with a normal runner build. The
matrix uses the locked transcribe.cpp source and builds offline. Each
variant has a separate CMake directory and records its toolchain. The same
Rust launcher links each build. These are benchmark outputs, not packages.

```sh
export MODEL=/absolute/path/to/ggml-tiny.bin
export WAV=/absolute/path/to/evaluation.wav
export TRAIN=/absolute/path/to/other-speech.wav
export OUT="$(mktemp -d)"
cat > "$OUT/train" <<'SH'
#!/bin/sh
exec python3 -B scripts/perf_runner.py "$1" "$MODEL" "$TRAIN" --threads 1 --runs 1 --timeout 1800
SH
chmod +x "$OUT/train"
PGO_TRAIN="$OUT/train" bash scripts/benchmark_builds.sh "$OUT/builds" gcc-13 gcc-11 clang native lto pgo
```

Use separate, representative training and evaluation audio. Both must be
mono 16 kHz 16-bit PCM WAV, at most ten minutes. Profile collection can be
much slower than inference. GCC instruments native code during training.
Only the second, profile-optimized build is a candidate for timing.
The LTO variant targets GGML. Native tuning is specific to the build CPU.
Neither native tuning nor PGO changes the release configuration.

## Measure one warm runner

```sh
for build in gcc-13 gcc-11 clang native lto pgo; do
  python3 -B scripts/perf_runner.py "$OUT/builds/$build/runner" "$MODEL" "$WAV" \
    --threads 6 --runs 20 > "$OUT/$build.json" || exit 1
done
python3 -B scripts/perf_gate.py "$OUT/gcc-13.json" "$OUT/clang.json"
```

Run again in reverse order to check for heat or load effects. The harness
converts the clip to PCM once, starts one process and warms it with one
transcription. Cold time includes spawn through that first response. It
does not flush the disk cache. Warm p50/p95 cover requests through JSON
decoding. IPC is an estimate from round trip minus runner compute, including
Python, framing and response processing. Peak RSS is Linux VmHWM for the
child, including mapped weights. Use `melstride bench` for HTTP overhead.

The comparison exits 0 for pass, 1 for a regression or mismatch and 2 for
invalid reports. Use at least ten measured requests. The CPU model, available
CPU count, input and model digests, thread count and sample count must match.
Use the same physical host. These checks cannot detect power mode or other
workloads. Default limits are 10% for median, p95 and peak RSS, and 1 ms
absolute median IPC for the T1 ten-second workload. Set `--max-regression`
to change the relative tolerance. A changed transcript fails comparison.
Equal output on one clip cannot establish accuracy across languages.

## Calibrate local transcription

Measure the installed runner and model at their final paths. Use the current
thread count first. The tuner caps choices to CPU affinity, rejects changed
text, then picks the lowest median, preferring fewer threads on a tie.

```sh
python3 -B scripts/tune_threads.py "$RUNNER" "$MODEL" "$WAV" \
  --threads 6,2,4,8,10 --runs 10 > "$OUT/threads.json"
MELSTRIDE_THREAD_PROFILE="$OUT/threads.json" melstride run whisper:tiny "$WAV"
```

Set the same environment variable before starting the daemon or embedding
application to apply one profile. Explicit `[daemon] runner_threads` wins.
The engine checks the CPU, available parallelism, canonical paths, file
sizes and modification timestamps at model load. File stamps avoid hashing
large weights at startup. They are cache hints, not integrity checks.
Recalibrate after replacing model or runner. Invalid, absent or stale
profiles leave existing defaults intact. No tuning runs during startup.

## First CPU measurements

On 2026-12-24 an i7-1255U laptop with 16 GB RAM ran these tests on Linux
with the powersave governor. Each runner transcribed the same ten seconds
of English speech. Rust 1.93.1 linked release builds of transcribe.cpp
with OpenMP disabled. Portable variants used the same AVX2, BMI2, F16C,
FMA and SSE4.2 settings. GCC 13 was the base for the last three variants.

Warm direct round trips in milliseconds, before optimizing PCM reads.
Whisper Tiny ran 12 requests per pass with six threads. The second pass
reversed build order. Parakeet TDT 0.6B v3 Q8 ran ten requests at ten threads.

| Build | Whisper p50 forward | Whisper p50 reverse | Parakeet p50 | Parakeet p95 |
| --- | ---: | ---: | ---: | ---: |
| GCC 11.5 | 582 | 627 | 1530 | 1989 |
| GCC 13.3 | 560 | 572 | 1467 | 1668 |
| Clang 18.1 | 567 | 631 | 1447 | 2075 |
| Native | 546 | 531 | 1293 | 1859 |
| GGML LTO | 562 | 553 | 1453 | 1589 |
| Whisper PGO | 565 | 559 | 1850 | 2485 |

GCC 13 improved Whisper medians by 4–9% over GCC 11. This explains only
part of the earlier package gap. Native tuning had the fastest medians
but raised Parakeet p95. Training PGO on three six-thread passes of a
different ten-second Whisper excerpt slowed Parakeet by 26%. Keep PGO
experimental. All six builds matched transcript digests within each model.
The GCC 13 first responses took 1.08 s for Whisper and 3.06 s for Parakeet,
with peak RSS around 143 MiB and 1,162 MiB. Disk caches were uncontrolled.

The initial thread sweep favored eight threads for Whisper and ten for
Parakeet. Recheck on each device. Short runs can change rank with load.

### PCM transfer

Reading directly into the sample buffer removed a temporary payload
allocation and conversion pass on little-endian CPUs. Alternating two
release builds with debug assertions enabled for the fake runner isolated
transport from inference. Each build ran eight batches of 200 requests
with 640,000 bytes of PCM per request. Median batch p50 fell from 0.928
to 0.245 ms and median batch p95 from 1.217 to 0.369 ms. Median peak RSS
fell from 6,624 to 6,098 KiB. These figures measure transport only.

### HTTP after the PCM change

Each row used a fresh daemon, one warm-up and ten measured requests
on the same ten-second clip. Times are milliseconds. Engine overhead
includes IPC and excludes model preparation and inference.

| Model | Thread profile | HTTP p50 | HTTP p95 | IPC p50 | Overhead p50 |
| --- | --- | ---: | ---: | ---: | ---: |
| Whisper Tiny | Off | 507 | 545 | 0.50 | 3.20 |
| Whisper Tiny | 8 | 483 | 588 | 0.47 | 3.87 |
| Parakeet Q8 | Off | 1713 | 11815 | 0.67 | 5.41 |
| Parakeet Q8 | 10 | 1559 | 2255 | 0.66 | 4.55 |

All four IPC medians met the 1 ms budget. Parakeet exceeded the 5 ms
overhead budget once. Its slowest default request spent 7.78 s encoding
and 4.01 s decoding. With ten samples, p95 reflects the single slowest
request. Whisper's p95 increased with calibration. These sequential
runs cannot separate thread effects from system load. Repeat with
interleaved runs on quiet hardware and record competing load before
changing defaults. Neither model reached 150 ms for whole-clip inference.
