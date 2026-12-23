# Linux CPU validation

Local development machine, 2026-12-23. Optimized build, 10 CPU threads.
Each model received the first 10 seconds of the speech-dispatcher fixture
`dummy-message.wav`. Preload was off. One first request and ten warm HTTP
requests per model. No attempt to flush the OS page cache. Measurements
describe this run only.

| Model | First load ms | Warm ASR p50 ms | Warm ASR p95 ms | IPC p50 ms | Engine overhead p50 ms |
|---|---:|---:|---:|---:|---:|
| whisper:tiny | 395.4 | 558.27 | 1329.77 | 0.69 | 3.70 |
| parakeet:0.6b-v3 | 535.7 | 1320.65 | 1491.57 | 0.89 | 4.48 |

Both runs met the 1 ms IPC and 5 ms non-model p50 targets. Neither met the
150 ms dictation target. This is whole-file processing. It excludes desktop
capture, polish and injection. Repeat on a second machine before release.

Real-model tests covered Whisper HTTP responses, process reuse, English and
French Parakeet, and segment bounds for padded Whisper input. The separate
Miril client smoke test verified both model IDs via the Unix socket and
confirmed failure with the engine stopped. No automatic migration of recordings
or credentials is part of the split.

## Whisper Tiny under CPU contention

Release build of 243067a, Linux on Intel Core i7-1255U (10 physical cores,
12 logical CPUs). Input was the first ten seconds of the same WAV fixture.
The server used CPU inference with preload disabled and five timed HTTP
requests after one warm-up per setting. Four concurrent SHA-256 workers
reading /dev/zero supplied sustained background load in the busy run.

| Runner threads | Idle ASR p50 | Busy ASR p50 | Idle overhead p50 | Busy overhead p50 |
|---|---:|---:|---:|---:|
| Automatic (10) | 579 ms | 4312 ms | 3.08 ms | 5.03 ms |
| 8 | 535 ms | 1041 ms | 3.80 ms | 5.02 ms |
| 6 | 469 ms | 766 ms | 3.63 ms | 5.25 ms |

The 5 ms overhead target was met only at idle. The local CLI also ran
30 separate processes across idle and busy conditions with identical text
output. Including startup, idle medians favored automatic (836–855 ms)
over six threads (1012 ms). Busy CLI medians favored six (1550 ms)
over automatic (4609–7369 ms). Page caches were not flushed.

For sustained CPU contention on this processor, try setting
`runner_threads = 6` under `[daemon]` and repeat the benchmark.
Recheck on other CPU topologies and with other models before generalizing.

### Calibrated thread selection

The default now uses six threads for Whisper Tiny on the measured 2P/8E
topology with 12 logical CPUs, subject to available parallelism. Explicit
thread counts still win. On a repeat five-request run, automatic selection
versus a forced ten threads gave warm ASR medians of 425 vs 422 ms idle and
573 vs 3229 ms under four-worker contention. Automatic median overhead was
3.38 ms idle and 4.19 ms under load. These are single-machine observations.
