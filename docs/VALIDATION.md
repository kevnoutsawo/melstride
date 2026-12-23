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
