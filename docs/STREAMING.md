# Streaming transcription (experimental)

Rust API only. There is **no HTTP streaming for transcription**: the daemon's
SSE and NDJSON responses cover chat completions and model pulls, not speech to
text (see `API.md`). The CLI does offline (whole-file) transcription only:
`melstride run` has no streaming mode. The C, Python and Node bindings have no
streaming calls.

Native streaming is **experimental** and new in `v0.1.0-alpha.2`; the earlier
`v0.1.0-alpha.1` does not include it. It was tried on Linux CPU only.
Nothing is claimed for Windows or macOS (the alpha.2 source builds there), for
GPUs, or for the entries that were not run (see Status).

## Status

- Native streaming was live-tested on an Intel i7-1255U CPU (Linux), one short
  clip, on three entries: `moonshine-streaming-tiny` (Q8_0),
  `nemotron-3.5-asr-streaming-0.6b-q4` and `voxtral-mini-4b-realtime-q4`. On
  all three, the **final** transcript matched the offline transcript. Partials
  are hypotheses that may be revised; they were not compared and no claim is
  made about them.
- Three more entries passed the same clip offline only: `moonshine-tiny`,
  `gigaam-v4-e2e-rnnt-q4`, `cohere-transcribe-2.0-nano-q4`.
- Total: 6 entries exercised, 12 metadata only. See [MODELS.md](MODELS.md). The
  API is model-agnostic, so Voxtral needed no API change.
- Moonshine streaming small and medium and the other Nemotron, Cohere, GigaAM
  and Voxtral entries have not been run; any streaming ability they have comes
  from upstream documentation.
- No accuracy (WER) claims are made. Timings below are one clip on one machine,
  a smoke test and not a benchmark. Measure on your own machine with the
  benchmark below.

### Measured timings (single clip, i7-1255U CPU)

Times from `bench_stream` (paced 80 ms feed). "First partial" is time to the
first non-empty partial; "final lag" is the time from the last audio send to the
final.

| Model | Partials | First partial | Final lag | Final equals offline |
|---|---|---|---|---|
| `moonshine-streaming-tiny` (Q8_0) | 29 | 759-768 ms | 135-272 ms | yes |
| `nemotron-3.5-asr-streaming-0.6b-q4` | 9 | 1293 ms | 272 ms | yes |
| `voxtral-mini-4b-realtime-q4` | 8 | 5717 ms | 12846 ms | yes |

- Moonshine streaming tiny ranges are across runs with 2, 4, 6 and 10 threads;
  the ranges cover those runs.
- **Voxtral is not realtime on this hardware.** On the 11 s clip, offline
  inference took 19176 ms, and the first partial arrived after 5717 ms. The
  test deadline at the default (21 s on 11 s of audio) timed out twice; the run completed
  with a longer deadline (120 s test base). Voxtral targets a GPU tier (see
  [MODELS.md](MODELS.md)); this result is CPU only.
- Partial counts depend on coalescing (see below); do not read them as a rate.

## API

Types live in `melstride_core::capability`; `melstride` re-exports
`TranscribeSession` and `TranscriptEvent`, so applications can use
`melstride::TranscriptEvent` without depending on `melstride-core`:

- `Transcribe::start_session(&self) -> TranscribeSession`
- `TranscribeSession { audio: mpsc::Sender<Vec<f32>>, events: ResultStream<TranscriptEvent> }`
- `TranscriptEvent::Partial(String)`: hypothesis for the current utterance, may be revised.
- `TranscriptEvent::Final(TranscriptionSegment)`: committed, never changes.

Rules, from `LocalTranscriber` and `RunnerTranscriber`:

- Audio is **16 kHz mono `f32`**. Send any chunk size; drop `audio` to end input.
- Read `events` until `None`. Each item is `Result<TranscriptEvent, MelstrideError>`.
- Dropping `events` cancels the session on the runner.
- `start_session_with_language(Some("en".into()))` overrides the language;
  `None` uses the configured default.
- `supports_streaming()` tells you whether native streaming is active.

```rust
use melstride::{LocalTranscriber, TranscriptEvent};

async fn demo(samples: Vec<f32>) -> Result<(), Box<dyn std::error::Error>> {
    // Model must already be installed: `melstride pull moonshine-streaming:tiny`.
    let t = LocalTranscriber::load("moonshine-streaming:tiny").await?;
    println!("native streaming: {}", t.supports_streaming());

    let mut session = t.start_session();
    let tx = session.audio;
    let feeder = tokio::spawn(async move {
        for chunk in samples.chunks(1280) {      // 80 ms at 16 kHz
            tx.send(chunk.to_vec()).await?;      // Err if the session already ended
        }
        // tx dropped here: end of input
        Ok::<(), tokio::sync::mpsc::error::SendError<Vec<f32>>>(())
    });
    while let Some(ev) = session.events.recv().await {
        match ev? {
            TranscriptEvent::Partial(p) => eprintln!("partial: {p}"),
            TranscriptEvent::Final(seg) => println!("{:.2}-{:.2}: {}", seg.start, seg.end, seg.text),
        }
    }
    feeder.await??; // join error, then feeder's send error
    Ok(())
}
```

Not compiled by `cargo test` (plain Markdown, not a doctest); it follows the
signatures in `capability.rs`.

`LocalTranscriber::load` needs a Tokio runtime with I/O and time enabled and the
`melstride-runner-transcribe` binary reachable (configured `runner_dir`, managed
runners, or the host executable's directory; never `PATH`).

## How it behaves

- Native path (runner advertises `supports_streaming: true`): the session sends
  `stream_begin`, then `stream_feed` frames of at most 1 s (16 000 samples) of
  PCM with up to 4 unacknowledged, then `stream_finalize`. Each processed feed
  yields an update; `Partial` carries `committed + tentative` text.
- Partials are deduplicated and coalesced: identical text is skipped, and if the
  events channel (64 deep) is full, only the newest partial is kept. Do not
  count partials as a stable rate.
- At the end the runner's result arrives as one or more `Final` segments (the
  runner's segments, or one segment with the full trimmed text if none).
- Empty final text produces no `Final`.
- **Idle timeout.** A native session that is waiting for user audio with nothing
  in flight ends with an error after 30 seconds of native idle time. When the
  user pauses, close `audio` (drop the sender) instead of holding the session
  open, and start a new session on resume.
- **One runner per session.** A native session occupies one runner for its whole
  life. Concurrent requests may queue until a runner is free, so an open but
  silent session can delay other requests; this is another reason to close
  `audio` on pause.
- **Bounded finalize.** After `audio` closes, the runner gets a bounded finalize
  budget: a base wait plus extra time of twice the buffered audio seconds, with
  the extra capped at 120 s. A finalize that exceeds it fails with an error.
- **Oversized replies.** A runner reply that exceeds the size limit is an
  explicit error on `events`, never a truncated or silently dropped result.

## Limitations

- **Older runner fallback.** A runner that does not report `supports_streaming`
  (older builds omit the field and it defaults to `false`), or a model without
  native streaming, takes the offline path: all audio is buffered until you drop
  `audio`, transcribed once, and emitted as `Final` segments. **No `Partial`
  events and no latency benefit**, though the API call succeeds. Check
  `supports_streaming()` if you need live partials. The buffered path rejects
  audio over the runner's single-frame limit with `InvalidInput`.
- `melstride_asr::AsrTranscriber` (in-process backends) always buffers and emits
  a single `Final`; its descriptor reports `streaming: false`.
- No HTTP/WebSocket/SSE endpoint for transcription streaming.
- Language: some models ignore a forced language or only auto-detect (see the
  per-entry notes in `provenance.toml`). A backend that cannot force one returns an error.
- Models cap audio length (e.g. Moonshine streaming: ~81.9 s per upstream docs).
- Only the transcribe.cpp runner streams; the ONNX and llama runners report
  `supports_streaming: false`.

## Benchmark example

`crates/melstride/examples/bench_stream.rs` compares an offline pass with paced
80 ms streaming on one runner. It reads a WAV, never prints transcript text, and
does not download models.

```sh
melstride pull moonshine-streaming:tiny        # outside this example; downloads weights
cargo build --release -p melstride-runner-transcribe
cargo run --release -p melstride --example bench_stream -- moonshine-streaming:tiny speech.wav
```

Output lines: `audio_s`, `offline_inference_ms`, `first_nonempty_partial_ms`
(`none` if no partial), `partials`, `last_send_to_final_ms`, `final_nonempty`,
`equals_offline` (streamed text equals offline text). It exits with an error if
streaming returns no nonempty final, the model is not a local `transcribe.cpp`
model, or the model is not installed. The limit is 2x audio length plus 60 s.
`partials` is 0 on the older-runner fallback.
