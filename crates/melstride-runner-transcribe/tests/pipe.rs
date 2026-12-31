//! Pipe-level tests of `melstride-runner-transcribe --fake` (no model download).

use std::io::Write;
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

use melstride_core::runner::{
    FRAME_HEADER_LEN, FrameKind, MAX_FRAME_LEN, MAX_STREAM_PCM_SAMPLES, PROTOCOL_VERSION,
    ReadyMessage, RunnerErrorKind, RunnerRequest, RunnerResponse, TranscribeStreamResponse,
    read_frame, write_json, write_pcm,
};

fn spawn_fake(extra_args: &[&str]) -> Child {
    Command::new(env!("CARGO_BIN_EXE_melstride-runner-transcribe"))
        .arg("--fake")
        .args(extra_args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn melstride-runner-transcribe")
}

fn read_json_frame<T: serde::de::DeserializeOwned>(r: &mut impl std::io::Read) -> T {
    let (kind, payload) = read_frame(r)
        .expect("read frame")
        .expect("expected frame before EOF");
    assert_eq!(kind, FrameKind::Json);
    serde_json::from_slice(&payload).expect("parse JSON frame")
}

#[test]
fn fake_handshake_transcribe_and_clean_eof() {
    let mut child = spawn_fake(&["--threads", "4"]);
    let mut stdin = child.stdin.take().unwrap();
    let mut stdout = child.stdout.take().unwrap();

    let ready: ReadyMessage = read_json_frame(&mut stdout);
    match ready {
        ReadyMessage::Ok(ok) => {
            assert_eq!(ok.protocol, PROTOCOL_VERSION);
            assert_eq!(ok.variant, "fake");
            assert_eq!(ok.backend, "cpu");
            assert_eq!(ok.threads, 4);
        }
        other => panic!("expected ReadyMessage::Ok, got {other:?}"),
    }

    for (id, n_samples, lang) in [(1, 16_000usize, Some("fr")), (2, 8_000, None)] {
        write_json(
            &mut stdin,
            &RunnerRequest::Transcribe {
                id,
                language: lang.map(str::to_string),
            },
        )
        .unwrap();
        write_pcm(&mut stdin, &vec![0.1f32; n_samples]).unwrap();

        let resp: RunnerResponse = read_json_frame(&mut stdout);
        match resp {
            RunnerResponse::Ok { id: got_id, output } => {
                assert_eq!(got_id, id);
                assert_eq!(output.text, format!("fake: {n_samples} samples"));
                assert_eq!(output.language, lang.unwrap_or("en"));
                assert!((output.duration_s - (n_samples as f32 / 16_000.0)).abs() < 1e-4);
                assert_eq!(output.segments.len(), 1);
            }
            other => panic!("expected Ok response, got {other:?}"),
        }
    }

    // Closing stdin asks the runner to exit 0 cleanly.
    drop(stdin);
    let status = child.wait().unwrap();
    assert!(status.success(), "expected exit 0, got {status}");
}

#[test]
fn fake_language_capability_flags_reflect_forced_vs_implicit_models() {
    // Implicit-language model (Parakeet-style): can_force_language = false, empty detected language.
    let mut child = spawn_fake(&["--fake-no-force-language", "--fake-detect-language", ""]);
    let mut stdin = child.stdin.take().unwrap();
    let mut stdout = child.stdout.take().unwrap();

    let ready: ReadyMessage = read_json_frame(&mut stdout);
    match ready {
        ReadyMessage::Ok(ok) => assert!(!ok.can_force_language),
        other => panic!("expected ReadyMessage::Ok, got {other:?}"),
    }
    write_json(
        &mut stdin,
        &RunnerRequest::Transcribe {
            id: 1,
            language: Some("fr".into()),
        },
    )
    .unwrap();
    write_pcm(&mut stdin, &vec![0.1f32; 1600]).unwrap();
    let resp: RunnerResponse = read_json_frame(&mut stdout);
    match resp {
        RunnerResponse::Ok { id: 1, output } => assert_eq!(output.language, ""),
        other => panic!("expected Ok response, got {other:?}"),
    }
    drop(stdin);
    assert!(child.wait().unwrap().success());
}

#[test]
fn fake_cancel_running_and_queued_requests() {
    let mut child = spawn_fake(&["--fake-delay-ms", "5000"]);
    let mut stdin = child.stdin.take().unwrap();
    let mut stdout = child.stdout.take().unwrap();

    let ready: ReadyMessage = read_json_frame(&mut stdout);
    assert!(matches!(ready, ReadyMessage::Ok(_)));

    // Enqueue 1 (starts running immediately with 5 s delay), 2 (queued), and 3 (queued).
    for id in [1u64, 2, 3] {
        write_json(
            &mut stdin,
            &RunnerRequest::Transcribe { id, language: None },
        )
        .unwrap();
        write_pcm(&mut stdin, &vec![0.0f32; 160]).unwrap();
    }

    // Give the compute thread a moment to pick up request 1.
    std::thread::sleep(Duration::from_millis(50));

    let started = Instant::now();
    // Cancel queued request 2, then cancel running request 1, then cancel queued 3.
    write_json(&mut stdin, &RunnerRequest::Cancel { id: 2 }).unwrap();
    write_json(&mut stdin, &RunnerRequest::Cancel { id: 1 }).unwrap();
    write_json(&mut stdin, &RunnerRequest::Cancel { id: 3 }).unwrap();

    let mut cancelled_ids = Vec::new();
    for _ in 0..3 {
        let resp: RunnerResponse = read_json_frame(&mut stdout);
        match resp {
            RunnerResponse::Err { id, error } => {
                assert_eq!(error.kind, RunnerErrorKind::Cancelled);
                cancelled_ids.push(id);
            }
            other => panic!("expected cancelled response, got {other:?}"),
        }
    }
    cancelled_ids.sort_unstable();
    assert_eq!(cancelled_ids, vec![1, 2, 3]);
    assert!(
        started.elapsed() < Duration::from_secs(2),
        "cancellation waited for full 5 s delay: {:?}",
        started.elapsed()
    );

    drop(stdin);
    assert!(child.wait().unwrap().success());
}

#[test]
fn fake_crash_after_aborts_with_stderr() {
    let mut child = spawn_fake(&["--fake-crash-after", "1"]);
    let mut stdin = child.stdin.take().unwrap();
    let mut stdout = child.stdout.take().unwrap();

    let ready: ReadyMessage = read_json_frame(&mut stdout);
    assert!(matches!(ready, ReadyMessage::Ok(_)));

    write_json(
        &mut stdin,
        &RunnerRequest::Transcribe {
            id: 1,
            language: None,
        },
    )
    .unwrap();
    write_pcm(&mut stdin, &vec![0.0f32; 160]).unwrap();

    // Runner aborts before sending a response -> EOF on stdout.
    assert!(read_frame(&mut stdout).unwrap().is_none());
    let out = child.wait_with_output().unwrap();
    assert!(!out.status.success());
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("deliberate crash"), "stderr was: {stderr}");
}

#[test]
fn oversize_frame_terminates_runner() {
    let mut child = spawn_fake(&[]);
    let mut stdin = child.stdin.take().unwrap();
    let mut stdout = child.stdout.take().unwrap();

    let ready: ReadyMessage = read_json_frame(&mut stdout);
    assert!(matches!(ready, ReadyMessage::Ok(_)));

    let mut bad_header = [0u8; FRAME_HEADER_LEN];
    bad_header[..4].copy_from_slice(&((MAX_FRAME_LEN as u32) + 1).to_le_bytes());
    bad_header[4] = FrameKind::Json as u8;
    stdin.write_all(&bad_header).unwrap();
    stdin.flush().unwrap();

    let out = child.wait_with_output().unwrap();
    assert!(!out.status.success());
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("too large"), "stderr was: {stderr}");
}

#[test]
fn missing_model_writes_ready_error_and_exits_nonzero() {
    let mut child = Command::new(env!("CARGO_BIN_EXE_melstride-runner-transcribe"))
        .args(["--model", "/nonexistent/melstride-missing-model.gguf"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn runner");
    let mut stdout = child.stdout.take().unwrap();
    let ready: ReadyMessage = read_json_frame(&mut stdout);
    assert!(matches!(ready, ReadyMessage::Err { .. }), "{ready:?}");
    let status = child.wait().unwrap();
    assert!(!status.success());
}

#[test]
fn fake_streaming_handshake_updates_finalize_empty_and_offline_reuse() {
    let mut child = spawn_fake(&["--fake-streaming", "--threads", "4"]);
    let mut stdin = child.stdin.take().unwrap();
    let mut stdout = child.stdout.take().unwrap();

    let ready: ReadyMessage = read_json_frame(&mut stdout);
    match ready {
        ReadyMessage::Ok(ok) => {
            assert_eq!(ok.protocol, PROTOCOL_VERSION);
            assert!(ok.supports_streaming);
        }
        other => panic!("expected ReadyMessage::Ok, got {other:?}"),
    }

    // Stream 1: begin -> 2 chunks -> finalize.
    write_json(
        &mut stdin,
        &RunnerRequest::StreamBegin {
            id: 10,
            language: Some("fr".into()),
        },
    )
    .unwrap();
    assert_eq!(
        read_json_frame::<TranscribeStreamResponse>(&mut stdout),
        TranscribeStreamResponse::Started { id: 10 }
    );

    write_json(&mut stdin, &RunnerRequest::StreamFeed { id: 10 }).unwrap();
    write_pcm(&mut stdin, &vec![0.1f32; 1600]).unwrap();
    match read_json_frame::<TranscribeStreamResponse>(&mut stdout) {
        TranscribeStreamResponse::Update { id: 10, update } => {
            assert!(update.result_changed);
            assert_eq!(update.revision, 1);
            assert_eq!(update.display_text(), "chunk1(1600)");
            assert_eq!(update.input_received_ms, 100);
        }
        other => panic!("expected Update, got {other:?}"),
    }

    write_json(&mut stdin, &RunnerRequest::StreamFeed { id: 10 }).unwrap();
    write_pcm(&mut stdin, &vec![0.2f32; 3200]).unwrap();
    match read_json_frame::<TranscribeStreamResponse>(&mut stdout) {
        TranscribeStreamResponse::Update { id: 10, update } => {
            assert!(update.result_changed);
            assert!(update.committed_changed);
            assert_eq!(update.revision, 2);
            assert_eq!(update.committed, "chunk1(1600)");
            assert_eq!(update.tentative, " chunk2(3200)");
            assert_eq!(update.display_text(), "chunk1(1600) chunk2(3200)");
            assert_eq!(update.input_received_ms, 300);
        }
        other => panic!("expected Update, got {other:?}"),
    }

    write_json(&mut stdin, &RunnerRequest::StreamFinalize { id: 10 }).unwrap();
    match read_json_frame::<TranscribeStreamResponse>(&mut stdout) {
        TranscribeStreamResponse::Done { id: 10, output } => {
            assert_eq!(output.text, "chunk1(1600) chunk2(3200)");
            assert_eq!(output.language, "fr");
            assert!((output.duration_s - 0.3).abs() < 1e-4);
            assert_eq!(output.segments.len(), 1);
        }
        other => panic!("expected Done, got {other:?}"),
    }

    // Offline transcribe immediately succeeds on the same runner session.
    write_json(
        &mut stdin,
        &RunnerRequest::Transcribe {
            id: 11,
            language: None,
        },
    )
    .unwrap();
    write_pcm(&mut stdin, &vec![0.0f32; 1600]).unwrap();
    match read_json_frame::<RunnerResponse>(&mut stdout) {
        RunnerResponse::Ok { id: 11, output } => {
            assert_eq!(output.text, "fake: 1600 samples");
        }
        other => panic!("expected Ok offline response, got {other:?}"),
    }

    // Empty stream (begin -> finalize with zero audio) completes cleanly.
    write_json(
        &mut stdin,
        &RunnerRequest::StreamBegin {
            id: 12,
            language: None,
        },
    )
    .unwrap();
    assert_eq!(
        read_json_frame::<TranscribeStreamResponse>(&mut stdout),
        TranscribeStreamResponse::Started { id: 12 }
    );
    write_json(&mut stdin, &RunnerRequest::StreamFinalize { id: 12 }).unwrap();
    match read_json_frame::<TranscribeStreamResponse>(&mut stdout) {
        TranscribeStreamResponse::Done { id: 12, output } => {
            assert!(output.text.is_empty());
            assert!(output.segments.is_empty());
            assert_eq!(output.duration_s, 0.0);
        }
        other => panic!("expected empty Done, got {other:?}"),
    }

    drop(stdin);
    assert!(child.wait().unwrap().success());
}

#[test]
fn fake_streaming_cancel_running_idle_and_queued_streams() {
    let mut child = spawn_fake(&["--fake-streaming", "--fake-delay-ms", "5000"]);
    let mut stdin = child.stdin.take().unwrap();
    let mut stdout = child.stdout.take().unwrap();

    assert!(matches!(
        read_json_frame::<ReadyMessage>(&mut stdout),
        ReadyMessage::Ok(_)
    ));

    // Open stream 1 and feed a chunk so it sleeps for 5s on the compute thread.
    write_json(
        &mut stdin,
        &RunnerRequest::StreamBegin {
            id: 1,
            language: None,
        },
    )
    .unwrap();
    assert_eq!(
        read_json_frame::<TranscribeStreamResponse>(&mut stdout),
        TranscribeStreamResponse::Started { id: 1 }
    );
    write_json(&mut stdin, &RunnerRequest::StreamFeed { id: 1 }).unwrap();
    write_pcm(&mut stdin, &vec![0.1f32; 160]).unwrap();

    // Queue stream 2 (with a pipelined chunk) behind active stream 1.
    write_json(
        &mut stdin,
        &RunnerRequest::StreamBegin {
            id: 2,
            language: None,
        },
    )
    .unwrap();
    write_json(&mut stdin, &RunnerRequest::StreamFeed { id: 2 }).unwrap();
    write_pcm(&mut stdin, &vec![0.1f32; 160]).unwrap();

    std::thread::sleep(Duration::from_millis(50));

    let started = Instant::now();
    // Cancel queued stream 2 first, then running stream 1.
    write_json(&mut stdin, &RunnerRequest::Cancel { id: 2 }).unwrap();
    write_json(&mut stdin, &RunnerRequest::Cancel { id: 1 }).unwrap();

    let mut cancelled = Vec::new();
    for _ in 0..2 {
        match read_json_frame::<TranscribeStreamResponse>(&mut stdout) {
            TranscribeStreamResponse::Err { id, error } => {
                assert_eq!(error.kind, RunnerErrorKind::Cancelled);
                cancelled.push(id);
            }
            other => panic!("expected cancelled Err, got {other:?}"),
        }
    }
    cancelled.sort_unstable();
    assert_eq!(cancelled, vec![1, 2]);
    assert!(
        started.elapsed() < Duration::from_secs(2),
        "stream cancel waited for 5s delay: {:?}",
        started.elapsed()
    );

    // Late pipelined feed/finalize for already-cancelled stream 1 is silently drained.
    write_json(&mut stdin, &RunnerRequest::StreamFeed { id: 1 }).unwrap();
    write_pcm(&mut stdin, &vec![0.1f32; 160]).unwrap();
    write_json(&mut stdin, &RunnerRequest::StreamFinalize { id: 1 }).unwrap();

    // Open stream 3 and cancel it while idle waiting for the first chunk.
    write_json(
        &mut stdin,
        &RunnerRequest::StreamBegin {
            id: 3,
            language: None,
        },
    )
    .unwrap();
    assert_eq!(
        read_json_frame::<TranscribeStreamResponse>(&mut stdout),
        TranscribeStreamResponse::Started { id: 3 }
    );
    let idle_cancel = Instant::now();
    write_json(&mut stdin, &RunnerRequest::Cancel { id: 3 }).unwrap();
    match read_json_frame::<TranscribeStreamResponse>(&mut stdout) {
        TranscribeStreamResponse::Err { id: 3, error } => {
            assert_eq!(error.kind, RunnerErrorKind::Cancelled);
        }
        other => panic!("expected idle stream 3 cancelled, got {other:?}"),
    }
    assert!(idle_cancel.elapsed() < Duration::from_secs(1));

    drop(stdin);
    assert!(child.wait().unwrap().success());
}

#[test]
fn fake_streaming_bounds_errors_and_legacy_ready_wire_compat() {
    // 1. Legacy ready JSON omits `supports_streaming` completely and parses as false.
    let mut legacy = spawn_fake(&["--fake-legacy-ready"]);
    let mut l_in = legacy.stdin.take().unwrap();
    let mut l_out = legacy.stdout.take().unwrap();
    let (kind, payload) = read_frame(&mut l_out).unwrap().unwrap();
    assert_eq!(kind, FrameKind::Json);
    let raw: serde_json::Value = serde_json::from_slice(&payload).unwrap();
    assert!(raw.get("supports_streaming").is_none(), "{raw}");
    let parsed: ReadyMessage = serde_json::from_slice(&payload).unwrap();
    assert!(matches!(parsed, ReadyMessage::Ok(ok) if !ok.supports_streaming));
    // Streaming op on non-streaming runner returns InvalidInput without killing runner.
    write_json(
        &mut l_in,
        &RunnerRequest::StreamBegin {
            id: 1,
            language: None,
        },
    )
    .unwrap();
    match read_json_frame::<TranscribeStreamResponse>(&mut l_out) {
        TranscribeStreamResponse::Err { id: 1, error } => {
            assert_eq!(error.kind, RunnerErrorKind::InvalidInput);
        }
        other => panic!("expected InvalidInput on non-streaming runner, got {other:?}"),
    }
    // Runner remains healthy for offline transcribe.
    write_json(
        &mut l_in,
        &RunnerRequest::Transcribe {
            id: 2,
            language: None,
        },
    )
    .unwrap();
    write_pcm(&mut l_in, &vec![0.0f32; 160]).unwrap();
    assert!(matches!(
        read_json_frame::<RunnerResponse>(&mut l_out),
        RunnerResponse::Ok { id: 2, .. }
    ));
    drop(l_in);
    assert!(legacy.wait().unwrap().success());

    // 2. Streaming bounds: oversize chunk, NaN sample, unknown id, queue overflow.
    let mut child = spawn_fake(&["--fake-streaming", "--fake-delay-ms", "150"]);
    let mut stdin = child.stdin.take().unwrap();
    let mut stdout = child.stdout.take().unwrap();
    assert!(matches!(
        read_json_frame::<ReadyMessage>(&mut stdout),
        ReadyMessage::Ok(ok) if ok.supports_streaming
    ));

    // Unknown stream id returns InvalidInput.
    write_json(&mut stdin, &RunnerRequest::StreamFeed { id: 999 }).unwrap();
    write_pcm(&mut stdin, &vec![0.0f32; 160]).unwrap();
    match read_json_frame::<TranscribeStreamResponse>(&mut stdout) {
        TranscribeStreamResponse::Err { id: 999, error } => {
            assert_eq!(error.kind, RunnerErrorKind::InvalidInput);
        }
        other => panic!("expected InvalidInput for unknown stream id, got {other:?}"),
    }

    // Oversize stream_feed chunk (> MAX_STREAM_PCM_SAMPLES) is drained and rejected cleanly.
    write_json(
        &mut stdin,
        &RunnerRequest::StreamBegin {
            id: 1,
            language: None,
        },
    )
    .unwrap();
    assert_eq!(
        read_json_frame::<TranscribeStreamResponse>(&mut stdout),
        TranscribeStreamResponse::Started { id: 1 }
    );
    write_json(&mut stdin, &RunnerRequest::StreamFeed { id: 1 }).unwrap();
    write_pcm(&mut stdin, &vec![0.0f32; MAX_STREAM_PCM_SAMPLES + 16]).unwrap();
    match read_json_frame::<TranscribeStreamResponse>(&mut stdout) {
        TranscribeStreamResponse::Err { id: 1, error } => {
            assert_eq!(error.kind, RunnerErrorKind::InvalidInput);
            assert!(error.message.contains("too large"), "{}", error.message);
        }
        other => panic!("expected InvalidInput for oversize stream chunk, got {other:?}"),
    }

    // NaN sample in stream_feed fails only that stream; runner stays alive.
    write_json(
        &mut stdin,
        &RunnerRequest::StreamBegin {
            id: 2,
            language: None,
        },
    )
    .unwrap();
    assert_eq!(
        read_json_frame::<TranscribeStreamResponse>(&mut stdout),
        TranscribeStreamResponse::Started { id: 2 }
    );
    write_json(&mut stdin, &RunnerRequest::StreamFeed { id: 2 }).unwrap();
    write_pcm(&mut stdin, &[0.0, f32::NAN, 0.1]).unwrap();
    match read_json_frame::<TranscribeStreamResponse>(&mut stdout) {
        TranscribeStreamResponse::Err { id: 2, error } => {
            assert_eq!(error.kind, RunnerErrorKind::InvalidInput);
            assert!(error.message.contains("non-finite"), "{}", error.message);
        }
        other => panic!("expected InvalidInput for NaN chunk, got {other:?}"),
    }

    // Flooding > MAX_STREAM_QUEUED_CHUNKS (16) fails stream with InvalidInput
    // without blocking the reader thread.
    write_json(
        &mut stdin,
        &RunnerRequest::StreamBegin {
            id: 3,
            language: None,
        },
    )
    .unwrap();
    assert_eq!(
        read_json_frame::<TranscribeStreamResponse>(&mut stdout),
        TranscribeStreamResponse::Started { id: 3 }
    );
    for _ in 0..24 {
        write_json(&mut stdin, &RunnerRequest::StreamFeed { id: 3 }).unwrap();
        write_pcm(&mut stdin, &vec![0.1f32; 160]).unwrap();
    }
    let err = loop {
        match read_json_frame::<TranscribeStreamResponse>(&mut stdout) {
            TranscribeStreamResponse::Update { id: 3, .. } => continue,
            TranscribeStreamResponse::Err { id: 3, error } => break error,
            other => panic!("expected queue overflow Err, got {other:?}"),
        }
    };
    assert_eq!(err.kind, RunnerErrorKind::InvalidInput);
    assert!(
        err.message.contains("queue limit exceeded"),
        "{}",
        err.message
    );

    // Runner is still completely healthy after all error conditions.
    write_json(
        &mut stdin,
        &RunnerRequest::Transcribe {
            id: 4,
            language: None,
        },
    )
    .unwrap();
    write_pcm(&mut stdin, &vec![0.1f32; 320]).unwrap();
    assert!(matches!(
        read_json_frame::<RunnerResponse>(&mut stdout),
        RunnerResponse::Ok { id: 4, .. }
    ));

    drop(stdin);
    assert!(child.wait().unwrap().success());
}

/// Reads JSON frames on a thread so a runner that stops answering fails the
/// test after 10 s instead of hanging it.
struct Frames(std::sync::mpsc::Receiver<Vec<u8>>);

impl Frames {
    fn new(mut out: std::process::ChildStdout) -> Self {
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            while let Ok(Some((FrameKind::Json, payload))) = read_frame(&mut out) {
                if tx.send(payload).is_err() {
                    break;
                }
            }
        });
        Self(rx)
    }

    fn next<T: serde::de::DeserializeOwned>(&self) -> T {
        let payload = self
            .0
            .recv_timeout(Duration::from_secs(10))
            .expect("no frame within 10 s: runner hung or exited");
        serde_json::from_slice(&payload).expect("parse JSON frame")
    }
}

fn stream_begin(stdin: &mut std::process::ChildStdin, frames: &Frames, id: u64) {
    write_json(stdin, &RunnerRequest::StreamBegin { id, language: None }).unwrap();
    assert_eq!(
        frames.next::<TranscribeStreamResponse>(),
        TranscribeStreamResponse::Started { id }
    );
}

fn stream_feed(stdin: &mut std::process::ChildStdin, id: u64, samples: usize) {
    write_json(stdin, &RunnerRequest::StreamFeed { id }).unwrap();
    write_pcm(stdin, &vec![0.1f32; samples]).unwrap();
}

/// After a terminal failure the runner must stay healthy: a late pipelined
/// finalize for the dead stream is absorbed, offline work succeeds, and a new
/// stream can start.
fn assert_runner_healthy_after(
    stdin: &mut std::process::ChildStdin,
    frames: &Frames,
    dead_id: u64,
) {
    write_json(stdin, &RunnerRequest::StreamFinalize { id: dead_id }).unwrap();
    write_json(
        stdin,
        &RunnerRequest::Transcribe {
            id: 100,
            language: None,
        },
    )
    .unwrap();
    write_pcm(stdin, &vec![0.1f32; 320]).unwrap();
    // The very next frame is the offline answer: nothing stray from the dead stream.
    assert!(matches!(
        frames.next::<RunnerResponse>(),
        RunnerResponse::Ok { id: 100, .. }
    ));
    stream_begin(stdin, frames, 101);
}

fn assert_small_too_large_err(resp: TranscribeStreamResponse, expect_id: u64) {
    match resp {
        TranscribeStreamResponse::Err { id, error } => {
            assert_eq!(id, expect_id);
            assert_eq!(error.kind, RunnerErrorKind::Inference);
            assert!(error.message.contains("too large"), "{}", error.message);
            assert!(error.message.len() < 1024, "{}", error.message.len());
        }
        other => panic!("expected small terminal Err, got {other:?}"),
    }
}

// Regression for REVIEW.md M1: an Update bigger than the 1 MiB JSON frame cap
// used to be dropped silently, so the parent waited for its deadline and then
// killed the runner. It must now get a small terminal `Err` at once.
#[test]
fn fake_stream_oversize_update_yields_small_terminal_error() {
    let mut child = spawn_fake(&["--fake-streaming", "--fake-stream-pad-bytes", "1100000"]);
    let mut stdin = child.stdin.take().unwrap();
    let frames = Frames::new(child.stdout.take().unwrap());
    assert!(matches!(frames.next::<ReadyMessage>(), ReadyMessage::Ok(_)));

    stream_begin(&mut stdin, &frames, 1);
    let started = Instant::now();
    stream_feed(&mut stdin, 1, 160);
    assert_small_too_large_err(frames.next(), 1);
    assert!(started.elapsed() < Duration::from_secs(5));

    assert_runner_healthy_after(&mut stdin, &frames, 1);

    drop(stdin);
    assert!(child.wait().unwrap().success());
}

// Same regression for the terminal frame: `Done` carries `text` plus
// `segments[].text`, so it overflows the cap at half the size of an Update.
// Also pins that Update no longer duplicates `text` next to `tentative`
// (a 600 KB tentative fits; with the duplicate it would not).
#[test]
fn fake_stream_oversize_done_yields_small_terminal_error() {
    let mut child = spawn_fake(&["--fake-streaming", "--fake-stream-pad-bytes", "600000"]);
    let mut stdin = child.stdin.take().unwrap();
    let frames = Frames::new(child.stdout.take().unwrap());
    assert!(matches!(frames.next::<ReadyMessage>(), ReadyMessage::Ok(_)));

    stream_begin(&mut stdin, &frames, 1);
    stream_feed(&mut stdin, 1, 160);
    match frames.next::<TranscribeStreamResponse>() {
        TranscribeStreamResponse::Update { id: 1, update } => {
            assert!(update.text.is_empty(), "duplicate text not dropped");
            assert!(update.committed.is_empty());
            assert!(update.tentative.len() > 600_000);
            assert_eq!(update.display_text(), update.tentative);
        }
        other => panic!("expected Update, got {other:?}"),
    }

    write_json(&mut stdin, &RunnerRequest::StreamFinalize { id: 1 }).unwrap();
    assert_small_too_large_err(frames.next(), 1);

    // The helper's extra finalize for the already ended stream is a late frame.
    assert_runner_healthy_after(&mut stdin, &frames, 1);

    drop(stdin);
    assert!(child.wait().unwrap().success());
}

#[test]
fn fake_stream_unchanged_update_carries_no_snapshot_text() {
    let mut child = spawn_fake(&["--fake-streaming", "--fake-stream-silent-chunks", "1"]);
    let mut stdin = child.stdin.take().unwrap();
    let frames = Frames::new(child.stdout.take().unwrap());
    assert!(matches!(frames.next::<ReadyMessage>(), ReadyMessage::Ok(_)));

    stream_begin(&mut stdin, &frames, 1);
    stream_feed(&mut stdin, 1, 160);
    match frames.next::<TranscribeStreamResponse>() {
        TranscribeStreamResponse::Update { id: 1, update } => {
            assert!(!update.result_changed && !update.tentative_changed);
            assert!(update.text.is_empty() && update.committed.is_empty());
            assert!(update.tentative.is_empty());
        }
        other => panic!("expected unchanged Update, got {other:?}"),
    }

    // A changed update still carries the text the parent displays.
    stream_feed(&mut stdin, 1, 160);
    match frames.next::<TranscribeStreamResponse>() {
        TranscribeStreamResponse::Update { id: 1, update } => {
            assert!(update.result_changed);
            assert!(update.text.is_empty(), "duplicate text not dropped");
            assert_eq!(update.display_text(), "chunk2(160)");
        }
        other => panic!("expected changed Update, got {other:?}"),
    }

    drop(stdin);
    assert!(child.wait().unwrap().success());
}

fn parse_backend_selected_marker(stderr: &str) -> serde_json::Value {
    const PREFIX: &str = "runner: backend_selected ";
    let line = stderr
        .lines()
        .find(|l| l.starts_with(PREFIX))
        .unwrap_or_else(|| panic!("missing `{PREFIX}` marker in stderr:\n{stderr}"));
    serde_json::from_str(&line[PREFIX.len()..])
        .unwrap_or_else(|e| panic!("invalid marker JSON ({e}) in line: {line}"))
}

#[test]
fn fake_default_preserves_cpu_and_emits_backend_selected_stderr_marker() {
    for env_val in [None, Some("")] {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_melstride-runner-transcribe"));
        cmd.arg("--fake")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        match env_val {
            None => {
                cmd.env_remove("MELSTRIDE_VULKAN_DEVICE");
            }
            Some(v) => {
                cmd.env("MELSTRIDE_VULKAN_DEVICE", v);
            }
        }
        let mut child = cmd.spawn().expect("spawn runner");
        let stdin = child.stdin.take().unwrap();
        let mut stdout = child.stdout.take().unwrap();
        let ready: ReadyMessage = read_json_frame(&mut stdout);
        match ready {
            ReadyMessage::Ok(ok) => {
                assert_eq!(ok.backend, "cpu");
                assert_eq!(ok.device, "fake-device");
            }
            other => panic!("expected ReadyMessage::Ok, got {other:?}"),
        }
        drop(stdin);
        let out = child.wait_with_output().unwrap();
        assert!(out.status.success());
        let stderr = String::from_utf8_lossy(&out.stderr);
        let marker = parse_backend_selected_marker(&stderr);
        assert_eq!(marker["backend"], "cpu");
        assert!(marker["device_index"].is_null());
        assert_eq!(marker["hardware_gpu"], false);
    }
}

#[test]
fn fake_vulkan_device_env_selects_index_and_explicit_cpu_overrides() {
    // Opt-in via MELSTRIDE_VULKAN_DEVICE=0 with default --backend auto.
    let mut child = Command::new(env!("CARGO_BIN_EXE_melstride-runner-transcribe"))
        .arg("--fake")
        .env("MELSTRIDE_VULKAN_DEVICE", "0")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn runner");
    let stdin = child.stdin.take().unwrap();
    let mut stdout = child.stdout.take().unwrap();
    match read_json_frame::<ReadyMessage>(&mut stdout) {
        ReadyMessage::Ok(ok) => {
            assert_eq!(ok.backend, "vulkan");
            assert_eq!(ok.device, "fake-vulkan:0");
        }
        other => panic!("expected ReadyMessage::Ok, got {other:?}"),
    }
    drop(stdin);
    let out = child.wait_with_output().unwrap();
    assert!(out.status.success());
    let stderr = String::from_utf8_lossy(&out.stderr);
    let marker = parse_backend_selected_marker(&stderr);
    assert_eq!(marker["backend"], "vulkan");
    assert_eq!(marker["device_index"], 0);
    assert_eq!(marker["device"], "fake-vulkan:0");
    assert_eq!(marker["hardware_gpu"], false);

    // Explicit --backend cpu ignores MELSTRIDE_VULKAN_DEVICE.
    let mut child = Command::new(env!("CARGO_BIN_EXE_melstride-runner-transcribe"))
        .args(["--fake", "--backend", "cpu"])
        .env("MELSTRIDE_VULKAN_DEVICE", "0")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn runner");
    let stdin = child.stdin.take().unwrap();
    let mut stdout = child.stdout.take().unwrap();
    match read_json_frame::<ReadyMessage>(&mut stdout) {
        ReadyMessage::Ok(ok) => assert_eq!(ok.backend, "cpu"),
        other => panic!("expected ReadyMessage::Ok, got {other:?}"),
    }
    drop(stdin);
    assert!(child.wait().unwrap().success());
}

#[test]
fn invalid_vulkan_device_env_fails_clearly_at_startup() {
    for bad in ["-1", "abc", "0,1", " 0"] {
        let mut child = Command::new(env!("CARGO_BIN_EXE_melstride-runner-transcribe"))
            .arg("--fake")
            .env("MELSTRIDE_VULKAN_DEVICE", bad)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn runner");
        let mut stdout = child.stdout.take().unwrap();
        match read_json_frame::<ReadyMessage>(&mut stdout) {
            ReadyMessage::Err { error } => {
                assert!(
                    error.contains("MELSTRIDE_VULKAN_DEVICE") && error.contains(bad),
                    "unexpected error for {bad:?}: {error}"
                );
            }
            other => panic!("expected ReadyMessage::Err for {bad:?}, got {other:?}"),
        }
        let out = child.wait_with_output().unwrap();
        assert!(!out.status.success());
    }
}

#[test]
fn real_mode_vulkan_env_without_hardware_or_feature_fails_clearly_without_cpu_fallback() {
    let dummy_model =
        std::env::temp_dir().join(format!("melstride-vk-dummy-{}.gguf", std::process::id()));
    std::fs::write(&dummy_model, b"not-a-real-gguf").unwrap();

    // Index 999 is guaranteed out of range even on Vulkan builds with real GPUs;
    // on CPU-only builds, index 0 already fails with "built without Vulkan support".
    let idx = if cfg!(feature = "vulkan") { "999" } else { "0" };
    let mut child = Command::new(env!("CARGO_BIN_EXE_melstride-runner-transcribe"))
        .args(["--model", dummy_model.to_str().unwrap()])
        .env("MELSTRIDE_VULKAN_DEVICE", idx)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn runner");
    let mut stdout = child.stdout.take().unwrap();
    let ready: ReadyMessage = read_json_frame(&mut stdout);
    let out = child.wait_with_output().unwrap();
    let _ = std::fs::remove_file(&dummy_model);

    assert!(!out.status.success());
    match ready {
        ReadyMessage::Err { error } => {
            assert!(
                error.contains("Vulkan") && error.contains("refusing CPU fallback"),
                "expected clear Vulkan no-fallback error, got: {error}"
            );
            if !cfg!(feature = "vulkan") {
                assert!(
                    error.contains("without Vulkan support"),
                    "expected uncompiled Vulkan message, got: {error}"
                );
            }
        }
        other => panic!("expected ReadyMessage::Err, got {other:?}"),
    }
}
