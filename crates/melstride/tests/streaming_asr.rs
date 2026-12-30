//! End-to-end Rust SDK and lifecycle tests for native streaming ASR,
//! bounded frame IPC, per-request cancellation, crash/timeout recovery,
//! offline fallback, and backwards compatibility with legacy runners.

#![cfg(debug_assertions)]

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use melstride::runner::{RunnerSpawnOptions, RunnerTranscriber, TRANSCRIBE_RUNNER_BIN};
use melstride::scheduler::{LoadedProvider, Loader, Priority, Scheduler};
use melstride::{AudioBuffer, LocalTranscriber, MelstrideError, TranscriptEvent};
use melstride_core::capability::{Provider, Transcribe};
use melstride_models::{ModelInfo, ModelRegistry};

fn runner_bin_dir() -> PathBuf {
    let melstride_exe = PathBuf::from(env!("CARGO_BIN_EXE_melstride"));
    let dir = melstride_exe
        .parent()
        .expect("melstride binary has parent directory")
        .to_path_buf();
    let runner = dir.join(format!(
        "{TRANSCRIBE_RUNNER_BIN}{}",
        std::env::consts::EXE_SUFFIX
    ));
    assert!(
        runner.is_file(),
        "expected runner binary at {} — run `cargo build --workspace`",
        runner.display()
    );
    dir
}

fn fake_opts(extra: &[&str]) -> RunnerSpawnOptions {
    let mut extra_args = vec!["--fake".to_string()];
    extra_args.extend(extra.iter().map(|s| (*s).to_string()));
    RunnerSpawnOptions {
        runner_dir: Some(runner_bin_dir()),
        threads: 2,
        backend: "cpu".into(),
        extra_args,
        ..Default::default()
    }
}

fn model_info() -> ModelInfo {
    ModelRegistry::with_default_models()
        .resolve("parakeet:0.6b-v3")
        .unwrap()
        .clone()
}

#[cfg(target_os = "linux")]
fn pid_alive(pid: u32) -> bool {
    let Ok(stat) = std::fs::read_to_string(format!("/proc/{pid}/stat")) else {
        return false;
    };
    let state = stat
        .rsplit_once(')')
        .and_then(|(_, rest)| rest.split_whitespace().next());
    !matches!(state, Some("Z" | "X" | "x"))
}

#[cfg(target_os = "linux")]
async fn wait_until_exited(pid: u32, limit: Duration) -> bool {
    let deadline = Instant::now() + limit;
    while Instant::now() < deadline {
        if !pid_alive(pid) {
            return true;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    !pid_alive(pid)
}

#[tokio::test]
async fn native_streaming_emits_live_partials_before_end_of_audio_and_final_on_drop() {
    let info = model_info();
    let runner = RunnerTranscriber::spawn(
        &info,
        Path::new("/dev/null"),
        None,
        &fake_opts(&["--fake-streaming"]),
    )
    .await
    .expect("spawn fake streaming runner");
    let pid = runner.info().pid;
    let local = LocalTranscriber::from_runner(runner);

    assert!(local.supports_streaming());
    assert!(local.descriptor().streaming);
    assert!(local.healthy());

    let mut session = local.start_session();

    // Push chunk 1 and verify Partial arrives BEFORE audio is closed or chunk 2 is sent.
    session.audio.send(vec![0.1f32; 1600]).await.unwrap();
    let ev1 = tokio::time::timeout(Duration::from_secs(2), session.events.recv())
        .await
        .expect("partial 1 arrived promptly")
        .expect("event before close")
        .expect("no error");
    match ev1 {
        TranscriptEvent::Partial(text) => assert_eq!(text, "chunk1(1600)"),
        other => panic!("expected Partial, got {other:?}"),
    }

    // Push chunk 2 and verify incremental Partial arrives before audio is closed.
    session.audio.send(vec![0.2f32; 3200]).await.unwrap();
    let ev2 = tokio::time::timeout(Duration::from_secs(2), session.events.recv())
        .await
        .expect("partial 2 arrived promptly")
        .expect("event before close")
        .expect("no error");
    match ev2 {
        TranscriptEvent::Partial(text) => assert_eq!(text, "chunk1(1600) chunk2(3200)"),
        other => panic!("expected Partial, got {other:?}"),
    }

    // Close audio -> Final segment arrives, then clean stream EOF (None).
    drop(session.audio);
    let ev3 = tokio::time::timeout(Duration::from_secs(2), session.events.recv())
        .await
        .expect("final arrived promptly")
        .expect("final event")
        .expect("no error");
    match ev3 {
        TranscriptEvent::Final(seg) => {
            assert_eq!(seg.text, "chunk1(1600) chunk2(3200)");
            assert_eq!(seg.start, 0.0);
            assert!((seg.end - 0.3).abs() < 1e-4);
        }
        other => panic!("expected Final, got {other:?}"),
    }
    assert!(session.events.recv().await.is_none());

    // Offline transcribe and a second streaming session reuse the exact same runner PID.
    let offline = local
        .transcribe(AudioBuffer::new(vec![0.05f32; 1600]))
        .await
        .expect("offline transcribe after stream");
    assert_eq!(offline.text, "fake: 1600 samples");
    assert_eq!(local.runner_info().unwrap().pid, pid);

    let mut session2 = Transcribe::start_session(&local);
    session2.audio.send(vec![0.1f32; 800]).await.unwrap();
    drop(session2.audio);
    let mut got_final = None;
    while let Some(ev) = session2.events.recv().await {
        if let TranscriptEvent::Final(seg) = ev.unwrap() {
            got_final = Some(seg);
        }
    }
    assert_eq!(got_final.unwrap().text, "chunk1(800)");
    assert_eq!(local.runner_info().unwrap().pid, pid);
}

#[tokio::test]
async fn native_streaming_splits_oversized_chunks_skips_empty_and_suppresses_unchanged_partials() {
    let info = model_info();
    let runner = RunnerTranscriber::spawn(
        &info,
        Path::new("/dev/null"),
        None,
        &fake_opts(&["--fake-streaming", "--fake-stream-silent-chunks", "1"]),
    )
    .await
    .expect("spawn fake streaming runner");

    // 1. Oversized 40,000-sample chunk is sliced into bounded 16,000 + 16,000 + 8,000 frames,
    //    empty chunks are ignored, and silent chunk 1 emits no duplicate/empty partial.
    let mut session = runner.start_session();
    session.audio.send(Vec::new()).await.unwrap();
    session.audio.send(vec![0.1f32; 40_000]).await.unwrap();
    session.audio.send(Vec::new()).await.unwrap();
    drop(session.audio);

    let mut partials = Vec::new();
    let mut finals = Vec::new();
    while let Some(ev) = session.events.recv().await {
        match ev.expect("stream event") {
            TranscriptEvent::Partial(p) => partials.push(p),
            TranscriptEvent::Final(seg) => finals.push(seg),
        }
    }
    assert_eq!(
        partials,
        vec![
            "chunk2(16000)".to_string(),
            "chunk2(16000) chunk3(8000)".to_string(),
        ]
    );
    assert_eq!(finals.len(), 1);
    assert_eq!(finals[0].text, "chunk2(16000) chunk3(8000)");
    assert!((finals[0].end - 2.5).abs() < 1e-4);

    // 2. Zero-sample session (only empty chunks or immediate drop) closes cleanly.
    let mut empty_session = runner.start_session();
    empty_session.audio.send(Vec::new()).await.unwrap();
    drop(empty_session.audio);
    assert!(empty_session.events.recv().await.is_none());
    assert!(runner.is_healthy());
}

#[tokio::test]
async fn native_streaming_bounded_backpressure_and_slow_consumer_never_deadlock() {
    let info = model_info();

    // 1. Slow runner applies real bounded backpressure to `session.audio`.
    let slow_runner = RunnerTranscriber::spawn(
        &info,
        Path::new("/dev/null"),
        None,
        &fake_opts(&["--fake-streaming", "--fake-delay-ms", "80"]),
    )
    .await
    .expect("spawn slow streaming runner");

    let session = slow_runner.start_session();
    let mut hit_backpressure = false;
    let mut sent = 0usize;
    for _ in 0..40 {
        match session.audio.try_send(vec![0.1f32; 160]) {
            Ok(()) => sent += 1,
            Err(tokio::sync::mpsc::error::TrySendError::Full(_)) => {
                hit_backpressure = true;
                break;
            }
            Err(tokio::sync::mpsc::error::TrySendError::Closed(_)) => {
                panic!("audio channel closed unexpectedly")
            }
        }
    }
    assert!(
        hit_backpressure,
        "expected bounded audio/in-flight backpressure on slow runner (sent {sent})"
    );
    // Drop events to cancel the slow stream promptly instead of waiting for all queued chunks.
    let cancel_started = Instant::now();
    drop(session.events);
    drop(session.audio);
    tokio::time::sleep(Duration::from_millis(100)).await;
    assert!(slow_runner.is_healthy());
    assert!(cancel_started.elapsed() < Duration::from_secs(1));
    drop(slow_runner);

    // 2. Slow consumer: caller pushes 100 chunks sequentially before reading any event.
    //    Latest-partial coalescing prevents channel deadlock while preserving Final.
    let fast_runner = RunnerTranscriber::spawn(
        &info,
        Path::new("/dev/null"),
        None,
        &fake_opts(&["--fake-streaming"]),
    )
    .await
    .expect("spawn fast streaming runner");

    let mut session = fast_runner.start_session();
    let write_all = async {
        for _ in 0..100 {
            session.audio.send(vec![0.1f32; 160]).await.unwrap();
        }
        drop(session.audio);
    };
    tokio::time::timeout(Duration::from_secs(5), write_all)
        .await
        .expect("sending 100 chunks before reading events must not deadlock");

    let mut last_final = None;
    while let Some(ev) = tokio::time::timeout(Duration::from_secs(5), session.events.recv())
        .await
        .expect("draining events must complete")
    {
        if let TranscriptEvent::Final(seg) = ev.unwrap() {
            last_final = Some(seg);
        }
    }
    let seg = last_final.expect("expected final segment");
    assert!(seg.text.contains("chunk100(160)"), "{}", seg.text);
    assert!((seg.end - 1.0).abs() < 1e-4);
    assert!(fast_runner.is_healthy());
}

#[tokio::test]
async fn native_streaming_user_pause_between_chunks_does_not_false_timeout() {
    let info = model_info();
    let mut opts = fake_opts(&["--fake-streaming"]);
    opts.deadline_base = Duration::from_millis(150);

    let runner = RunnerTranscriber::spawn(&info, Path::new("/dev/null"), None, &opts)
        .await
        .expect("spawn fake streaming runner");
    let pid = runner.info().pid;

    let mut session = runner.start_session();
    session.audio.send(vec![0.1f32; 1600]).await.unwrap();
    let ev = tokio::time::timeout(Duration::from_secs(2), session.events.recv())
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    assert!(matches!(ev, TranscriptEvent::Partial(ref p) if p == "chunk1(1600)"));

    // Pause 3x longer than deadline_base while idle (no in-flight feed).
    tokio::time::sleep(Duration::from_millis(450)).await;

    session.audio.send(vec![0.2f32; 1600]).await.unwrap();
    drop(session.audio);

    let mut got_final = None;
    while let Some(ev) = tokio::time::timeout(Duration::from_secs(2), session.events.recv())
        .await
        .unwrap()
    {
        if let TranscriptEvent::Final(seg) = ev.unwrap() {
            got_final = Some(seg);
        }
    }
    assert_eq!(got_final.unwrap().text, "chunk1(1600) chunk2(1600)");
    assert!(runner.is_healthy());
    assert_eq!(runner.info().pid, pid);
}

#[tokio::test]
async fn native_streaming_drop_events_cancels_inflight_and_idle_sessions_keeping_runner_healthy() {
    let info = model_info();

    // 1. Drop `events` while runner is sleeping inside a slow `stream_feed`.
    let slow_runner = RunnerTranscriber::spawn(
        &info,
        Path::new("/dev/null"),
        None,
        &fake_opts(&["--fake-streaming", "--fake-delay-ms", "3000"]),
    )
    .await
    .expect("spawn slow runner");
    let slow_pid = slow_runner.info().pid;

    let session_a = slow_runner.start_session();
    session_a.audio.send(vec![0.1f32; 1600]).await.unwrap();
    tokio::time::sleep(Duration::from_millis(100)).await;

    let dropped_at = Instant::now();
    drop(session_a.events);
    drop(session_a.audio);

    // Offline follow-up starts right after cancellation instead of waiting ~2.9s + 3.0s.
    let out = slow_runner
        .transcribe(AudioBuffer::new(vec![0.1f32; 160]), None)
        .await
        .expect("follow-up transcribe after cancelled stream");
    let elapsed = dropped_at.elapsed();
    assert_eq!(out.text, "fake: 160 samples");
    assert!(
        elapsed < Duration::from_millis(4200),
        "follow-up waited for cancelled stream's 3s delay: {elapsed:?}"
    );
    assert!(slow_runner.is_healthy());
    assert_eq!(slow_runner.info().pid, slow_pid);
    drop(slow_runner);

    // 2. Drop `events` while stream is idle waiting between chunks.
    let runner = RunnerTranscriber::spawn(
        &info,
        Path::new("/dev/null"),
        None,
        &fake_opts(&["--fake-streaming"]),
    )
    .await
    .expect("spawn runner");
    let pid = runner.info().pid;

    let mut idle_session = runner.start_session();
    idle_session.audio.send(vec![0.1f32; 1600]).await.unwrap();
    assert!(matches!(
        idle_session.events.recv().await.unwrap().unwrap(),
        TranscriptEvent::Partial(_)
    ));
    drop(idle_session.events);
    drop(idle_session.audio);

    // Next streaming session immediately succeeds on the same PID.
    let mut next = runner.start_session();
    next.audio.send(vec![0.1f32; 800]).await.unwrap();
    drop(next.audio);
    let mut final_seg = None;
    while let Some(ev) = tokio::time::timeout(Duration::from_secs(2), next.events.recv())
        .await
        .expect("next stream after idle cancel")
    {
        if let TranscriptEvent::Final(seg) = ev.unwrap() {
            final_seg = Some(seg);
        }
    }
    assert_eq!(final_seg.unwrap().text, "chunk1(800)");
    assert!(runner.is_healthy());
    assert_eq!(runner.info().pid, pid);
}

#[tokio::test]
async fn native_streaming_handles_mid_stream_crash_respawn_timeout_and_invalid_input() {
    let info = model_info();

    // 1. Mid-stream crash marks runner unhealthy, exposes stderr tail, and Scheduler respawns.
    let spawns = Arc::new(AtomicUsize::new(0));
    let spawns_l = Arc::clone(&spawns);
    let loader: Loader = Arc::new(move |m: &ModelInfo, path: &Path| {
        let n = spawns_l.fetch_add(1, Ordering::SeqCst);
        let opts = if n == 0 {
            fake_opts(&["--fake-streaming", "--fake-crash-mid-stream"])
        } else {
            fake_opts(&["--fake-streaming"])
        };
        let runner = tokio::runtime::Handle::current()
            .block_on(RunnerTranscriber::spawn(m, path, None, &opts))?;
        Ok(LoadedProvider::transcribe(runner))
    });
    let sched = Scheduler::new(loader, Arc::new(|| 16 * 1024), 0, None, 1);

    let lease1 = sched
        .acquire(&info, PathBuf::from("/dev/null"), None, Priority::Api)
        .await
        .unwrap();
    let pid1 = lease1.provider.runner_info().unwrap().pid;
    let mut s1 = lease1.provider.as_transcribe().unwrap().start_session();
    s1.audio.send(vec![0.1f32; 1600]).await.unwrap();
    assert!(matches!(
        s1.events.recv().await.unwrap().unwrap(),
        TranscriptEvent::Partial(_)
    ));
    s1.audio.send(vec![0.1f32; 1600]).await.unwrap();
    let crash_err = s1.events.recv().await.unwrap().unwrap_err();
    match crash_err {
        MelstrideError::RunnerCrashed(msg) => {
            assert!(
                msg.contains("deliberate mid-stream crash"),
                "expected stderr tail in crash error: {msg}"
            );
        }
        other => panic!("expected RunnerCrashed, got {other:?}"),
    }
    assert!(!lease1.provider.healthy());
    drop(s1);
    drop(lease1);
    #[cfg(target_os = "linux")]
    assert!(wait_until_exited(pid1, Duration::from_secs(2)).await);

    // Next acquire automatically evicts dead runner and spawns a fresh healthy PID.
    let lease2 = sched
        .acquire(&info, PathBuf::from("/dev/null"), None, Priority::Api)
        .await
        .unwrap();
    let pid2 = lease2.provider.runner_info().unwrap().pid;
    assert_ne!(pid1, pid2);
    let mut s2 = lease2.provider.as_transcribe().unwrap().start_session();
    s2.audio.send(vec![0.1f32; 1600]).await.unwrap();
    drop(s2.audio);
    let mut recovered = None;
    while let Some(ev) = s2.events.recv().await {
        if let TranscriptEvent::Final(seg) = ev.unwrap() {
            recovered = Some(seg.text);
        }
    }
    assert_eq!(recovered.as_deref(), Some("chunk1(1600)"));
    drop(lease2);
    sched.unload(&info.reference);

    // 2. Hung stream feed (ignores cancel) returns RunnerTimeout and kills runner.
    let mut hung_opts = fake_opts(&[
        "--fake-streaming",
        "--fake-delay-ms",
        "5000",
        "--fake-ignore-cancel",
    ]);
    hung_opts.deadline_base = Duration::from_millis(150);
    let hung_runner = RunnerTranscriber::spawn(&info, Path::new("/dev/null"), None, &hung_opts)
        .await
        .expect("spawn hung streaming runner");
    #[cfg(target_os = "linux")]
    let hung_pid = hung_runner.info().pid;
    let mut hs = hung_runner.start_session();
    hs.audio.send(vec![0.1f32; 160]).await.unwrap();
    let timeout_err = hs.events.recv().await.unwrap().unwrap_err();
    assert!(
        matches!(timeout_err, MelstrideError::RunnerTimeout(_)),
        "expected RunnerTimeout, got {timeout_err:?}"
    );
    assert!(!hung_runner.is_healthy());
    #[cfg(target_os = "linux")]
    assert!(wait_until_exited(hung_pid, Duration::from_secs(2)).await);
    drop(hung_runner);

    // 3. Responsive slow stream feed obeys cancel on timeout: returns RunnerTimeout
    //    while keeping the runner alive and healthy.
    let mut slow_opts = fake_opts(&["--fake-streaming", "--fake-delay-ms", "5000"]);
    slow_opts.deadline_base = Duration::from_millis(150);
    let resp_runner = RunnerTranscriber::spawn(&info, Path::new("/dev/null"), None, &slow_opts)
        .await
        .expect("spawn responsive slow runner");
    let mut rs = resp_runner.start_session();
    rs.audio.send(vec![0.1f32; 160]).await.unwrap();
    let timeout_err = rs.events.recv().await.unwrap().unwrap_err();
    assert!(
        matches!(timeout_err, MelstrideError::RunnerTimeout(_)),
        "expected RunnerTimeout, got {timeout_err:?}"
    );
    assert!(
        resp_runner.is_healthy(),
        "runner that honors cancel on stream timeout must stay alive"
    );
    drop(resp_runner);

    // 4. NaN sample mid-stream returns InvalidInput while keeping the runner healthy.
    let clean_runner = RunnerTranscriber::spawn(
        &info,
        Path::new("/dev/null"),
        None,
        &fake_opts(&["--fake-streaming"]),
    )
    .await
    .expect("spawn clean runner");
    let clean_pid = clean_runner.info().pid;
    let mut bad = clean_runner.start_session();
    bad.audio.send(vec![0.0, f32::NAN, 0.1]).await.unwrap();
    let err = bad.events.recv().await.unwrap().unwrap_err();
    assert!(
        matches!(err, MelstrideError::InvalidInput(_)),
        "expected InvalidInput, got {err:?}"
    );
    assert!(clean_runner.is_healthy());
    assert_eq!(clean_runner.info().pid, clean_pid);

    // Follow-up session works cleanly after InvalidInput.
    let mut ok_session = clean_runner.start_session();
    ok_session.audio.send(vec![0.1f32; 800]).await.unwrap();
    drop(ok_session.audio);
    let mut ok_final = None;
    while let Some(ev) = ok_session.events.recv().await {
        if let TranscriptEvent::Final(seg) = ev.unwrap() {
            ok_final = Some(seg.text);
        }
    }
    assert_eq!(ok_final.as_deref(), Some("chunk1(800)"));
}

#[tokio::test]
async fn backwards_compatibility_legacy_runner_and_offline_model_fallback() {
    let info = model_info();

    // 1. Legacy runner (omits `supports_streaming` in ready JSON) falls back cleanly
    //    to buffered offline transcription and never sends streaming ops.
    let legacy_runner = RunnerTranscriber::spawn(
        &info,
        Path::new("/dev/null"),
        None,
        &fake_opts(&["--fake-legacy-ready"]),
    )
    .await
    .expect("spawn legacy runner");
    assert!(!legacy_runner.ready_info().supports_streaming);
    assert!(!legacy_runner.descriptor().streaming);

    let local_legacy = LocalTranscriber::from_runner(legacy_runner);
    assert!(!local_legacy.supports_streaming());

    let mut session = local_legacy.start_session();
    session.audio.send(vec![0.1f32; 8000]).await.unwrap();
    session.audio.send(vec![0.1f32; 16000]).await.unwrap();
    drop(session.audio);

    let ev = session.events.recv().await.unwrap().unwrap();
    match ev {
        TranscriptEvent::Final(seg) => {
            assert_eq!(seg.text, "fake: 24000 samples");
            assert_eq!(seg.start, 0.0);
            assert!((seg.end - 1.5).abs() < 1e-4);
        }
        other => panic!("expected Final from legacy fallback, got {other:?}"),
    }
    assert!(session.events.recv().await.is_none());
    assert!(local_legacy.healthy());
    drop(local_legacy);

    // 2. Offline-only model on new runner (`supports_streaming: false`) also falls back
    //    to buffered offline mode AND cancels promptly when `events` is dropped mid-run.
    let offline_runner = RunnerTranscriber::spawn(
        &info,
        Path::new("/dev/null"),
        None,
        &fake_opts(&["--fake-delay-ms", "3000"]),
    )
    .await
    .expect("spawn offline slow runner");
    assert!(!offline_runner.descriptor().streaming);

    let offline_session = offline_runner.start_session();
    offline_session
        .audio
        .send(vec![0.1f32; 1600])
        .await
        .unwrap();
    drop(offline_session.audio);
    tokio::time::sleep(Duration::from_millis(100)).await;

    let dropped_at = Instant::now();
    drop(offline_session.events);

    let follow = offline_runner
        .transcribe(AudioBuffer::new(vec![0.1f32; 160]), None)
        .await
        .expect("follow-up after cancelled offline session");
    assert_eq!(follow.text, "fake: 160 samples");
    assert!(
        dropped_at.elapsed() < Duration::from_millis(4200),
        "offline start_session cancel waited for full 3s delay: {:?}",
        dropped_at.elapsed()
    );
    assert!(offline_runner.is_healthy());
}

#[tokio::test]
async fn native_streaming_respects_default_and_override_language() {
    let info = model_info();
    let runner = RunnerTranscriber::spawn(
        &info,
        Path::new("/dev/null"),
        Some("fr".into()),
        &fake_opts(&["--fake-streaming"]),
    )
    .await
    .expect("spawn streaming runner with default language");
    let local = LocalTranscriber::from_runner(runner);

    let mut s = local.start_session_with_language(Some("de".into()));
    s.audio.send(vec![0.1f32; 1600]).await.unwrap();
    drop(s.audio);
    let mut got_final = None;
    while let Some(ev) = s.events.recv().await {
        if let TranscriptEvent::Final(seg) = ev.unwrap() {
            got_final = Some(seg);
        }
    }
    assert_eq!(got_final.unwrap().text, "chunk1(1600)");
    assert!(local.healthy());
}

#[tokio::test]
async fn native_streaming_tolerates_stray_stdout_fails_fast_on_garbage_and_exits_after_drop() {
    let info = model_info();

    // 1. Stray Rust and C stdout noise during startup and stream_begin must not corrupt framing.
    let noisy = RunnerTranscriber::spawn(
        &info,
        Path::new("/dev/null"),
        None,
        &fake_opts(&["--fake-streaming", "--fake-print-stdout"]),
    )
    .await
    .expect("spawn noisy streaming runner");
    #[cfg(target_os = "linux")]
    let noisy_pid = noisy.info().pid;
    let mut s = noisy.start_session();
    // Drop the RunnerTranscriber handle while the streaming session is still active:
    // the in-flight session must finish cleanly, and the child must exit once the session ends.
    drop(noisy);

    s.audio.send(vec![0.1f32; 1600]).await.unwrap();
    let p = s.events.recv().await.unwrap().unwrap();
    assert!(matches!(p, TranscriptEvent::Partial(ref t) if t == "chunk1(1600)"));
    drop(s.audio);
    let f = s.events.recv().await.unwrap().unwrap();
    assert!(matches!(f, TranscriptEvent::Final(ref seg) if seg.text == "chunk1(1600)"));
    assert!(s.events.recv().await.is_none());
    drop(s.events);

    #[cfg(target_os = "linux")]
    assert!(
        wait_until_exited(noisy_pid, Duration::from_secs(3)).await,
        "runner pid {noisy_pid} did not exit after active stream completed and handle dropped"
    );

    // 2. Corrupted protocol frame during streaming fails fast with RunnerCrashed and kills runner.
    let bad = RunnerTranscriber::spawn(
        &info,
        Path::new("/dev/null"),
        None,
        &fake_opts(&["--fake-streaming", "--fake-garbage-after", "0"]),
    )
    .await
    .expect("spawn garbage streaming runner");
    #[cfg(target_os = "linux")]
    let bad_pid = bad.info().pid;
    let mut bs = bad.start_session();
    let started = Instant::now();
    let err = bs.events.recv().await.unwrap().unwrap_err();
    assert!(
        matches!(err, MelstrideError::RunnerCrashed(ref msg) if msg.contains("protocol error")),
        "expected RunnerCrashed protocol error, got {err:?}"
    );
    assert!(started.elapsed() < Duration::from_secs(2));
    assert!(!bad.is_healthy());
    #[cfg(target_os = "linux")]
    assert!(wait_until_exited(bad_pid, Duration::from_secs(2)).await);
}

#[tokio::test]
async fn native_streaming_idle_session_cancelled_queued_session_proceeds_runner_reused() {
    let info = model_info();
    let mut opts = fake_opts(&["--fake-streaming"]);
    opts.stream_idle_timeout = Duration::from_millis(200);
    let runner = RunnerTranscriber::spawn(&info, Path::new("/dev/null"), None, &opts)
        .await
        .expect("spawn fake streaming runner");
    let pid = runner.info().pid;

    // A stalled caller: opens a session, sends one chunk, then neither sends nor drops anything.
    let mut stalled = runner.start_session();
    stalled.audio.send(vec![0.1f32; 1600]).await.unwrap();
    let first = tokio::time::timeout(Duration::from_secs(2), stalled.events.recv())
        .await
        .expect("partial arrived promptly")
        .expect("event before close")
        .expect("no error");
    assert!(matches!(first, TranscriptEvent::Partial(ref p) if p == "chunk1(1600)"));

    // A second session queues behind the stalled one on the single compute thread.
    let mut waiting = runner.start_session();
    waiting.audio.send(vec![0.2f32; 800]).await.unwrap();
    drop(waiting.audio);

    // Only the idle stream is cancelled, with a RunnerTimeout, while its audio sender is alive.
    let idle_err = tokio::time::timeout(Duration::from_secs(3), stalled.events.recv())
        .await
        .expect("idle cancel must fire within a bounded time")
        .expect("idle error event")
        .unwrap_err();
    assert!(
        matches!(idle_err, MelstrideError::RunnerTimeout(ref m) if m.contains("idle")),
        "expected idle RunnerTimeout, got {idle_err:?}"
    );
    assert!(stalled.events.recv().await.is_none());

    // The queued session was freed by the cancel and completes normally.
    let mut waiting_final = None;
    while let Some(ev) = tokio::time::timeout(Duration::from_secs(3), waiting.events.recv())
        .await
        .expect("queued session must finish after the idle stream is cancelled")
    {
        if let TranscriptEvent::Final(seg) = ev.expect("queued session must not error") {
            waiting_final = Some(seg.text);
        }
    }
    assert_eq!(waiting_final.as_deref(), Some("chunk1(800)"));

    // Runner reuse: same PID, offline and streaming requests work right away.
    let offline = tokio::time::timeout(
        Duration::from_secs(2),
        runner.transcribe(AudioBuffer::new(vec![0.05f32; 160]), None),
    )
    .await
    .expect("offline transcribe is not stuck behind the cancelled stream")
    .expect("offline transcribe after idle cancel");
    assert_eq!(offline.text, "fake: 160 samples");

    let mut again = runner.start_session();
    again.audio.send(vec![0.1f32; 320]).await.unwrap();
    drop(again.audio);
    let mut again_final = None;
    while let Some(ev) = tokio::time::timeout(Duration::from_secs(2), again.events.recv())
        .await
        .expect("reused runner streams again")
    {
        if let TranscriptEvent::Final(seg) = ev.unwrap() {
            again_final = Some(seg.text);
        }
    }
    assert_eq!(again_final.as_deref(), Some("chunk1(320)"));
    assert!(runner.is_healthy());
    assert_eq!(runner.info().pid, pid);
}

#[tokio::test]
async fn native_streaming_idle_timeout_never_cancels_slow_inflight_feeds_or_finalize() {
    let info = model_info();
    // Each feed and the finalize take 500 ms, longer than the 300 ms idle limit.
    let mut opts = fake_opts(&["--fake-streaming", "--fake-delay-ms", "500"]);
    opts.stream_idle_timeout = Duration::from_millis(300);
    let runner = RunnerTranscriber::spawn(&info, Path::new("/dev/null"), None, &opts)
        .await
        .expect("spawn slow streaming runner");
    let pid = runner.info().pid;

    let mut session = runner.start_session();
    session.audio.send(vec![0.1f32; 160]).await.unwrap();
    let first = tokio::time::timeout(Duration::from_secs(3), session.events.recv())
        .await
        .expect("slow partial arrived")
        .expect("event before close")
        .expect("in-flight feed must not be idle-cancelled");
    assert!(matches!(first, TranscriptEvent::Partial(ref p) if p == "chunk1(160)"));

    // Next chunk arrives well inside the idle window; then input closes and finalize runs slowly.
    session.audio.send(vec![0.2f32; 160]).await.unwrap();
    drop(session.audio);
    let mut got_final = None;
    while let Some(ev) = tokio::time::timeout(Duration::from_secs(5), session.events.recv())
        .await
        .expect("slow session completes")
    {
        if let TranscriptEvent::Final(seg) = ev.expect("slow session must not error") {
            got_final = Some(seg.text);
        }
    }
    assert_eq!(got_final.as_deref(), Some("chunk1(160) chunk2(160)"));
    assert!(runner.is_healthy());
    assert_eq!(runner.info().pid, pid);
}

#[tokio::test]
async fn native_streaming_finalize_deadline_scales_with_buffered_audio_under_small_base() {
    let info = model_info();
    // Silent chunks report all received audio as `buffered_ms`. Every feed and the finalize
    // take 300 ms, longer than the tiny 150 ms `deadline_base` override. Feeds are covered by
    // the 1 s chunk allowance; only the buffered-audio term (5 s * 2) lets finalize finish.
    let mut opts = fake_opts(&[
        "--fake-streaming",
        "--fake-stream-silent-chunks",
        "5",
        "--fake-delay-ms",
        "300",
    ]);
    opts.deadline_base = Duration::from_millis(150);
    let runner = RunnerTranscriber::spawn(&info, Path::new("/dev/null"), None, &opts)
        .await
        .expect("spawn slow silent-chunk runner");
    let pid = runner.info().pid;

    let mut session = runner.start_session();
    for _ in 0..5 {
        session.audio.send(vec![0.1f32; 16_000]).await.unwrap();
    }
    drop(session.audio);

    let mut got_final = None;
    while let Some(ev) = tokio::time::timeout(Duration::from_secs(10), session.events.recv())
        .await
        .expect("session completes")
    {
        if let TranscriptEvent::Final(seg) = ev.expect("finalize must not spuriously time out") {
            got_final = Some(seg);
        }
    }
    let seg = got_final.expect("final segment");
    assert_eq!(seg.text, "fake stream: 80000 samples");
    assert!(runner.is_healthy());
    assert_eq!(runner.info().pid, pid);
}

#[tokio::test]
async fn native_streaming_stalled_session_times_out_in_bounded_time_and_runner_respawns() {
    let info = model_info();
    // Runner that ignores cancel: the deadline stays finite (base + small allowance), the
    // runner is killed, and a fresh runner serves the next session.
    let mut hung_opts = fake_opts(&[
        "--fake-streaming",
        "--fake-delay-ms",
        "5000",
        "--fake-ignore-cancel",
    ]);
    hung_opts.deadline_base = Duration::from_millis(150);
    let hung = RunnerTranscriber::spawn(&info, Path::new("/dev/null"), None, &hung_opts)
        .await
        .expect("spawn hung runner");
    let mut hs = hung.start_session();
    let started = Instant::now();
    hs.audio.send(vec![0.1f32; 160]).await.unwrap();
    drop(hs.audio);
    let err = tokio::time::timeout(Duration::from_secs(6), hs.events.recv())
        .await
        .expect("stalled session must time out in bounded time")
        .expect("timeout event")
        .unwrap_err();
    assert!(
        matches!(err, MelstrideError::RunnerTimeout(_)),
        "expected RunnerTimeout, got {err:?}"
    );
    assert!(started.elapsed() < Duration::from_secs(6));
    assert!(!hung.is_healthy());
    drop(hung);

    let fresh = RunnerTranscriber::spawn(
        &info,
        Path::new("/dev/null"),
        None,
        &fake_opts(&["--fake-streaming"]),
    )
    .await
    .expect("spawn replacement runner");
    let mut s = fresh.start_session();
    s.audio.send(vec![0.1f32; 800]).await.unwrap();
    drop(s.audio);
    let mut fin = None;
    while let Some(ev) = s.events.recv().await {
        if let TranscriptEvent::Final(seg) = ev.unwrap() {
            fin = Some(seg.text);
        }
    }
    assert_eq!(fin.as_deref(), Some("chunk1(800)"));
}
