//! Pipe-level tests of `melstride-runner-llama --fake` (no model download).

use std::io::Write;
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

use melstride_core::capability::{ChatMessage, ChatRole};
use melstride_core::runner::{
    ChatRunnerResponse, FRAME_HEADER_LEN, FrameKind, MAX_JSON_FRAME_LEN, PROTOCOL_VERSION,
    ReadyMessage, RunnerErrorKind, RunnerRequest, read_frame, write_json,
};

fn spawn_fake(extra_args: &[&str]) -> Child {
    Command::new(env!("CARGO_BIN_EXE_melstride-runner-llama"))
        .arg("--fake")
        .args(extra_args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn melstride-runner-llama")
}

fn read_json_frame<T: serde::de::DeserializeOwned>(r: &mut impl std::io::Read) -> T {
    let (kind, payload) = read_frame(r)
        .expect("read frame")
        .expect("expected frame before EOF");
    assert_eq!(kind, FrameKind::Json);
    serde_json::from_slice(&payload).expect("parse JSON frame")
}

fn user_msg(text: &str) -> Vec<ChatMessage> {
    vec![ChatMessage {
        role: ChatRole::User,
        content: text.to_string(),
    }]
}

#[test]
fn fake_handshake_streamed_chat_max_tokens_and_clean_eof() {
    let mut child = spawn_fake(&["--threads", "4"]);
    let mut stdin = child.stdin.take().unwrap();
    let mut stdout = child.stdout.take().unwrap();

    let ready: ReadyMessage = read_json_frame(&mut stdout);
    match ready {
        ReadyMessage::Ok(ok) => {
            assert_eq!(ok.protocol, PROTOCOL_VERSION);
            assert_eq!(ok.variant, "fake-llama");
            assert_eq!(ok.backend, "cpu");
            assert_eq!(ok.threads, 4);
        }
        other => panic!("expected ReadyMessage::Ok, got {other:?}"),
    }

    write_json(
        &mut stdin,
        &RunnerRequest::Chat {
            id: 1,
            messages: user_msg("hello world"),
            max_tokens: None,
            temperature: Some(0.0),
        },
    )
    .unwrap();

    let mut deltas = Vec::new();
    let summary = loop {
        match read_json_frame::<ChatRunnerResponse>(&mut stdout) {
            ChatRunnerResponse::Delta { id, delta } => {
                assert_eq!(id, 1);
                deltas.push(delta);
            }
            ChatRunnerResponse::Done { id, summary } => {
                assert_eq!(id, 1);
                break summary;
            }
            other => panic!("unexpected frame: {other:?}"),
        }
    };
    assert!(
        deltas.len() >= 3,
        "expected streamed deltas, got {deltas:?}"
    );
    assert_eq!(deltas.concat(), "fake chat: hello world");
    assert_eq!(summary.completion_tokens, deltas.len() as u32);
    assert!(summary.prompt_tokens > 0);

    // `max_tokens: Some(2)` bounds emitted deltas to 2 pieces.
    write_json(
        &mut stdin,
        &RunnerRequest::Chat {
            id: 2,
            messages: user_msg("one two three"),
            max_tokens: Some(2),
            temperature: None,
        },
    )
    .unwrap();
    let mut capped = Vec::new();
    loop {
        match read_json_frame::<ChatRunnerResponse>(&mut stdout) {
            ChatRunnerResponse::Delta { id: 2, delta } => capped.push(delta),
            ChatRunnerResponse::Done { id: 2, summary } => {
                assert_eq!(summary.completion_tokens, 2);
                break;
            }
            other => panic!("unexpected frame: {other:?}"),
        }
    }
    assert_eq!(capped.len(), 2);

    drop(stdin);
    let status = child.wait().unwrap();
    assert!(status.success(), "expected exit 0, got {status}");
}

#[test]
fn fake_cancel_running_mid_stream_and_queued_requests() {
    let mut child = spawn_fake(&["--fake-token-delay-ms", "1500"]);
    let mut stdin = child.stdin.take().unwrap();
    let mut stdout = child.stdout.take().unwrap();

    let ready: ReadyMessage = read_json_frame(&mut stdout);
    assert!(matches!(ready, ReadyMessage::Ok(_)));

    for id in [1u64, 2, 3] {
        write_json(
            &mut stdin,
            &RunnerRequest::Chat {
                id,
                messages: user_msg("slow stream"),
                max_tokens: None,
                temperature: None,
            },
        )
        .unwrap();
    }

    std::thread::sleep(Duration::from_millis(60));
    let started = Instant::now();
    write_json(&mut stdin, &RunnerRequest::Cancel { id: 2 }).unwrap();
    write_json(&mut stdin, &RunnerRequest::Cancel { id: 1 }).unwrap();
    write_json(&mut stdin, &RunnerRequest::Cancel { id: 3 }).unwrap();

    let mut cancelled_ids = Vec::new();
    while cancelled_ids.len() < 3 {
        match read_json_frame::<ChatRunnerResponse>(&mut stdout) {
            ChatRunnerResponse::Delta { .. } => {}
            ChatRunnerResponse::Err { id, error } => {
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
        "cancellation waited for full token delays: {:?}",
        started.elapsed()
    );

    drop(stdin);
    assert!(child.wait().unwrap().success());
}

#[test]
fn oversize_json_frame_terminates_runner() {
    let mut child = spawn_fake(&[]);
    let mut stdin = child.stdin.take().unwrap();
    let mut stdout = child.stdout.take().unwrap();

    let ready: ReadyMessage = read_json_frame(&mut stdout);
    assert!(matches!(ready, ReadyMessage::Ok(_)));

    let mut bad_header = [0u8; FRAME_HEADER_LEN];
    bad_header[..4].copy_from_slice(&((MAX_JSON_FRAME_LEN as u32) + 1).to_le_bytes());
    bad_header[4] = FrameKind::Json as u8;
    stdin.write_all(&bad_header).unwrap();
    stdin.flush().unwrap();

    let out = child.wait_with_output().unwrap();
    assert!(!out.status.success());
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("too large"), "stderr was: {stderr}");
}

#[test]
fn non_fake_missing_model_writes_ready_error_and_exits_nonzero() {
    let mut child = Command::new(env!("CARGO_BIN_EXE_melstride-runner-llama"))
        .args(["--model", "/nonexistent/melstride-missing-chat.gguf"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn llama runner");
    let mut stdout = child.stdout.take().unwrap();
    let ready: ReadyMessage = read_json_frame(&mut stdout);
    assert!(matches!(ready, ReadyMessage::Err { .. }), "{ready:?}");
    let status = child.wait().unwrap();
    assert!(!status.success());
}
