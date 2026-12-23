//! Exercise the same subprocess boundary used by LocalVad.
use melstride_core::runner::{FrameKind, read_frame};
use serde_json::Value;
use std::process::{Command, Stdio};

fn receive(out: &mut impl std::io::Read) -> Value {
    let (kind, bytes) = read_frame(out).unwrap().unwrap();
    assert_eq!(kind, FrameKind::Json);
    serde_json::from_slice(&bytes).unwrap()
}

fn runner() -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_melstride-runner-onnx"));
    cmd.stdin(Stdio::piped()).stdout(Stdio::piped());
    cmd
}

#[test]
fn missing_arguments_return_framed_error() {
    let output = runner().output().unwrap();
    assert!(!output.status.success());
    let msg = receive(&mut output.stdout.as_slice());
    assert_eq!(msg["ready"], false);
    assert!(msg["error"].as_str().unwrap().contains("--model"));
}

#[cfg(feature = "onnx")]
fn real_runner() -> std::process::Child {
    runner()
        .arg("--model")
        .arg(std::env::var_os("MELSTRIDE_VAD_MODEL").unwrap())
        .arg("--runtime")
        .arg(std::env::var_os("MELSTRIDE_ORT_LIB").unwrap())
        .spawn()
        .unwrap()
}

#[cfg(feature = "onnx")]
#[test]
#[ignore = "requires upstream Silero v6.2 and MELSTRIDE_ORT_LIB"]
fn silero_v62_matches_reference_across_frame_boundaries() {
    use melstride_core::runner::{write_json, write_pcm};
    use serde_json::json;

    // Exactly representable sawtooth. Period 113 shifts the phase at each
    // 512-sample boundary. The last frame has only 137 real samples.
    let pcm: Vec<f32> = (0..512 * 7 + 137)
        .map(|i| ((i % 113) as f32 - 56.) / 128.)
        .collect();
    // Python ONNX Runtime 1.31.1 CPU, v6.2 graph pinned in docs/VAD.md.
    // Pad the entire clip left by 64 and right by 375 zeros. Run 576-sample
    // slices at stride 512, feeding stateN back into the initially zero state.
    let expected = [
        0.04032296, 0.01402915, 0.00388268, 0.00077587, 0.00059429, 0.00055811, 0.00065517,
        0.00540817,
    ];
    let mut child = real_runner();
    let mut input = child.stdin.take().unwrap();
    let mut out = child.stdout.take().unwrap();
    let ready = receive(&mut out);
    assert_eq!(ready["ready"], true, "{ready}");
    write_json(&mut input, &json!({"id":1,"op":"vad"})).unwrap();
    write_pcm(&mut input, &pcm).unwrap();
    let reply = receive(&mut out);
    drop(input);
    assert!(child.wait().unwrap().success());
    assert_eq!(reply["ok"], true, "{reply}");
    let scores = reply["probabilities"].as_array().unwrap();
    assert_eq!(scores.len(), expected.len());
    for (index, (score, target)) in scores.iter().zip(expected).enumerate() {
        let actual = score.as_f64().unwrap();
        assert!(
            (actual - target).abs() < 1e-4,
            "frame {index}: expected {target}, got {actual}"
        );
    }
}

#[cfg(feature = "onnx")]
#[test]
#[ignore = "requires MELSTRIDE_VAD_MODEL and MELSTRIDE_ORT_LIB"]
fn real_cancel_then_reuse() {
    use melstride_core::runner::{write_json, write_pcm};
    use serde_json::json;
    let mut child = real_runner();
    let mut input = child.stdin.take().unwrap();
    let mut out = child.stdout.take().unwrap();
    let ready = receive(&mut out);
    assert_eq!(ready["ready"], true, "{ready}");
    write_json(&mut input, &json!({"id":1,"op":"vad"})).unwrap();
    write_pcm(&mut input, &vec![0.; 16000 * 60]).unwrap();
    write_json(&mut input, &json!({"id":1,"op":"cancel"})).unwrap();
    let cancelled = receive(&mut out);
    assert_eq!(cancelled["error"]["kind"], "cancelled");
    write_json(&mut input, &json!({"id":2,"op":"vad"})).unwrap();
    write_pcm(&mut input, &[0.; 513]).unwrap();
    let reply = receive(&mut out);
    assert_eq!(reply["id"], 2);
    let p = reply["probabilities"].as_array().unwrap();
    assert_eq!(p.len(), 2);
    assert!(p.iter().all(|v| v.as_f64().unwrap() < 0.1));
    drop(input);
    assert!(child.wait().unwrap().success());
}
