//! Optional local CPU voice activity detection (Silero VAD v6, ONNX Runtime).
//!
//! [`LocalVad`] is a thin capability adapter over the shared
//! [`RunnerProcess`] supervisor speaking runner protocol v1. It spawns the
//! managed or sibling `melstride-runner-onnx` executable
//! without searching `PATH`, with explicit, canonicalized model and runtime paths. No
//! registry lookup, download, or cloud fallback is involved.
//!
//! Wire contract (adapter-local structs; `melstride-core` is unchanged):
//!
//! * handshake: `ready: true`, `protocol: 1`, `variant: "silero-v6"`,
//!   `backend: "onnxruntime"`, `device: "cpu"`, `threads: 1`;
//! * request: JSON `{"op":"vad","id":n}` followed by one PCM frame of 16 kHz
//!   mono `f32` samples;
//! * reply: `{"id":n,"ok":true,"probabilities":[...]}` with exactly one value
//!   in `[0, 1]` per 512-sample window (the final window zero padded), or the
//!   standard `ok: false` runner error envelope;
//! * cancellation: `{"op":"cancel","id":n}`, sent by the shared transport when
//!   a call is dropped or its deadline expires.

use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::time::Duration;

use melstride_core::runner::{
    FrameError, MAX_FRAME_LEN, MAX_JSON_FRAME_LEN, ReadyOk, RunnerError, RunnerErrorKind,
};
use melstride_core::{AudioBuffer, MelstrideError};
use serde::{Deserialize, Serialize};

use crate::runner_process::{
    DEFAULT_DEADLINE_BASE, DEFAULT_READY_TIMEOUT, ProcessReply, RequestBinary, RunnerProcess,
    RunnerProcessConfig,
};

/// Executable basename of the ONNX Runtime runner subprocess.
const ONNX_RUNNER_BIN: &str = "melstride-runner-onnx";

/// Label used in runner logs and error messages.
const VAD_LABEL: &str = "silero-vad-v6";

/// Required handshake fields.
const EXPECTED_VARIANT: &str = "silero-v6";
const EXPECTED_BACKEND: &str = "onnxruntime";
const EXPECTED_DEVICE: &str = "cpu";
const EXPECTED_THREADS: u32 = 1;

/// Input sample rate in Hz (mono only).
const SAMPLE_RATE: u32 = 16_000;

/// Samples per speech probability (32 ms at 16 kHz).
const WINDOW_SAMPLES: usize = 512;

/// Longest accepted clip.
const MAX_SECONDS: usize = 600;

/// Longest accepted clip in samples (exactly 600 s is accepted).
const MAX_SAMPLES: usize = MAX_SECONDS * SAMPLE_RATE as usize;

/// Most probabilities a valid reply can carry.
const MAX_WINDOWS: usize = MAX_SAMPLES.div_ceil(WINDOW_SAMPLES);

// The longest clip fits in one PCM frame.
const _: () = assert!(MAX_SAMPLES * 4 <= MAX_FRAME_LEN);
// The longest reply fits in one JSON frame: a shortest round-trip f32 plus a
// comma is at most ~16 bytes; 24 bytes per value leaves room for the envelope.
const _: () = assert!(MAX_WINDOWS * 24 + 256 <= MAX_JSON_FRAME_LEN);

/// `{"op":"vad","id":n}` request header (followed by one PCM frame).
#[derive(Serialize)]
struct VadRequestWire {
    op: &'static str,
    id: u64,
}

/// `{"id":n,"ok":true,"probabilities":[...]}` success reply.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct VadReplyWire {
    id: u64,
    ok: bool,
    probabilities: Vec<f32>,
}

/// One loaded Silero VAD v6 model in a dedicated `melstride-runner-onnx` process.
///
/// Calls on one instance are serialized; every clip is analyzed independently
/// (no recurrent state carries over between calls). The runner is killed when
/// the instance is dropped. Requires a Tokio runtime with I/O and time enabled.
///
/// ```no_run
/// # async fn example() -> Result<(), melstride::MelstrideError> {
/// use std::path::Path;
/// let vad = melstride::LocalVad::load(
///     Path::new("models/silero_vad_v6.onnx"),
///     Path::new("lib/libonnxruntime.so"),
/// )
/// .await?;
/// let probabilities = vad.analyze(melstride::AudioBuffer::new(vec![0.0; 16_000])).await?;
/// assert_eq!(probabilities.len(), 32); // one per 512 samples, final window padded
/// # Ok(()) }
/// ```
pub struct LocalVad {
    process: RunnerProcess,
    /// Serializes `analyze` calls on this instance.
    serial: tokio::sync::Mutex<()>,
}

impl LocalVad {
    /// Canonicalize `model` (Silero VAD v6 `.onnx`) and `runtime` (the ONNX
    /// Runtime shared library), then spawn the managed or sibling `melstride-runner-onnx`
    /// with `--model ABS --runtime ABS` and verify its `ready` handshake.
    pub async fn load(model: &Path, runtime: &Path) -> Result<Self, MelstrideError> {
        let (model_abs, runtime_abs) = {
            let model = model.to_path_buf();
            let runtime = runtime.to_path_buf();
            tokio::task::spawn_blocking(move || {
                Ok::<_, MelstrideError>((
                    canonical_file(&model, "VAD model")?,
                    canonical_file(&runtime, "ONNX Runtime library")?,
                ))
            })
            .await
            .map_err(|e| MelstrideError::Model(format!("path resolution task failed: {e}")))??
        };

        let process = RunnerProcess::spawn(RunnerProcessConfig {
            bin_name: ONNX_RUNNER_BIN,
            runner_dir: None,
            label: VAD_LABEL,
            args: runner_args(&model_abs, &runtime_abs),
            extra_env_prefixes: &[],
            ready_timeout: DEFAULT_READY_TIMEOUT,
            deadline_base: DEFAULT_DEADLINE_BASE,
        })
        .await?;

        if let Err(reason) = check_ready(process.ready_info()) {
            let msg =
                format!("runner for '{VAD_LABEL}' reported an unexpected handshake: {reason}");
            process.fail_protocol(msg.clone()).await;
            return Err(MelstrideError::Model(msg));
        }

        Ok(Self {
            process,
            serial: tokio::sync::Mutex::new(()),
        })
    }

    /// Return one speech probability in `[0, 1]` per 512 samples (32 ms) of
    /// 16 kHz mono audio; the final partial window is zero padded by the
    /// runner. Rejects empty, non-finite, non-16 kHz-mono, or > 600 s input.
    pub async fn analyze(&self, audio: AudioBuffer) -> Result<Vec<f32>, MelstrideError> {
        let windows = check_audio(&audio)?;
        let deadline = self.process.deadline_base()
            + Duration::from_secs_f64(audio.samples.len() as f64 / f64::from(SAMPLE_RATE));

        let _serial = self.serial.lock().await;
        let mut sent_id = 0;
        let reply = self
            .process
            .request(
                |id| {
                    sent_id = id;
                    encode_request(id)
                },
                Some(RequestBinary::Pcm(audio.samples)),
                deadline,
            )
            .await?;

        match reply {
            ProcessReply::Ok(payload) => {
                let expected_id = sent_id;
                match parse_reply(&payload, expected_id, windows) {
                    Ok(probabilities) => Ok(probabilities),
                    Err(reason) => {
                        let msg = format!("runner protocol error ({reason})");
                        self.process.fail_protocol(msg.clone()).await;
                        Err(MelstrideError::RunnerCrashed(msg))
                    }
                }
            }
            ProcessReply::Err(error) => Err(map_vad_error(error)),
        }
    }

    /// `false` once the runner subprocess has exited or been killed.
    pub fn is_healthy(&self) -> bool {
        self.process.is_healthy()
    }
}

/// Resolve `path` to an absolute, symlink-free path naming an existing regular file.
fn canonical_file(path: &Path, what: &str) -> Result<PathBuf, MelstrideError> {
    if path.as_os_str().is_empty() {
        return Err(MelstrideError::InvalidInput(format!(
            "{what} path is empty"
        )));
    }
    let abs = std::fs::canonicalize(path)
        .map_err(|e| MelstrideError::Model(format!("{what} {}: {e}", path.display())))?;
    if !abs.is_file() {
        return Err(MelstrideError::Model(format!(
            "{what} {} is not a regular file",
            abs.display()
        )));
    }
    Ok(abs)
}

fn runner_args(model: &Path, runtime: &Path) -> Vec<OsString> {
    vec![
        OsString::from("--model"),
        model.as_os_str().to_os_string(),
        OsString::from("--runtime"),
        runtime.as_os_str().to_os_string(),
    ]
}

/// Verify the runner identifies as single-threaded CPU Silero VAD v6 on ONNX
/// Runtime. The protocol version is already checked by [`RunnerProcess`].
fn check_ready(ready: &ReadyOk) -> Result<(), String> {
    if ready.variant != EXPECTED_VARIANT {
        return Err(format!(
            "variant {:?}, expected {EXPECTED_VARIANT:?}",
            ready.variant
        ));
    }
    if ready.backend != EXPECTED_BACKEND {
        return Err(format!(
            "backend {:?}, expected {EXPECTED_BACKEND:?}",
            ready.backend
        ));
    }
    if ready.device != EXPECTED_DEVICE {
        return Err(format!(
            "device {:?}, expected {EXPECTED_DEVICE:?}",
            ready.device
        ));
    }
    if ready.threads != EXPECTED_THREADS {
        return Err(format!(
            "threads {}, expected {EXPECTED_THREADS}",
            ready.threads
        ));
    }
    Ok(())
}

/// Validate input audio and return the number of probabilities the runner must return.
fn check_audio(audio: &AudioBuffer) -> Result<usize, MelstrideError> {
    if audio.sample_rate != SAMPLE_RATE || audio.channels != 1 {
        return Err(MelstrideError::InvalidInput(format!(
            "VAD needs 16000 Hz mono audio, got {} Hz with {} channels",
            audio.sample_rate, audio.channels
        )));
    }
    if audio.samples.is_empty() {
        return Err(MelstrideError::InvalidInput("audio has no samples".into()));
    }
    if audio.samples.len() > MAX_SAMPLES {
        return Err(MelstrideError::InvalidInput(format!(
            "audio too long for VAD ({:.1} seconds; maximum is {MAX_SECONDS} seconds)",
            audio.samples.len() as f64 / f64::from(SAMPLE_RATE)
        )));
    }
    if let Some(i) = audio.samples.iter().position(|s| !s.is_finite()) {
        return Err(MelstrideError::InvalidInput(format!(
            "audio sample {i} is not finite"
        )));
    }
    Ok(audio.samples.len().div_ceil(WINDOW_SAMPLES))
}

fn encode_request(id: u64) -> Result<Vec<u8>, FrameError> {
    serde_json::to_vec(&VadRequestWire { op: "vad", id }).map_err(FrameError::from)
}

/// Decode and validate an `ok: true` reply against the request it answers.
fn parse_reply(payload: &[u8], expected_id: u64, windows: usize) -> Result<Vec<f32>, String> {
    let reply: VadReplyWire =
        serde_json::from_slice(payload).map_err(|e| format!("invalid VAD reply JSON: {e}"))?;
    if reply.id != expected_id {
        return Err(format!(
            "VAD reply id {} does not match request id {expected_id}",
            reply.id
        ));
    }
    if !reply.ok {
        return Err("VAD reply has ok: false without an error envelope".into());
    }
    if reply.probabilities.len() != windows {
        return Err(format!(
            "VAD reply has {} probabilities, expected {windows}",
            reply.probabilities.len()
        ));
    }
    if let Some(i) = reply
        .probabilities
        .iter()
        .position(|p| !(0.0..=1.0).contains(p))
    {
        return Err(format!(
            "VAD probability {i} is {}, outside [0, 1]",
            reply.probabilities[i]
        ));
    }
    Ok(reply.probabilities)
}

fn map_vad_error(error: RunnerError) -> MelstrideError {
    match error.kind {
        RunnerErrorKind::InvalidInput => MelstrideError::InvalidInput(error.message),
        RunnerErrorKind::Inference => {
            MelstrideError::Model(format!("VAD inference failed: {}", error.message))
        }
        RunnerErrorKind::Cancelled => {
            MelstrideError::Model(format!("VAD request cancelled: {}", error.message))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn ready(value: serde_json::Value) -> ReadyOk {
        serde_json::from_value(value).unwrap()
    }

    fn good_ready() -> serde_json::Value {
        json!({
            "protocol": 1,
            "variant": "silero-v6",
            "backend": "onnxruntime",
            "device": "cpu",
            "threads": 1
        })
    }

    fn invalid(r: Result<usize, MelstrideError>) -> String {
        match r {
            Err(MelstrideError::InvalidInput(m)) => m,
            other => panic!("expected InvalidInput, got {other:?}"),
        }
    }

    #[test]
    fn request_wire_shape() {
        let v: serde_json::Value = serde_json::from_slice(&encode_request(7).unwrap()).unwrap();
        assert_eq!(v, json!({"op": "vad", "id": 7}));
    }

    #[test]
    fn runner_args_pass_absolute_paths() {
        let args = runner_args(Path::new("/m/silero.onnx"), Path::new("/r/libort.so"));
        assert_eq!(
            args,
            ["--model", "/m/silero.onnx", "--runtime", "/r/libort.so"]
                .map(OsString::from)
                .to_vec()
        );
    }

    #[test]
    fn handshake_requires_silero_v6_onnxruntime_cpu_single_thread() {
        assert!(check_ready(&ready(good_ready())).is_ok());
        for (field, bad) in [
            ("variant", json!("silero-v5")),
            ("backend", json!("cuda")),
            ("device", json!("gpu")),
            ("threads", json!(4)),
        ] {
            let mut v = good_ready();
            v[field] = bad;
            let err = check_ready(&ready(v)).unwrap_err();
            assert!(err.contains(field), "{err}");
        }
        // Omitted fields default to empty/zero and are rejected, not assumed.
        assert!(check_ready(&ready(json!({"protocol": 1}))).is_err());
    }

    #[test]
    fn audio_window_count_rounds_up() {
        let n = |len| check_audio(&AudioBuffer::new(vec![0.0; len])).unwrap();
        assert_eq!(n(1), 1);
        assert_eq!(n(511), 1);
        assert_eq!(n(512), 1);
        assert_eq!(n(513), 2);
        assert_eq!(n(16_000), 32);
        assert_eq!(n(MAX_SAMPLES), 18_750);
    }

    #[test]
    fn audio_rejects_empty_nonfinite_overlong_and_wrong_format() {
        assert!(invalid(check_audio(&AudioBuffer::new(Vec::new()))).contains("no samples"));
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut s = vec![0.1; 1000];
            s[700] = bad;
            assert!(invalid(check_audio(&AudioBuffer::new(s))).contains("sample 700"));
        }
        let long = invalid(check_audio(&AudioBuffer::new(vec![0.0; MAX_SAMPLES + 1])));
        assert!(long.contains("600 seconds"), "{long}");

        let mut rate = AudioBuffer::new(vec![0.0; 100]);
        rate.sample_rate = 8_000;
        assert!(invalid(check_audio(&rate)).contains("8000 Hz"));
        let mut stereo = AudioBuffer::new(vec![0.0; 100]);
        stereo.channels = 2;
        assert!(invalid(check_audio(&stereo)).contains("2 channels"));
    }

    #[test]
    fn reply_accepts_exact_valid_probabilities() {
        let payload = br#"{"id":3,"ok":true,"probabilities":[0.0,0.5,1.0]}"#;
        assert_eq!(parse_reply(payload, 3, 3).unwrap(), vec![0.0, 0.5, 1.0]);
    }

    #[test]
    fn reply_rejects_malformed_or_inconsistent_payloads() {
        let cases: &[(&[u8], &str)] = &[
            (br#"{"id":4,"ok":true,"probabilities":[0.1,0.2]}"#, "id 4"),
            (
                br#"{"id":3,"ok":false,"probabilities":[0.1,0.2]}"#,
                "ok: false",
            ),
            (
                br#"{"id":3,"ok":true,"probabilities":[0.1]}"#,
                "1 probabilities",
            ),
            (
                br#"{"id":3,"ok":true,"probabilities":[0.1,0.2,0.3]}"#,
                "3 probabilities",
            ),
            (
                br#"{"id":3,"ok":true,"probabilities":[0.1,1.5]}"#,
                "probability 1",
            ),
            (
                br#"{"id":3,"ok":true,"probabilities":[-0.01,0.2]}"#,
                "probability 0",
            ),
            // Overflows f32 to infinity, which is outside [0, 1].
            (br#"{"id":3,"ok":true,"probabilities":[0.1,1e40]}"#, ""),
            (
                br#"{"id":3,"ok":true,"probabilities":[0.1,"0.2"]}"#,
                "invalid",
            ),
            (br#"{"id":3,"ok":true}"#, "invalid"),
            (br#"{"id":3,"ok":true,"probabilities":null}"#, "invalid"),
            (
                br#"{"id":3,"ok":true,"probabilities":[0.1,0.2],"extra":1}"#,
                "invalid",
            ),
            (
                br#"{"id":3,"ok":true,"done":true,"probabilities":[0.1,0.2]}"#,
                "invalid",
            ),
            (br#"{"ok":true,"probabilities":[0.1,0.2]}"#, "invalid"),
            (b"not json", "invalid"),
        ];
        for (payload, needle) in cases {
            let err = parse_reply(payload, 3, 2).unwrap_err();
            assert!(
                err.contains(needle),
                "{}: {err}",
                String::from_utf8_lossy(payload)
            );
        }
    }

    #[test]
    fn runner_errors_map_to_melstride_errors() {
        let err = |kind, message: &str| {
            map_vad_error(RunnerError {
                kind,
                message: message.into(),
            })
        };
        assert!(matches!(
            err(RunnerErrorKind::InvalidInput, "empty PCM"),
            MelstrideError::InvalidInput(m) if m == "empty PCM"
        ));
        assert!(matches!(
            err(RunnerErrorKind::Inference, "ort failed"),
            MelstrideError::Model(m) if m.contains("ort failed") && m.contains("VAD")
        ));
        assert!(matches!(
            err(RunnerErrorKind::Cancelled, "cancelled"),
            MelstrideError::Model(m) if m.contains("cancelled")
        ));
    }

    #[test]
    fn explicit_paths_must_name_existing_files() {
        let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
        let file = manifest.join("Cargo.toml");

        let abs = canonical_file(&file, "VAD model").unwrap();
        assert!(abs.is_absolute());
        assert!(matches!(
            canonical_file(Path::new(""), "VAD model"),
            Err(MelstrideError::InvalidInput(_))
        ));
        assert!(matches!(
            canonical_file(&manifest.join("no-such-model.onnx"), "VAD model"),
            Err(MelstrideError::Model(m)) if m.contains("VAD model")
        ));
        assert!(matches!(
            canonical_file(manifest, "VAD model"),
            Err(MelstrideError::Model(m)) if m.contains("not a regular file")
        ));
    }

    #[tokio::test]
    async fn load_rejects_missing_paths_before_spawn() {
        let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
        let existing = manifest.join("Cargo.toml");
        let missing = manifest.join("no-such-file");

        match LocalVad::load(&missing, &existing).await {
            Err(MelstrideError::Model(m)) => assert!(m.contains("VAD model"), "{m}"),
            Err(other) => panic!("unexpected error {other:?}"),
            Ok(_) => panic!("load succeeded with a missing model"),
        }
        match LocalVad::load(&existing, &missing).await {
            Err(MelstrideError::Model(m)) => assert!(m.contains("ONNX Runtime"), "{m}"),
            Err(other) => panic!("unexpected error {other:?}"),
            Ok(_) => panic!("load succeeded with a missing runtime"),
        }
    }
}
