//! `melstride-runner-onnx` — CPU Silero VAD v6 subprocess runner.
//!
//! Speaks the shared `melstride_core::runner` framing (protocol v1). Diagnostics
//! go to stderr only; [`claim_frame_pipe`] keeps stray native stdout off the wire.
//!
//! - `{"op":"vad","id":n}` followed by one PCM frame (16 kHz mono f32 LE) →
//!   `{"id":n,"ok":true,"probabilities":[...]}`: one speech probability per
//!   512-sample window (32 ms), final window zero padded, recurrent state reset
//!   per clip; or the standard `RunnerResponse::Err`.
//! - `{"op":"cancel","id":n}` cancels the running clip (checked between windows)
//!   or removes a queued one and replies `cancelled`; unknown ids are ignored.
//! - stdin EOF cancels the running clip, drops the queue, and exits 0.
//!
//! Threads: the main thread reads frames and owns a bounded FIFO; the compute
//! thread loads and owns the engine (so it need not be `Send`) and runs jobs.

mod engine;

use std::collections::VecDeque;
use std::ffi::OsString;
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, mpsc};
use std::time::Instant;

use melstride_core::runner::{
    FRAME_HEADER_LEN, FrameError, FrameKind, FramePipe, PROTOCOL_VERSION, ReadyMessage, ReadyOk,
    RunnerError, RunnerErrorKind, RunnerResponse, claim_frame_pipe, decode_header, read_frame,
    write_json,
};
use serde::{Deserialize, Serialize};

use engine::Engine;

const WINDOW: usize = 512;
const SAMPLE_RATE: usize = 16_000;
const MAX_SECONDS: usize = 600;
const MAX_SAMPLES: usize = SAMPLE_RATE * MAX_SECONDS;
/// Jobs waiting behind the running one. Each may hold up to ~38 MB of PCM, so
/// the bound caps memory; overflow is rejected so the reader never blocks and
/// `cancel` frames are always read promptly.
const MAX_QUEUED: usize = 1;

/// Local request wire struct. Extra fields are ignored; the op is matched by name
/// so unsupported ops get a per-request error instead of killing the runner.
#[derive(Deserialize)]
struct WireRequest {
    op: String,
    id: u64,
}

#[derive(Serialize)]
struct VadOk<'a> {
    id: u64,
    ok: bool,
    probabilities: &'a [f32],
}

struct Job {
    id: u64,
    pcm: Vec<f32>,
}

struct Queue {
    jobs: VecDeque<Job>,
    running: Option<u64>,
    closed: bool,
}

struct Shared {
    queue: Mutex<Queue>,
    wake: Condvar,
    /// Cancel flag for the running job. Set and reset only under `queue`.
    cancel: AtomicBool,
    out: Mutex<BufWriter<FramePipe>>,
}

impl Shared {
    fn lock(&self) -> MutexGuard<'_, Queue> {
        self.queue.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Write one JSON frame (flushed by `write_json`). Returns false on failure.
    fn send<T: Serialize>(&self, msg: &T) -> bool {
        let mut out = self.out.lock().unwrap_or_else(|e| e.into_inner());
        match write_json(&mut *out, msg) {
            Ok(()) => true,
            Err(e) => {
                // Parent closing our stdout during shutdown is expected.
                if !matches!(&e, FrameError::Io(err) if err.kind() == io::ErrorKind::BrokenPipe) {
                    eprintln!("runner: onnx: failed to write frame: {e}");
                }
                false
            }
        }
    }

    fn fail(&self, id: u64, kind: RunnerErrorKind, message: impl Into<String>) {
        let error = RunnerError {
            kind,
            message: message.into(),
        };
        self.send(&RunnerResponse::Err { id, error });
    }
}

fn parse_args(mut args: impl Iterator<Item = OsString>) -> Result<(PathBuf, PathBuf), String> {
    let (mut model, mut runtime) = (None, None);
    while let Some(arg) = args.next() {
        let name = arg.to_string_lossy().into_owned();
        let slot = match name.as_str() {
            "--model" => &mut model,
            "--runtime" => &mut runtime,
            _ => return Err(format!("unexpected argument {name:?}")),
        };
        let value = args
            .next()
            .ok_or_else(|| format!("{name} requires a path"))?;
        if slot.replace(PathBuf::from(value)).is_some() {
            return Err(format!("{name} given more than once"));
        }
    }
    // The supervisor canonicalizes; refuse cwd-relative model/runtime loads.
    let check = |path: Option<PathBuf>, name: &str| -> Result<PathBuf, String> {
        let path = path.ok_or_else(|| format!("missing required argument {name} <path>"))?;
        if path.is_absolute() {
            Ok(path)
        } else {
            Err(format!("{name} must be absolute: {}", path.display()))
        }
    };
    Ok((check(model, "--model")?, check(runtime, "--runtime")?))
}

fn elapsed_ms(start: Instant) -> f64 {
    start.elapsed().as_secs_f64() * 1000.0
}

/// Resident set size in MiB from `/proc/self/status` (0 where unavailable).
fn rss_mb() -> u64 {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| {
            let line = s.lines().find(|l| l.starts_with("VmRSS:"))?;
            line.split_whitespace().nth(1)?.parse::<u64>().ok()
        })
        .map_or(0, |kb| kb / 1024)
}

/// Load the engine, warm it up on one silent window, and reset its state.
fn start(model: &Path, runtime: &Path) -> Result<(Engine, ReadyOk), String> {
    let t = Instant::now();
    let mut engine = Engine::load(model, runtime)?;
    let load_ms = elapsed_ms(t);
    let t = Instant::now();
    engine
        .predict(&[0.0; WINDOW])
        .map_err(|e| format!("warm-up inference failed: {e}"))?;
    engine.reset();
    let warmup_ms = elapsed_ms(t);
    let ready = ReadyOk {
        protocol: PROTOCOL_VERSION,
        variant: "silero-v6".into(),
        backend: "onnxruntime".into(),
        device: "cpu".into(),
        threads: 1,
        languages: Vec::new(),
        can_force_language: false,
        supports_streaming: false,
        load_ms,
        warmup_ms,
        rss_mb: rss_mb(),
        vram_mb: 0,
    };
    Ok((engine, ready))
}

fn validate(pcm: &[f32]) -> Result<(), String> {
    if pcm.is_empty() {
        return Err("empty PCM audio".into());
    }
    if pcm.len() > MAX_SAMPLES {
        let secs = pcm.len() as f64 / SAMPLE_RATE as f64;
        return Err(format!(
            "audio is {secs:.1} s; VAD accepts at most {MAX_SECONDS} s"
        ));
    }
    if let Some(i) = pcm.iter().position(|s| !s.is_finite()) {
        return Err(format!("non-finite PCM sample at index {i}"));
    }
    Ok(())
}

type JobError = (RunnerErrorKind, String);

/// Run one independent clip: reset state, then one probability per window.
fn analyze(engine: &mut Engine, pcm: &[f32], cancel: &AtomicBool) -> Result<Vec<f32>, JobError> {
    engine.reset();
    let mut probabilities = Vec::with_capacity(pcm.len().div_ceil(WINDOW));
    let mut frame = [0.0f32; WINDOW];
    for chunk in pcm.chunks(WINDOW) {
        if cancel.load(Ordering::Relaxed) {
            return Err((RunnerErrorKind::Cancelled, "cancelled".into()));
        }
        frame[..chunk.len()].copy_from_slice(chunk);
        frame[chunk.len()..].fill(0.0);
        let p = engine
            .predict(&frame)
            .map_err(|e| (RunnerErrorKind::Inference, e))?;
        if !p.is_finite() {
            let at = probabilities.len();
            return Err((
                RunnerErrorKind::Inference,
                format!("non-finite probability at window {at}"),
            ));
        }
        probabilities.push(p.clamp(0.0, 1.0));
    }
    Ok(probabilities)
}

fn compute_loop(mut engine: Engine, shared: &Shared) {
    loop {
        let job = {
            let mut q = shared.lock();
            loop {
                if let Some(job) = q.jobs.pop_front() {
                    // Reset under the lock: a cancel for this id cannot be lost and
                    // a late cancel for the previous id cannot leak into this one.
                    q.running = Some(job.id);
                    shared.cancel.store(false, Ordering::Relaxed);
                    break job;
                }
                if q.closed {
                    return;
                }
                q = shared.wake.wait(q).unwrap_or_else(|e| e.into_inner());
            }
        };
        let result = analyze(&mut engine, &job.pcm, &shared.cancel);
        drop(job.pcm);
        shared.lock().running = None;
        match result {
            Ok(probabilities) => {
                shared.send(&VadOk {
                    id: job.id,
                    ok: true,
                    probabilities: &probabilities,
                });
            }
            Err((kind, message)) => shared.fail(job.id, kind, message),
        }
    }
}

/// Read the PCM frame that must immediately follow a request header.
fn read_pcm(stdin: &mut impl Read, op: &str, id: u64) -> Result<Vec<f32>, String> {
    let mut header = [0; FRAME_HEADER_LEN];
    stdin.read_exact(&mut header).map_err(|e| e.to_string())?;
    let (kind, len) = decode_header(header).map_err(|e| e.to_string())?;
    if kind != FrameKind::Pcm || len > MAX_SAMPLES * 4 || !len.is_multiple_of(4) {
        return Err(format!("invalid PCM frame after {op} id={id}"));
    }
    // Decode in blocks to avoid retaining a second full clip during conversion.
    let mut samples = Vec::with_capacity(len / 4);
    let mut buf = [0u8; 16384];
    let mut left = len;
    while left > 0 {
        let n = left.min(buf.len());
        stdin.read_exact(&mut buf[..n]).map_err(|e| e.to_string())?;
        samples.extend(
            buf[..n]
                .as_chunks::<4>()
                .0
                .iter()
                .copied()
                .map(f32::from_le_bytes),
        );
        left -= n;
    }
    Ok(samples)
}

/// Reader loop. `Ok` on clean EOF; `Err` on a fatal protocol/framing error.
fn serve(stdin: &mut impl Read, shared: &Shared) -> Result<(), String> {
    loop {
        let payload = match read_frame(stdin).map_err(|e| e.to_string())? {
            None => return Ok(()),
            Some((FrameKind::Json, payload)) => payload,
            Some((FrameKind::Pcm, _)) => return Err("PCM frame without request header".into()),
        };
        let req: WireRequest =
            serde_json::from_slice(&payload).map_err(|e| format!("invalid JSON request: {e}"))?;
        let id = req.id;
        match req.op.as_str() {
            "vad" => {
                let pcm = read_pcm(stdin, "vad", id)?;
                if let Err(message) = validate(&pcm) {
                    shared.fail(id, RunnerErrorKind::InvalidInput, message);
                    continue;
                }
                let mut q = shared.lock();
                if q.jobs.len() >= MAX_QUEUED {
                    drop(q);
                    let message = format!("VAD runner busy: {MAX_QUEUED} requests already queued");
                    shared.fail(id, RunnerErrorKind::Inference, message);
                    continue;
                }
                q.jobs.push_back(Job { id, pcm });
                shared.wake.notify_one();
            }
            "cancel" => {
                let mut q = shared.lock();
                if q.running == Some(id) {
                    shared.cancel.store(true, Ordering::Relaxed);
                } else if let Some(pos) = q.jobs.iter().position(|j| j.id == id) {
                    q.jobs.remove(pos);
                    drop(q);
                    shared.fail(id, RunnerErrorKind::Cancelled, "cancelled");
                }
            }
            other => {
                // Keep framing aligned for the one other op that carries PCM.
                if other == "transcribe" {
                    read_pcm(stdin, other, id)?;
                }
                let message = format!("op {other:?} is not supported by melstride-runner-onnx");
                shared.fail(id, RunnerErrorKind::InvalidInput, message);
            }
        }
    }
}

fn main() -> ExitCode {
    let pipe = match claim_frame_pipe() {
        Ok(pipe) => pipe,
        Err(e) => {
            eprintln!("runner: onnx: failed to isolate stdout frame pipe: {e}");
            return ExitCode::from(1);
        }
    };
    // A panic on either thread would strand the other; report and exit so the
    // supervisor sees a crash instead of a hung runner.
    let default_hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        default_hook(info);
        let _ = io::stderr().flush();
        std::process::exit(101);
    }));

    let shared = Arc::new(Shared {
        queue: Mutex::new(Queue {
            jobs: VecDeque::new(),
            running: None,
            closed: false,
        }),
        wake: Condvar::new(),
        cancel: AtomicBool::new(false),
        out: Mutex::new(BufWriter::new(pipe)),
    });
    let ready_err = |error: String| {
        eprintln!("runner: onnx: startup failed: {error}");
        shared.send(&ReadyMessage::Err { error });
        ExitCode::from(1)
    };

    let (model, runtime) = match parse_args(std::env::args_os().skip(1)) {
        Ok(paths) => paths,
        Err(error) => return ready_err(error),
    };

    let (tx, rx) = mpsc::sync_channel(1);
    let spawned = {
        let shared = Arc::clone(&shared);
        std::thread::Builder::new()
            .name("vad-compute".into())
            .spawn(move || match start(&model, &runtime) {
                Ok((engine, ready)) => {
                    let _ = tx.send(Ok(ready));
                    compute_loop(engine, &shared);
                }
                Err(error) => {
                    let _ = tx.send(Err(error));
                }
            })
    };
    let compute = match spawned {
        Ok(handle) => handle,
        Err(e) => return ready_err(format!("failed to spawn compute thread: {e}")),
    };
    match rx.recv() {
        Ok(Ok(ready)) => {
            if !shared.send(&ReadyMessage::Ok(ready)) {
                return ExitCode::from(1);
            }
        }
        Ok(Err(error)) => return ready_err(error),
        Err(_) => return ready_err("compute thread exited during startup".into()),
    }

    // 64 KiB matches Linux's default pipe buffer, reducing reads on PCM frames.
    let mut stdin = BufReader::with_capacity(64 * 1024, io::stdin().lock());
    let code = match serve(&mut stdin, &shared) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("runner: onnx: protocol error: {e}");
            ExitCode::from(1)
        }
    };

    {
        let mut q = shared.lock();
        q.closed = true;
        q.jobs.clear();
        if q.running.is_some() {
            shared.cancel.store(true, Ordering::Relaxed);
        }
        shared.wake.notify_all();
    }
    if compute.join().is_err() {
        eprintln!("runner: onnx: compute thread panicked");
        return ExitCode::from(1);
    }
    code
}

#[cfg(test)]
mod tests {
    use super::*;

    fn os(args: &[&str]) -> impl Iterator<Item = OsString> {
        args.iter()
            .map(OsString::from)
            .collect::<Vec<_>>()
            .into_iter()
    }

    #[test]
    fn args_require_both_absolute_paths() {
        let root = std::env::current_dir().unwrap();
        let m = root.join("m.onnx");
        let r = root.join("runtime");
        let args = [
            OsString::from("--model"),
            m.clone().into_os_string(),
            "--runtime".into(),
            r.clone().into_os_string(),
        ];
        assert_eq!(parse_args(args.into_iter()).unwrap(), (m, r));
        assert!(parse_args(os(&["--model", "/m.onnx"])).is_err());
        assert!(parse_args(os(&["--model", "m.onnx", "--runtime", "/r"])).is_err());
        assert!(parse_args(os(&["--model", "/a", "--model", "/b", "--runtime", "/r"])).is_err());
        assert!(parse_args(os(&["--threads", "2"])).is_err());
    }

    #[test]
    fn pcm_block_boundary_and_oversize() {
        use melstride_core::runner::{encode_header, write_pcm};
        let samples = vec![0.125; 4097];
        let mut wire = Vec::new();
        write_pcm(&mut wire, &samples).unwrap();
        assert_eq!(read_pcm(&mut wire.as_slice(), "vad", 1).unwrap(), samples);
        let header = encode_header(FrameKind::Pcm, MAX_SAMPLES * 4 + 4).unwrap();
        assert!(
            read_pcm(&mut header.as_slice(), "vad", 1)
                .unwrap_err()
                .contains("invalid PCM")
        );
    }

    #[test]
    fn validation_bounds() {
        assert!(validate(&[]).is_err());
        assert!(validate(&[0.0, f32::NAN]).is_err());
        assert!(validate(&[f32::INFINITY]).is_err());
        assert!(validate(&vec![0.0; MAX_SAMPLES]).is_ok());
        assert!(validate(&vec![0.0; MAX_SAMPLES + 1]).is_err());
    }

    #[test]
    fn ok_reply_wire_shape() {
        let json = serde_json::to_string(&VadOk {
            id: 3,
            ok: true,
            probabilities: &[0.25, 1.0],
        })
        .unwrap();
        assert_eq!(json, r#"{"id":3,"ok":true,"probabilities":[0.25,1.0]}"#);
    }
}
