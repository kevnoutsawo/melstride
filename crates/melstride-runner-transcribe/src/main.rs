//! `melstride-runner-transcribe` — subprocess ASR runner powered by `transcribe.cpp`.
//!
//! Speaks the `melstride_core::runner` length-prefixed pipe protocol over stdin/stdout;
//! diagnostic logs go exclusively to stderr so stdout carries only frames.
//!
//! Architecture (docs/RUNNER.md D5):
//! - Main thread (reader): reads frames from stdin, pushes `transcribe` + PCM
//!   and streaming ASR (`stream_begin` / `stream_feed` / `stream_finalize`) jobs
//!   into a bounded FIFO queue, cancels queued jobs directly (replying
//!   `cancelled`), and signals the running job's [`CancelSignal`] on `cancel` or
//!   stdin EOF without blocking.
//! - Compute thread: owns the loaded `Model` and single `Session`, pops jobs
//!   one at a time, resets the cancel signal before each run/stream, and writes
//!   JSON responses through a mutex-guarded buffered stdout.

use std::collections::{HashMap, VecDeque};
use std::ffi::OsStr;
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::{Arc, Condvar, Mutex};
#[cfg(debug_assertions)]
use std::time::Duration;
use std::time::Instant;

use clap::{Parser, ValueEnum};
use melstride_core::TranscriptionSegment;
use melstride_core::runner::{
    FrameError, FrameKind, FramePipe, MAX_FRAME_LEN, MAX_STREAM_PCM_FRAME_LEN, PROTOCOL_VERSION,
    ReadyMessage, ReadyOk, RunnerError, RunnerErrorKind, RunnerRequest, RunnerResponse,
    RunnerTimings, TranscribeOk, TranscribeStreamResponse, TranscribeStreamUpdate,
    claim_frame_pipe, read_frame, read_frame_header, write_json,
};
use transcribe_cpp::{
    Backend, BackendMask, CancelToken, CommitPolicy, Device, DeviceType, Error as TranscribeError,
    Model, ModelOptions, RunOptions, Session, SessionOptions, Stream, StreamOptions, TimestampKind,
    Transcript, backend_available, devices, init_backends_with,
};

const SAMPLE_RATE: f32 = 16_000.0;

/// Environment variable for explicit opt-in Vulkan device selection (0-based numeric index).
const VULKAN_DEVICE_ENV: &str = "MELSTRIDE_VULKAN_DEVICE";

/// Stable stderr marker prefix emitted right before `ReadyMessage::Ok`.
const BACKEND_SELECTED_PREFIX: &str = "runner: backend_selected ";

/// Maximum queued PCM chunks per open stream so the reader thread stays
/// non-blocking and runner memory stays strictly bounded.
const MAX_STREAM_QUEUED_CHUNKS: usize = 16;

/// Maximum concurrent open/queued stream entries tracked by the runner.
const MAX_OPEN_STREAMS: usize = 16;

/// Number of recently terminated stream IDs remembered so late pipelined
/// `stream_feed`/`stream_finalize` frames after cancel/error/done are cleanly
/// drained and ignored.
const ENDED_STREAMS_CAP: usize = 128;

/// Read the next frame, decoding a PCM payload straight into its sample buffer
/// if it fits within `max_pcm_bytes`.
///
/// Other frame kinds and oversize/misaligned PCM payloads (up to
/// [`MAX_FRAME_LEN`]) are drained into a sink without allocating so the stream
/// stays aligned on the next frame.
fn read_pcm_frame_bounded(
    r: &mut impl Read,
    max_pcm_bytes: usize,
) -> Result<Option<(FrameKind, Vec<f32>)>, FrameError> {
    let Some((kind, len)) = read_frame_header(r)? else {
        return Ok(None);
    };
    if kind != FrameKind::Pcm || len > max_pcm_bytes || !len.is_multiple_of(4) {
        let drained = io::copy(&mut r.by_ref().take(len as u64), &mut io::sink())?;
        if drained != len as u64 {
            return Err(FrameError::UnexpectedEof);
        }
        return if kind != FrameKind::Pcm {
            Ok(Some((kind, Vec::new())))
        } else if len > max_pcm_bytes {
            Err(FrameError::Oversize {
                len,
                max: max_pcm_bytes,
            })
        } else {
            Err(FrameError::InvalidPcmLength(len))
        };
    }

    // `len` is already capped by `max_pcm_bytes` <= `MAX_FRAME_LEN`, so this
    // allocation is strictly bounded.
    let mut pcm = vec![0.0f32; len / 4];
    r.read_exact(bytemuck::cast_slice_mut(&mut pcm))
        .map_err(|e| match e.kind() {
            io::ErrorKind::UnexpectedEof => FrameError::UnexpectedEof,
            _ => FrameError::Io(e),
        })?;
    // The wire format is little-endian.
    if cfg!(target_endian = "big") {
        for sample in &mut pcm {
            *sample = f32::from_bits(sample.to_bits().swap_bytes());
        }
    }
    Ok(Some((kind, pcm)))
}

/// Read the next frame using the full offline PCM payload ceiling.
fn read_pcm_frame(r: &mut impl Read) -> Result<Option<(FrameKind, Vec<f32>)>, FrameError> {
    read_pcm_frame_bounded(r, MAX_FRAME_LEN)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum BackendArg {
    Auto,
    Cpu,
    Vulkan,
}

#[derive(Parser, Debug)]
#[command(
    name = "melstride-runner-transcribe",
    version,
    about = "Melstride transcription subprocess runner (transcribe.cpp)"
)]
struct Args {
    /// Path to the model file (GGUF or whisper.cpp .bin).
    #[arg(long)]
    model: Option<PathBuf>,

    /// CPU thread count (0 = transcribe.cpp default).
    #[arg(long, default_value_t = 0)]
    threads: u32,

    /// Compute backend selection.
    #[arg(long, value_enum, default_value_t = BackendArg::Auto)]
    backend: BackendArg,

    /// Debug-only fake mode for lifecycle tests (skips loading a model).
    #[cfg(debug_assertions)]
    #[arg(long)]
    fake: bool,

    /// Debug-only artificial delay per fake request, in milliseconds.
    #[cfg(debug_assertions)]
    #[arg(long, default_value_t = 0)]
    fake_delay_ms: u64,

    /// Debug-only: abort the runner on the Nth request (1-based).
    #[cfg(debug_assertions)]
    #[arg(long)]
    fake_crash_after: Option<u64>,

    /// Debug-only: override the protocol version reported in `ready`.
    #[cfg(debug_assertions)]
    #[arg(long, default_value_t = PROTOCOL_VERSION)]
    fake_protocol: u32,

    /// Debug-only: ignore `cancel` during `--fake-delay-ms` to simulate a hung runner.
    #[cfg(debug_assertions)]
    #[arg(long)]
    fake_ignore_cancel: bool,

    /// Debug-only: after N normal responses, write a frame with an unknown kind byte.
    #[cfg(debug_assertions)]
    #[arg(long)]
    fake_garbage_after: Option<u64>,

    /// Debug-only: after the handshake, stop reading stdin and sleep.
    #[cfg(debug_assertions)]
    #[arg(long)]
    fake_stop_reading: bool,

    /// Debug-only: `println!` junk to stdout before startup ready and before each response.
    #[cfg(debug_assertions)]
    #[arg(long)]
    fake_print_stdout: bool,

    /// Debug-only: panic on the compute thread after N normal responses.
    #[cfg(debug_assertions)]
    #[arg(long)]
    fake_panic_after: Option<u64>,

    /// Debug-only: report `can_force_language: false` (e.g. Parakeet-style capability).
    #[cfg(debug_assertions)]
    #[arg(long)]
    fake_no_force_language: bool,

    /// Debug-only: language code returned when auto-detecting (default `"en"`; pass `""` for none).
    #[cfg(debug_assertions)]
    #[arg(long)]
    fake_detect_language: Option<String>,

    /// Debug-only: advertise `supports_streaming: true` and serve native streaming ops.
    #[cfg(debug_assertions)]
    #[arg(long)]
    fake_streaming: bool,

    /// Debug-only: abort mid-stream after emitting an initial streaming update.
    #[cfg(debug_assertions)]
    #[arg(long)]
    fake_crash_mid_stream: bool,

    /// Debug-only: first N `stream_feed` chunks emit unchanged (`result_changed: false`) updates.
    #[cfg(debug_assertions)]
    #[arg(long, default_value_t = 0)]
    fake_stream_silent_chunks: usize,

    /// Debug-only: omit `supports_streaming` from the `ready` JSON to simulate an old runner.
    #[cfg(debug_assertions)]
    #[arg(long)]
    fake_legacy_ready: bool,

    /// Debug-only: pad each fake stream chunk's text with N bytes to exercise oversize responses.
    #[cfg(debug_assertions)]
    #[arg(long, default_value_t = 0)]
    fake_stream_pad_bytes: usize,
}

/// Shared cancellation primitive bridging `transcribe-cpp`'s [`CancelToken`]
/// and an interruptible wait used by debug `--fake-delay-ms`.
#[derive(Clone)]
struct CancelSignal {
    token: CancelToken,
    wake: Arc<(Mutex<bool>, Condvar)>,
}

impl CancelSignal {
    fn new() -> Self {
        Self {
            token: CancelToken::new(),
            wake: Arc::new((Mutex::new(false), Condvar::new())),
        }
    }

    fn cancel(&self) {
        self.token.cancel();
        let (lock, cvar) = &*self.wake;
        let mut cancelled = lock.lock().unwrap_or_else(|e| e.into_inner());
        *cancelled = true;
        cvar.notify_all();
    }

    fn reset(&self) {
        self.token.reset();
        let (lock, _) = &*self.wake;
        let mut cancelled = lock.lock().unwrap_or_else(|e| e.into_inner());
        *cancelled = false;
    }

    fn is_cancelled(&self) -> bool {
        self.token.is_cancelled()
    }

    #[cfg(debug_assertions)]
    fn sleep_cancellable(&self, duration: Duration) -> bool {
        if duration.is_zero() {
            return self.token.is_cancelled();
        }
        let deadline = Instant::now() + duration;
        let (lock, cvar) = &*self.wake;
        let mut cancelled = lock.lock().unwrap_or_else(|e| e.into_inner());
        while !*cancelled {
            let rem = deadline.saturating_duration_since(Instant::now());
            if rem.is_zero() {
                break;
            }
            let (guard, _) = cvar
                .wait_timeout(cancelled, rem)
                .unwrap_or_else(|e| e.into_inner());
            cancelled = guard;
        }
        *cancelled
    }
}

struct TranscribeJob {
    id: u64,
    language: Option<String>,
    pcm: Vec<f32>,
}

enum QueuedJob {
    Transcribe(TranscribeJob),
    Stream { id: u64, language: Option<String> },
}

impl QueuedJob {
    fn id(&self) -> u64 {
        match self {
            QueuedJob::Transcribe(j) => j.id,
            QueuedJob::Stream { id, .. } => *id,
        }
    }
}

enum StreamChunk {
    Pcm(Vec<f32>),
    Finalize,
}

struct StreamInbox {
    chunks: VecDeque<StreamChunk>,
    finalize_received: bool,
    cancelled: bool,
    failed_by_reader: Option<RunnerError>,
}

impl StreamInbox {
    fn new() -> Self {
        Self {
            chunks: VecDeque::new(),
            finalize_received: false,
            cancelled: false,
            failed_by_reader: None,
        }
    }
}

struct QueueState {
    queue: VecDeque<QueuedJob>,
    streams: HashMap<u64, StreamInbox>,
    ended_streams: VecDeque<u64>,
    running_id: Option<u64>,
    closed: bool,
}

impl QueueState {
    fn has_request_id(&self, id: u64) -> bool {
        self.running_id == Some(id)
            || self.streams.contains_key(&id)
            || self.queue.iter().any(|j| j.id() == id)
    }

    fn record_ended_stream(&mut self, id: u64) {
        if !self.ended_streams.contains(&id) {
            if self.ended_streams.len() >= ENDED_STREAMS_CAP {
                self.ended_streams.pop_front();
            }
            self.ended_streams.push_back(id);
        }
    }

    /// Fail an open stream from the reader thread. If the stream is currently
    /// running on the compute thread, stores the error and signals cancellation
    /// (returning `None`, because the compute thread will emit the single
    /// terminal error after resetting the native stream). If the stream is
    /// still queued, removes it immediately and returns `Some(error)` for the
    /// reader thread to emit.
    fn fail_stream_from_reader(
        &mut self,
        id: u64,
        error: RunnerError,
        cancel: &CancelSignal,
    ) -> Option<RunnerError> {
        if self.running_id == Some(id) {
            if let Some(inbox) = self.streams.get_mut(&id) {
                if !inbox.cancelled && inbox.failed_by_reader.is_none() {
                    inbox.failed_by_reader = Some(error);
                }
                inbox.chunks.clear();
            }
            cancel.cancel();
            None
        } else {
            if let Some(pos) = self.queue.iter().position(|j| j.id() == id) {
                self.queue.remove(pos);
            }
            self.streams.remove(&id);
            self.record_ended_stream(id);
            Some(error)
        }
    }
}

fn cancelled_error() -> RunnerError {
    RunnerError {
        kind: RunnerErrorKind::Cancelled,
        message: "cancelled".into(),
    }
}

fn normalize_lang_hint(language: Option<&str>) -> Option<String> {
    language
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.eq_ignore_ascii_case("auto"))
        .map(str::to_string)
}

/// Model-specific `transcribe.cpp` adapter (loads Parakeet GGUF, Whisper `.bin`,
/// streaming Parakeet/Moonshine/Voxtral GGUF, etc. and carries runtime
/// capability metadata for the shared execution loop).
struct TranscribeAdapter {
    // Held so `Session` stays bound to its loaded weights.
    _model: Model,
    session: Session,
    can_force_language: bool,
    supports_streaming: bool,
    single_language: Option<String>,
}

struct RealStream<'a> {
    stream: Stream<'a>,
    can_force_language: bool,
    single_language: Option<String>,
    lang_hint: Option<String>,
    total_samples: usize,
    compute_ms: f64,
}

/// Snapshot strings for one stream update, without copies the parent never reads.
///
/// The parent ignores the strings of an update where nothing changed, and
/// `display_text()` uses `committed + tentative`, falling back to `text` only
/// when both are empty. So skip the snapshot when unchanged and drop the
/// duplicate `text`, which halves the frame size and keeps long sessions under
/// the 1 MiB JSON frame cap longer.
fn update_texts(
    changed: bool,
    snapshot: impl FnOnce() -> (String, String, String),
) -> (String, String, String) {
    if !changed {
        return Default::default();
    }
    let (full, committed, tentative) = snapshot();
    if committed.is_empty() && tentative.is_empty() {
        (full, committed, tentative)
    } else {
        (String::new(), committed, tentative)
    }
}

impl RealStream<'_> {
    fn feed(&mut self, pcm: &[f32]) -> Result<TranscribeStreamUpdate, RunnerError> {
        let t0 = Instant::now();
        let update = self.stream.feed(pcm).map_err(map_transcribe_error)?;
        self.compute_ms += t0.elapsed().as_secs_f64() * 1000.0;
        self.total_samples = self.total_samples.saturating_add(pcm.len());
        let changed = update.result_changed || update.committed_changed || update.tentative_changed;
        let (text, committed, tentative) = update_texts(changed, || {
            let t = self.stream.text();
            (t.full, t.committed, t.tentative)
        });
        Ok(TranscribeStreamUpdate {
            revision: update.revision,
            result_changed: update.result_changed,
            committed_changed: update.committed_changed,
            tentative_changed: update.tentative_changed,
            text,
            committed,
            tentative,
            input_received_ms: update.input_received_ms,
            audio_committed_ms: update.audio_committed_ms,
            buffered_ms: update.buffered_ms,
        })
    }

    fn finalize(&mut self) -> Result<TranscribeOk, RunnerError> {
        let t0 = Instant::now();
        let update = self.stream.finalize().map_err(map_transcribe_error)?;
        self.compute_ms += t0.elapsed().as_secs_f64() * 1000.0;
        let snapshot = self.stream.snapshot();
        let duration_s = if self.total_samples > 0 {
            self.total_samples as f32 / SAMPLE_RATE
        } else {
            update.input_received_ms.max(0) as f32 / 1000.0
        };
        let segments = build_segments(&snapshot, duration_s);
        let language = resolve_output_language(
            snapshot.language.as_deref(),
            self.can_force_language,
            self.lang_hint.as_deref(),
            self.single_language.as_deref(),
        );
        Ok(TranscribeOk {
            text: snapshot.text.trim().to_string(),
            language,
            duration_s,
            segments,
            timings: RunnerTimings {
                mel_ms: f64::from(snapshot.timings.mel_ms),
                encode_ms: f64::from(snapshot.timings.encode_ms),
                decode_ms: f64::from(snapshot.timings.decode_ms),
                run_ms: Some(self.compute_ms),
            },
        })
    }
}

impl TranscribeAdapter {
    fn run(&mut self, job: &TranscribeJob) -> RunnerResponse {
        // transcribe.cpp expects `None` for auto-detection; passing `"auto"` fails
        // `accepts_language` on architectures that do not declare it as an alias.
        let lang_hint = normalize_lang_hint(job.language.as_deref());

        let opts = RunOptions {
            language: lang_hint.clone(),
            timestamps: TimestampKind::Auto,
            ..Default::default()
        };

        let run_start = Instant::now();
        match self.session.run(&job.pcm, &opts) {
            Ok(transcript) => {
                let run_ms = run_start.elapsed().as_secs_f64() * 1000.0;
                let duration_s = job.pcm.len() as f32 / SAMPLE_RATE;
                let segments = build_segments(&transcript, duration_s);
                let language = resolve_output_language(
                    transcript.language.as_deref(),
                    self.can_force_language,
                    lang_hint.as_deref(),
                    self.single_language.as_deref(),
                );
                RunnerResponse::Ok {
                    id: job.id,
                    output: TranscribeOk {
                        text: transcript.text.trim().to_string(),
                        language,
                        duration_s,
                        segments,
                        timings: RunnerTimings {
                            mel_ms: f64::from(transcript.timings.mel_ms),
                            encode_ms: f64::from(transcript.timings.encode_ms),
                            decode_ms: f64::from(transcript.timings.decode_ms),
                            run_ms: Some(run_ms),
                        },
                    },
                }
            }
            Err(err) => RunnerResponse::Err {
                id: job.id,
                error: map_transcribe_error(err),
            },
        }
    }

    fn begin_stream(&mut self, language: Option<&str>) -> Result<RealStream<'_>, RunnerError> {
        if !self.supports_streaming {
            return Err(RunnerError {
                kind: RunnerErrorKind::InvalidInput,
                message: "loaded model does not support native streaming".into(),
            });
        }
        let lang_hint = normalize_lang_hint(language);
        let run_opts = RunOptions {
            language: lang_hint.clone(),
            timestamps: TimestampKind::Auto,
            ..Default::default()
        };
        let stream_opts = StreamOptions {
            commit_policy: CommitPolicy::Auto,
            ..Default::default()
        };
        let t0 = Instant::now();
        let stream = self
            .session
            .stream(&run_opts, &stream_opts)
            .map_err(map_transcribe_error)?;
        let compute_ms = t0.elapsed().as_secs_f64() * 1000.0;
        Ok(RealStream {
            stream,
            can_force_language: self.can_force_language,
            single_language: self.single_language.clone(),
            lang_hint,
            total_samples: 0,
            compute_ms,
        })
    }
}

#[cfg(debug_assertions)]
struct FakeStream {
    id: u64,
    handled: u64,
    delay_ms: u64,
    ignore_cancel: bool,
    crash_mid_stream: bool,
    silent_chunks: usize,
    pad_bytes: usize,
    send_garbage: bool,
    language: String,
    chunks_seen: usize,
    total_samples: usize,
    revision: i32,
    committed: String,
    tentative: String,
    full_text: String,
    total_delay_ms: u64,
}

#[cfg(debug_assertions)]
impl FakeStream {
    fn feed(
        &mut self,
        pcm: &[f32],
        cancel: &CancelSignal,
    ) -> Result<TranscribeStreamUpdate, RunnerError> {
        if let Some(idx) = pcm.iter().position(|s| !s.is_finite()) {
            return Err(RunnerError {
                kind: RunnerErrorKind::InvalidInput,
                message: format!("non-finite PCM sample at index {idx}"),
            });
        }
        if self.ignore_cancel {
            std::thread::sleep(Duration::from_millis(self.delay_ms));
        } else if cancel.sleep_cancellable(Duration::from_millis(self.delay_ms)) {
            return Err(cancelled_error());
        }
        self.total_delay_ms = self.total_delay_ms.saturating_add(self.delay_ms);
        self.chunks_seen += 1;
        self.total_samples = self.total_samples.saturating_add(pcm.len());

        if self.crash_mid_stream && self.chunks_seen >= 2 {
            eprintln!(
                "fake runner: deliberate mid-stream crash on request #{} (id={}, chunk={})",
                self.handled, self.id, self.chunks_seen
            );
            let _ = io::stderr().flush();
            std::process::abort();
        }

        let input_received_ms = (self.total_samples as i64 * 1000) / (SAMPLE_RATE as i64);
        if self.chunks_seen <= self.silent_chunks {
            let (text, committed, tentative) = update_texts(false, Default::default);
            return Ok(TranscribeStreamUpdate {
                revision: self.revision,
                result_changed: false,
                committed_changed: false,
                tentative_changed: false,
                text,
                committed,
                tentative,
                input_received_ms,
                audio_committed_ms: 0,
                buffered_ms: input_received_ms,
            });
        }

        let mut committed_changed = false;
        if !self.tentative.is_empty() {
            self.committed.push_str(&self.tentative);
            committed_changed = true;
        }
        let token = format!(
            "chunk{}({}){}",
            self.chunks_seen,
            pcm.len(),
            "x".repeat(self.pad_bytes)
        );
        self.tentative = if self.committed.is_empty() {
            token
        } else {
            format!(" {token}")
        };
        self.full_text = format!("{}{}", self.committed, self.tentative);
        self.revision += 1;

        let (text, committed, tentative) = update_texts(true, || {
            (
                self.full_text.clone(),
                self.committed.clone(),
                self.tentative.clone(),
            )
        });
        Ok(TranscribeStreamUpdate {
            revision: self.revision,
            result_changed: true,
            committed_changed,
            tentative_changed: true,
            text,
            committed,
            tentative,
            input_received_ms,
            audio_committed_ms: if committed_changed {
                input_received_ms / 2
            } else {
                0
            },
            buffered_ms: 0,
        })
    }

    fn finalize(&mut self, cancel: &CancelSignal) -> Result<TranscribeOk, RunnerError> {
        if self.ignore_cancel {
            std::thread::sleep(Duration::from_millis(self.delay_ms));
        } else if cancel.sleep_cancellable(Duration::from_millis(self.delay_ms)) {
            return Err(cancelled_error());
        }
        self.total_delay_ms = self.total_delay_ms.saturating_add(self.delay_ms);
        if self.crash_mid_stream && self.chunks_seen >= 1 {
            eprintln!(
                "fake runner: deliberate mid-stream crash on finalize request #{} (id={})",
                self.handled, self.id
            );
            let _ = io::stderr().flush();
            std::process::abort();
        }
        let duration_s = self.total_samples as f32 / SAMPLE_RATE;
        let text = if self.total_samples == 0 {
            String::new()
        } else if !self.full_text.is_empty() {
            self.full_text.trim().to_string()
        } else {
            format!("fake stream: {} samples", self.total_samples)
        };
        let segments = if text.is_empty() {
            Vec::new()
        } else {
            vec![TranscriptionSegment {
                start: 0.0,
                end: duration_s,
                text: text.clone(),
            }]
        };
        Ok(TranscribeOk {
            text,
            language: self.language.clone(),
            duration_s,
            segments,
            timings: RunnerTimings {
                mel_ms: 0.0,
                encode_ms: self.total_delay_ms as f64,
                decode_ms: 0.0,
                run_ms: Some(self.total_delay_ms as f64),
            },
        })
    }
}

enum ActiveStream<'a> {
    Real(RealStream<'a>),
    #[cfg(debug_assertions)]
    Fake(FakeStream),
}

impl ActiveStream<'_> {
    fn feed(
        &mut self,
        pcm: &[f32],
        _cancel: &CancelSignal,
    ) -> Result<TranscribeStreamUpdate, RunnerError> {
        match self {
            ActiveStream::Real(s) => s.feed(pcm),
            #[cfg(debug_assertions)]
            ActiveStream::Fake(s) => s.feed(pcm, _cancel),
        }
    }

    fn finalize(&mut self, _cancel: &CancelSignal) -> Result<TranscribeOk, RunnerError> {
        match self {
            ActiveStream::Real(s) => s.finalize(),
            #[cfg(debug_assertions)]
            ActiveStream::Fake(s) => s.finalize(_cancel),
        }
    }

    #[cfg(debug_assertions)]
    fn should_send_garbage(&self) -> bool {
        matches!(
            self,
            ActiveStream::Fake(FakeStream {
                send_garbage: true,
                ..
            })
        )
    }
}

enum Engine {
    Real(TranscribeAdapter),
    #[cfg(debug_assertions)]
    Fake {
        delay_ms: u64,
        ignore_cancel: bool,
        crash_after: Option<u64>,
        crash_mid_stream: bool,
        garbage_after: Option<u64>,
        panic_after: Option<u64>,
        print_stdout: bool,
        can_force_language: bool,
        supports_streaming: bool,
        silent_chunks: usize,
        stream_pad_bytes: usize,
        detect_language: String,
        handled: u64,
    },
}

impl Engine {
    fn run(&mut self, job: &TranscribeJob, _cancel: &CancelSignal) -> RunnerResponse {
        match self {
            Engine::Real(adapter) => adapter.run(job),
            #[cfg(debug_assertions)]
            Engine::Fake {
                delay_ms,
                ignore_cancel,
                crash_after,
                panic_after,
                print_stdout,
                can_force_language,
                detect_language,
                handled,
                ..
            } => run_fake(
                *delay_ms,
                *ignore_cancel,
                *crash_after,
                *panic_after,
                *print_stdout,
                *can_force_language,
                detect_language,
                handled,
                job,
                _cancel,
            ),
        }
    }

    fn begin_stream(
        &mut self,
        _id: u64,
        language: Option<&str>,
    ) -> Result<ActiveStream<'_>, RunnerError> {
        match self {
            Engine::Real(adapter) => adapter.begin_stream(language).map(ActiveStream::Real),
            #[cfg(debug_assertions)]
            Engine::Fake {
                delay_ms,
                ignore_cancel,
                crash_after,
                crash_mid_stream,
                garbage_after,
                panic_after,
                print_stdout,
                can_force_language,
                supports_streaming,
                silent_chunks,
                stream_pad_bytes,
                detect_language,
                handled,
            } => {
                let id = _id;
                *handled += 1;
                if *print_stdout {
                    println!(
                        "stray stdout noise before stream request #{} (id={id})",
                        *handled
                    );
                    let _ = io::stdout().flush();
                    emit_fake_c_stdout(c"stray C stdout noise before fake stream request");
                }
                if panic_after.is_some_and(|n| *handled > n) {
                    panic!(
                        "fake runner: deliberate panic on stream request #{} (id={id})",
                        *handled
                    );
                }
                if crash_after.is_some_and(|n| *handled >= n) {
                    eprintln!(
                        "fake runner: deliberate crash on stream request #{} (id={id})",
                        *handled
                    );
                    let _ = io::stderr().flush();
                    std::process::abort();
                }
                if !*supports_streaming {
                    return Err(RunnerError {
                        kind: RunnerErrorKind::InvalidInput,
                        message: "loaded model does not support native streaming".into(),
                    });
                }
                let hint = normalize_lang_hint(language);
                let detected = (!detect_language.is_empty()).then_some(detect_language.as_str());
                let resolved_lang = if *can_force_language {
                    hint.as_deref().or(detected).unwrap_or("").to_string()
                } else {
                    detected.unwrap_or("").to_string()
                };
                Ok(ActiveStream::Fake(FakeStream {
                    id,
                    handled: *handled,
                    delay_ms: *delay_ms,
                    ignore_cancel: *ignore_cancel,
                    crash_mid_stream: *crash_mid_stream,
                    silent_chunks: *silent_chunks,
                    pad_bytes: *stream_pad_bytes,
                    send_garbage: garbage_after.is_some_and(|n| *handled > n),
                    language: resolved_lang,
                    chunks_seen: 0,
                    total_samples: 0,
                    revision: 0,
                    committed: String::new(),
                    tentative: String::new(),
                    full_text: String::new(),
                    total_delay_ms: 0,
                }))
            }
        }
    }

    #[cfg(debug_assertions)]
    fn should_send_garbage(&self) -> bool {
        matches!(
            self,
            Engine::Fake {
                garbage_after: Some(n),
                handled,
                ..
            } if *handled > *n
        )
    }
}

#[cfg(debug_assertions)]
fn emit_fake_c_stdout(msg: &std::ffi::CStr) {
    unsafe extern "C" {
        fn puts(s: *const std::ffi::c_char) -> std::ffi::c_int;
        fn fflush(stream: *mut std::ffi::c_void) -> std::ffi::c_int;
    }
    // SAFETY: `msg` is a valid NUL-terminated C string; `fflush(NULL)` flushes
    // all open C output streams (including `stdout`).
    unsafe {
        puts(msg.as_ptr());
        fflush(std::ptr::null_mut());
    }
}

#[cfg(debug_assertions)]
#[allow(clippy::too_many_arguments)]
fn run_fake(
    delay_ms: u64,
    ignore_cancel: bool,
    crash_after: Option<u64>,
    panic_after: Option<u64>,
    print_stdout: bool,
    can_force_language: bool,
    detect_language: &str,
    handled: &mut u64,
    job: &TranscribeJob,
    cancel: &CancelSignal,
) -> RunnerResponse {
    *handled += 1;
    if print_stdout {
        println!(
            "stray stdout noise before request #{} (id={})",
            *handled, job.id
        );
        let _ = io::stdout().flush();
        emit_fake_c_stdout(c"stray C stdout noise before fake request");
    }
    if panic_after.is_some_and(|n| *handled > n) {
        panic!(
            "fake runner: deliberate panic on request #{} (id={})",
            *handled, job.id
        );
    }
    if crash_after.is_some_and(|n| *handled >= n) {
        eprintln!(
            "fake runner: deliberate crash on request #{} (id={})",
            *handled, job.id
        );
        let _ = io::stderr().flush();
        std::process::abort();
    }
    if ignore_cancel {
        std::thread::sleep(Duration::from_millis(delay_ms));
    } else if cancel.sleep_cancellable(Duration::from_millis(delay_ms)) {
        return RunnerResponse::Err {
            id: job.id,
            error: RunnerError {
                kind: RunnerErrorKind::Cancelled,
                message: "cancelled".into(),
            },
        };
    }
    let duration_s = job.pcm.len() as f32 / SAMPLE_RATE;
    let text = format!("fake: {} samples", job.pcm.len());
    let hint = job
        .language
        .as_deref()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.eq_ignore_ascii_case("auto"));
    let detected = (!detect_language.is_empty()).then_some(detect_language);
    let language = if can_force_language {
        hint.or(detected).unwrap_or("").to_string()
    } else {
        detected.unwrap_or("").to_string()
    };
    RunnerResponse::Ok {
        id: job.id,
        output: TranscribeOk {
            segments: vec![TranscriptionSegment {
                start: 0.0,
                end: duration_s,
                text: text.clone(),
            }],
            text,
            language,
            duration_s,
            timings: RunnerTimings {
                mel_ms: 0.0,
                encode_ms: delay_ms as f64,
                decode_ms: 0.0,
                run_ms: Some(delay_ms as f64),
            },
        },
    }
}

/// Whether `arch` enforces a caller-supplied language code in its decoder.
/// Multilingual Whisper forces the requested `<|lang|>` token; English-only
/// `.en` Whisper and Parakeet TDT do not.
fn supports_forced_language(
    arch: &str,
    languages: &[String],
    supports_language_detect: bool,
) -> bool {
    languages.len() > 1 && arch == "whisper" && supports_language_detect
}

fn resolve_output_language(
    detected: Option<&str>,
    can_force_language: bool,
    hint: Option<&str>,
    single_language: Option<&str>,
) -> String {
    if let Some(lang) = detected.filter(|l| !l.is_empty()) {
        return lang.to_string();
    }
    if can_force_language && let Some(lang) = hint {
        return lang.to_string();
    }
    if let Some(lang) = single_language {
        return lang.to_string();
    }
    String::new()
}

fn map_transcribe_error(err: TranscribeError) -> RunnerError {
    let kind = match &err {
        TranscribeError::Aborted { .. } => RunnerErrorKind::Cancelled,
        TranscribeError::InvalidArgument(_)
        | TranscribeError::Unsupported(_)
        | TranscribeError::NotImplemented(_)
        | TranscribeError::InputTooLong(_)
        | TranscribeError::InputTooShort(_)
        | TranscribeError::Nul(_) => RunnerErrorKind::InvalidInput,
        _ => RunnerErrorKind::Inference,
    };
    RunnerError {
        kind,
        message: err.to_string(),
    }
}

/// Convert `transcribe.cpp` alignment output into `TranscriptionSegment`s (D4):
/// 1. If the model produced timed segments, map them directly.
/// 2. Else if it produced token timestamps, group tokens into sentence segments.
/// 3. Else return one segment covering the full clip (when text is non-empty).
fn build_segments(transcript: &Transcript, duration_s: f32) -> Vec<TranscriptionSegment> {
    // Whisper can align the final words to its padded inference window.
    // Keep every caption inside the unpadded input, including token fallback.
    let mut segments = alignment(transcript, duration_s);
    for segment in &mut segments {
        segment.start = segment.start.clamp(0.0, duration_s);
        segment.end = segment.end.clamp(segment.start, duration_s);
    }
    segments
}

fn alignment(transcript: &Transcript, duration_s: f32) -> Vec<TranscriptionSegment> {
    let has_timed_segments = transcript
        .segments
        .iter()
        .any(|s| s.t1_ms > s.t0_ms || s.t1_ms > 0);
    if !transcript.segments.is_empty() && has_timed_segments {
        let mapped: Vec<TranscriptionSegment> = transcript
            .segments
            .iter()
            .filter_map(|s| {
                let text = s.text.trim();
                (!text.is_empty()).then(|| TranscriptionSegment {
                    start: s.t0_ms.max(0) as f32 / 1000.0,
                    end: s.t1_ms.max(0) as f32 / 1000.0,
                    text: text.to_string(),
                })
            })
            .collect();
        if !mapped.is_empty() {
            return mapped;
        }
    }

    if !transcript.tokens.is_empty() {
        let grouped = group_tokens_into_segments(
            transcript
                .tokens
                .iter()
                .map(|t| (t.t0_ms, t.t1_ms, t.text.as_str())),
        );
        if !grouped.is_empty() {
            return grouped;
        }
    }

    let text = transcript.text.trim();
    if text.is_empty() {
        Vec::new()
    } else {
        vec![TranscriptionSegment {
            start: 0.0,
            end: duration_s,
            text: text.to_string(),
        }]
    }
}

fn group_tokens_into_segments<'a>(
    tokens: impl IntoIterator<Item = (i64, i64, &'a str)>,
) -> Vec<TranscriptionSegment> {
    let mut out = Vec::new();
    let mut cur_start: Option<i64> = None;
    let mut cur_end: i64 = 0;
    let mut cur_text = String::new();

    for (t0_ms, t1_ms, piece) in tokens {
        if piece.is_empty() {
            continue;
        }
        if cur_start.is_none() {
            cur_start = Some(t0_ms);
        }
        cur_end = t1_ms.max(cur_end);
        cur_text.push_str(piece);

        let trimmed = cur_text.trim_end();
        if trimmed.ends_with(['.', '!', '?']) {
            let text = trimmed.trim().to_string();
            if !text.is_empty() {
                out.push(TranscriptionSegment {
                    start: cur_start.unwrap_or(0).max(0) as f32 / 1000.0,
                    end: cur_end.max(0) as f32 / 1000.0,
                    text,
                });
            }
            cur_start = None;
            cur_end = 0;
            cur_text.clear();
        }
    }

    let rem = cur_text.trim();
    if !rem.is_empty() {
        out.push(TranscriptionSegment {
            start: cur_start.unwrap_or(0).max(0) as f32 / 1000.0,
            end: cur_end.max(0) as f32 / 1000.0,
            text: rem.to_string(),
        });
    }
    out
}

/// Minimum free VRAM required before placing weights on a GPU (1.2x file size, D5).
fn required_vram_bytes(model_size_bytes: u64) -> u64 {
    model_size_bytes.saturating_mul(6).div_ceil(5)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RequestedBackend {
    Cpu,
    Vulkan {
        device_index: Option<usize>,
        via_env: bool,
    },
}

/// Plain metadata view over `transcribe_cpp::Device` so hardware/software
/// selection rules are unit-testable without native FFI handles.
#[derive(Debug, Clone, Copy)]
struct DeviceMeta<'a> {
    name: &'a str,
    description: &'a str,
    kind: &'a str,
    device_type: DeviceType,
    memory_free: u64,
}

impl<'a> From<&'a Device> for DeviceMeta<'a> {
    fn from(d: &'a Device) -> Self {
        Self {
            name: &d.name,
            description: &d.description,
            kind: &d.kind,
            device_type: d.device_type,
            memory_free: d.memory_free,
        }
    }
}

enum SelectedBackend {
    Cpu {
        opts: ModelOptions,
    },
    Vulkan {
        opts: ModelOptions,
        device: Device,
        device_index: usize,
        free_before: u64,
    },
}

impl SelectedBackend {
    fn model_options(&self) -> &ModelOptions {
        match self {
            SelectedBackend::Cpu { opts } | SelectedBackend::Vulkan { opts, .. } => opts,
        }
    }
}

/// Parse `MELSTRIDE_VULKAN_DEVICE` into an optional 0-based Vulkan device index.
/// Unset or empty disables opt-in Vulkan (preserving CPU default). Any other
/// value must be a base-10 non-negative integer (e.g. `0`).
fn parse_vulkan_device_env(raw: Option<&OsStr>) -> Result<Option<usize>, String> {
    let Some(raw) = raw else {
        return Ok(None);
    };
    if raw.is_empty() {
        return Ok(None);
    }
    let Some(s) = raw.to_str() else {
        return Err(format!(
            "invalid {VULKAN_DEVICE_ENV}: value is not valid UTF-8 \
             (expected a non-negative integer Vulkan device index, e.g. 0)"
        ));
    };
    if !s.bytes().all(|b| b.is_ascii_digit()) {
        return Err(format!(
            "invalid {VULKAN_DEVICE_ENV}='{s}': expected a non-negative integer Vulkan device index (e.g. 0)"
        ));
    }
    let idx = s.parse::<usize>().map_err(|_| {
        format!("invalid {VULKAN_DEVICE_ENV}='{s}': Vulkan device index is out of range")
    })?;
    Ok(Some(idx))
}

/// Resolve the effective backend request from CLI `--backend` and
/// `MELSTRIDE_VULKAN_DEVICE`.
///
/// CPU stays the default (even in Vulkan builds) unless Vulkan is explicitly
/// requested via `MELSTRIDE_VULKAN_DEVICE=<N>` or `--backend vulkan`.
/// Explicit `--backend cpu` always selects CPU.
fn resolve_backend_request(
    backend: BackendArg,
    vulkan_device_env: Option<&OsStr>,
) -> Result<RequestedBackend, String> {
    match backend {
        BackendArg::Cpu => Ok(RequestedBackend::Cpu),
        BackendArg::Auto => match parse_vulkan_device_env(vulkan_device_env)? {
            Some(idx) => Ok(RequestedBackend::Vulkan {
                device_index: Some(idx),
                via_env: true,
            }),
            None => Ok(RequestedBackend::Cpu),
        },
        BackendArg::Vulkan => {
            let device_index = parse_vulkan_device_env(vulkan_device_env)?;
            Ok(RequestedBackend::Vulkan {
                device_index,
                via_env: device_index.is_some(),
            })
        }
    }
}

fn has_ascii_word(haystack_lower: &str, word: &str) -> bool {
    haystack_lower
        .split(|c: char| !c.is_ascii_alphanumeric())
        .any(|tok| tok == word)
}

/// Returns `Some(reason)` if a Vulkan device is a CPU/software/virtual renderer
/// rather than actual GPU hardware.
fn software_vulkan_reason(meta: DeviceMeta<'_>) -> Option<&'static str> {
    if !meta.kind.eq_ignore_ascii_case("vulkan") {
        return Some("device is not a Vulkan backend device");
    }
    match meta.device_type {
        DeviceType::Gpu | DeviceType::Igpu => {}
        DeviceType::Cpu => return Some("Vulkan device reports CPU device type"),
        DeviceType::Accel => return Some("Vulkan device reports host accelerator type, not GPU"),
        DeviceType::Unknown => return Some("Vulkan device reports unknown device type"),
    }
    let combined = format!("{} {}", meta.name, meta.description).to_ascii_lowercase();
    const SOFTWARE_SUBSTRINGS: &[(&str, &str)] = &[
        ("llvmpipe", "software renderer (llvmpipe)"),
        ("lavapipe", "software renderer (lavapipe)"),
        ("swiftshader", "software renderer (SwiftShader)"),
        ("softpipe", "software renderer (softpipe)"),
        (
            "microsoft basic render",
            "software renderer (Microsoft Basic Render Driver)",
        ),
        ("software", "software renderer"),
        ("paravirtual", "paravirtualized renderer"),
        ("virtio", "virtualized renderer (virtio)"),
        ("svga3d", "virtualized renderer (SVGA3D)"),
        ("emulated", "emulated renderer"),
    ];
    for &(needle, reason) in SOFTWARE_SUBSTRINGS {
        if combined.contains(needle) {
            return Some(reason);
        }
    }
    if has_ascii_word(&combined, "cpu") {
        return Some("CPU-based Vulkan renderer");
    }
    if has_ascii_word(&combined, "warp") {
        return Some("software renderer (WARP)");
    }
    None
}

fn device_display_label(meta: DeviceMeta<'_>) -> &str {
    if !meta.description.is_empty() {
        meta.description
    } else if !meta.name.is_empty() {
        meta.name
    } else {
        "unknown"
    }
}

fn device_type_str(dt: DeviceType) -> &'static str {
    match dt {
        DeviceType::Gpu => "gpu",
        DeviceType::Igpu => "igpu",
        DeviceType::Cpu => "cpu",
        DeviceType::Accel => "accel",
        DeviceType::Unknown => "unknown",
    }
}

fn format_vulkan_device_list(vk_devs: &[(usize, DeviceMeta<'_>)]) -> String {
    vk_devs
        .iter()
        .enumerate()
        .map(|(vk_idx, (_, d))| {
            let suffix = software_vulkan_reason(*d)
                .map(|r| format!(" [rejected: {r}]"))
                .unwrap_or_default();
            format!(
                "{vk_idx}: {} ({}, {} MB free){suffix}",
                d.name,
                device_display_label(*d),
                d.memory_free / (1024 * 1024)
            )
        })
        .collect::<Vec<_>>()
        .join("; ")
}

/// Select a hardware Vulkan device from `all_devices`.
///
/// Returns `Ok((all_devices_index, vulkan_device_index))` or a clear,
/// fail-closed error (never falling back to CPU or software Vulkan).
fn select_vulkan_device_index(
    all_devices: &[DeviceMeta<'_>],
    vulkan_compiled: bool,
    vulkan_available: bool,
    requested_index: Option<usize>,
    via_env: bool,
    model_size_bytes: u64,
) -> Result<(usize, usize), String> {
    let request_desc = match (requested_index, via_env) {
        (Some(idx), true) => format!("Vulkan device {idx} requested via {VULKAN_DEVICE_ENV}={idx}"),
        (Some(idx), false) => format!("Vulkan device {idx} requested"),
        (None, _) => "Vulkan backend requested".to_string(),
    };

    if !vulkan_compiled {
        return Err(format!(
            "{request_desc}, but this runner was built without Vulkan support \
             (rebuild melstride-runner-transcribe with --features vulkan); refusing CPU fallback"
        ));
    }

    let vk_devs: Vec<(usize, DeviceMeta<'_>)> = all_devices
        .iter()
        .copied()
        .enumerate()
        .filter(|(_, d)| d.kind.eq_ignore_ascii_case("vulkan"))
        .collect();

    if !vulkan_available || vk_devs.is_empty() {
        return Err(format!(
            "{request_desc}, but no hardware Vulkan device is available \
             (Vulkan driver/hardware missing or only software/CPU Vulkan renderers present); \
             refusing CPU fallback"
        ));
    }

    let needed = required_vram_bytes(model_size_bytes);
    let need_mb = needed.div_ceil(1024 * 1024);

    if let Some(vk_idx) = requested_index {
        let Some(&(all_idx, dev)) = vk_devs.get(vk_idx) else {
            return Err(format!(
                "{request_desc}, but index {vk_idx} is out of range (found {} Vulkan device(s): [{}]); \
                 refusing CPU fallback",
                vk_devs.len(),
                format_vulkan_device_list(&vk_devs)
            ));
        };
        if let Some(reason) = software_vulkan_reason(dev) {
            return Err(format!(
                "{request_desc}, but Vulkan device {vk_idx} ('{}') is not hardware Vulkan ({reason}); \
                 refusing software/CPU fallback",
                device_display_label(dev)
            ));
        }
        if dev.memory_free < needed {
            let free_mb = dev.memory_free / (1024 * 1024);
            return Err(format!(
                "{request_desc}, but Vulkan device {vk_idx} ('{}') has insufficient free VRAM \
                 ({free_mb} MB available, need at least {need_mb} MB for 1.2x model size); \
                 refusing CPU fallback",
                device_display_label(dev)
            ));
        }
        return Ok((all_idx, vk_idx));
    }

    // `--backend vulkan` without explicit `MELSTRIDE_VULKAN_DEVICE`: select
    // the hardware Vulkan device with the most free VRAM that fits, failing
    // clearly if only software renderers exist or none have enough VRAM.
    let hw_vk_devs: Vec<(usize, usize, DeviceMeta<'_>)> = vk_devs
        .iter()
        .enumerate()
        .filter_map(|(vk_idx, &(all_idx, dev))| {
            software_vulkan_reason(dev)
                .is_none()
                .then_some((all_idx, vk_idx, dev))
        })
        .collect();

    if hw_vk_devs.is_empty() {
        return Err(format!(
            "{request_desc}, but only software/non-hardware Vulkan device(s) were found: [{}]; \
             refusing software/CPU fallback",
            format_vulkan_device_list(&vk_devs)
        ));
    }

    if let Some((all_idx, vk_idx, _)) = hw_vk_devs
        .iter()
        .copied()
        .filter(|(_, _, d)| d.memory_free >= needed)
        .max_by_key(|(_, _, d)| d.memory_free)
    {
        return Ok((all_idx, vk_idx));
    }

    let max_free_mb = hw_vk_devs
        .iter()
        .map(|(_, _, d)| d.memory_free)
        .max()
        .unwrap_or(0)
        / (1024 * 1024);
    Err(format!(
        "{request_desc}, but no hardware Vulkan device has enough free VRAM \
         (max {max_free_mb} MB available, need at least {need_mb} MB for 1.2x model size); \
         refusing CPU fallback"
    ))
}

/// Parse a ggml/transcribe.cpp Vulkan backend or device name:
/// - `"vulkan"` (case-insensitive) -> `Ok(None)`
/// - `"Vulkan<N>"` (case-insensitive, canonical base-10 non-negative integer) -> `Ok(Some(N))`
/// - anything else (CPU, Metal, CUDA, leading zeros like `"Vulkan00"`, signs,
///   whitespace, trailing garbage, overflow) -> `Err(())`.
fn parse_vulkan_backend_index(raw: &str) -> Result<Option<usize>, ()> {
    let bytes = raw.as_bytes();
    const PREFIX: &[u8] = b"vulkan";
    if bytes.len() < PREFIX.len() || !bytes[..PREFIX.len()].eq_ignore_ascii_case(PREFIX) {
        return Err(());
    }
    let suffix = &raw[PREFIX.len()..];
    if suffix.is_empty() {
        return Ok(None);
    }
    if !suffix.bytes().all(|b| b.is_ascii_digit()) {
        return Err(());
    }
    if suffix.len() > 1 && suffix.starts_with('0') {
        return Err(());
    }
    suffix.parse::<usize>().map(Some).map_err(|_| ())
}

/// Normalize `transcribe.cpp`'s primary backend string to the canonical backend
/// identifier used in `ReadyOk` and `runner: backend_selected` (e.g. `"Vulkan0"` -> `"vulkan"`).
fn canonical_backend_name(raw_backend: &str) -> String {
    if parse_vulkan_backend_index(raw_backend).is_ok() {
        "vulkan".to_string()
    } else {
        raw_backend.to_ascii_lowercase()
    }
}

fn verify_loaded_vulkan_model(
    actual_backend: &str,
    loaded_device: Option<DeviceMeta<'_>>,
    expected_device_matches: bool,
    requested_vk_idx: usize,
) -> Result<(), String> {
    match parse_vulkan_backend_index(actual_backend) {
        Ok(Some(idx)) if idx != requested_vk_idx => {
            return Err(format!(
                "Vulkan device {requested_vk_idx} was requested, but transcribe.cpp loaded the \
                 model on backend '{actual_backend}' (Vulkan device {idx}); refusing wrong-device \
                 fallback"
            ));
        }
        Ok(Some(_) | None) => {}
        Err(()) => {
            return Err(format!(
                "Vulkan device {requested_vk_idx} was requested, but transcribe.cpp loaded the \
                 model on backend '{actual_backend}' instead of Vulkan; refusing CPU/non-Vulkan \
                 fallback"
            ));
        }
    }
    let Some(dev) = loaded_device else {
        return Err(format!(
            "Vulkan device {requested_vk_idx} was requested, but transcribe.cpp reported no resolved \
             compute device; refusing unverified fallback"
        ));
    };
    if let Some(reason) = software_vulkan_reason(dev) {
        return Err(format!(
            "Vulkan device {requested_vk_idx} was requested, but transcribe.cpp bound non-hardware \
             device '{}' ({reason}); refusing software/CPU fallback",
            device_display_label(dev)
        ));
    }
    match parse_vulkan_backend_index(dev.name) {
        Ok(Some(idx)) if idx == requested_vk_idx => {}
        _ => {
            return Err(format!(
                "Vulkan device {requested_vk_idx} was requested, but transcribe.cpp bound device \
                 '{}' ('{}') instead of Vulkan{requested_vk_idx}; refusing wrong-device fallback",
                dev.name,
                device_display_label(dev)
            ));
        }
    }
    if !expected_device_matches {
        return Err(format!(
            "Vulkan device {requested_vk_idx} was requested, but transcribe.cpp bound a different \
             device ('{}'); refusing fallback",
            device_display_label(dev)
        ));
    }
    Ok(())
}

fn format_backend_selected_marker(
    backend: &str,
    device_index: Option<usize>,
    device_name: &str,
    device: &str,
    device_type: &str,
    hardware_gpu: bool,
    vram_mb: u64,
) -> String {
    let payload = serde_json::json!({
        "backend": backend,
        "device_index": device_index,
        "device_name": device_name,
        "device": device,
        "device_type": device_type,
        "hardware_gpu": hardware_gpu,
        "vram_mb": vram_mb,
    });
    format!("{BACKEND_SELECTED_PREFIX}{payload}")
}

fn emit_backend_selected_marker(
    backend: &str,
    device_index: Option<usize>,
    device_name: &str,
    device: &str,
    device_type: &str,
    hardware_gpu: bool,
    vram_mb: u64,
) {
    let line = format_backend_selected_marker(
        backend,
        device_index,
        device_name,
        device,
        device_type,
        hardware_gpu,
        vram_mb,
    );
    eprintln!("{line}");
    let _ = io::stderr().flush();
}

/// Initialize the allowed `transcribe.cpp` backend mask and build `ModelOptions`.
///
/// Default CPU runs lock `transcribe.cpp` to `BackendMask::CPU` so Vulkan
/// drivers are never loaded unless explicitly requested. Explicit Vulkan runs
/// require actual hardware Vulkan and never fall back to CPU.
fn select_backend(
    requested: RequestedBackend,
    model_size_bytes: u64,
) -> Result<SelectedBackend, String> {
    match requested {
        RequestedBackend::Cpu => {
            init_backends_with(None::<&Path>, BackendMask::CPU)
                .map_err(|e| format!("failed to initialize CPU backend: {e}"))?;
            Ok(SelectedBackend::Cpu {
                opts: ModelOptions {
                    backend: Backend::Cpu,
                    ..Default::default()
                },
            })
        }
        RequestedBackend::Vulkan {
            device_index,
            via_env,
        } => {
            if !cfg!(feature = "vulkan") {
                select_vulkan_device_index(
                    &[],
                    false,
                    false,
                    device_index,
                    via_env,
                    model_size_bytes,
                )?;
                unreachable!("select_vulkan_device_index always errors when vulkan_compiled=false");
            }
            init_backends_with(None::<&Path>, BackendMask::for_backend(Backend::Vulkan)).map_err(
                |e| {
                    format!(
                        "failed to initialize Vulkan backend: {e}; refusing CPU fallback \
                         (check Vulkan GPU drivers or unset {VULKAN_DEVICE_ENV} to use CPU)"
                    )
                },
            )?;
            let devs = devices();
            let metas: Vec<DeviceMeta<'_>> = devs.iter().map(DeviceMeta::from).collect();
            let (all_idx, vk_idx) = select_vulkan_device_index(
                &metas,
                true,
                backend_available(Backend::Vulkan),
                device_index,
                via_env,
                model_size_bytes,
            )?;
            let selected_dev = devs[all_idx].clone();
            let free_before = selected_dev.memory_free;
            Ok(SelectedBackend::Vulkan {
                opts: ModelOptions {
                    backend: Backend::Vulkan,
                    device: Some(selected_dev.clone()),
                    ..Default::default()
                },
                device: selected_dev,
                device_index: vk_idx,
                free_before,
            })
        }
    }
}

/// Measure current resident set size in MiB via `/proc/self/statm` on Linux.
fn read_rss_mb() -> u64 {
    #[cfg(target_os = "linux")]
    {
        let Ok(statm) = std::fs::read_to_string("/proc/self/statm") else {
            return 0;
        };
        let Some(rss_pages) = statm
            .split_whitespace()
            .nth(1)
            .and_then(|s| s.parse::<u64>().ok())
        else {
            return 0;
        };
        // SAFETY: `sysconf(_SC_PAGESIZE)` is a thread-safe POSIX query.
        let page_size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        let page_bytes = u64::try_from(page_size).unwrap_or(4096);
        rss_pages.saturating_mul(page_bytes) / (1024 * 1024)
    }
    #[cfg(not(target_os = "linux"))]
    {
        0
    }
}

fn load_real_engine(
    model_path: &Path,
    args: &Args,
    cancel: &CancelSignal,
) -> Result<(Engine, ReadyOk), String> {
    let requested =
        resolve_backend_request(args.backend, std::env::var_os(VULKAN_DEVICE_ENV).as_deref())?;
    let meta = std::fs::metadata(model_path)
        .map_err(|e| format!("cannot read model {}: {e}", model_path.display()))?;
    let selected = select_backend(requested, meta.len())?;

    let load_start = Instant::now();
    let model = Model::load_with(model_path, selected.model_options())
        .map_err(|e| format!("failed to load model {}: {e}", model_path.display()))?;
    if let SelectedBackend::Vulkan {
        device: expected_dev,
        device_index,
        ..
    } = &selected
    {
        let actual_backend = model.backend();
        let loaded_dev = model.device().ok();
        let matches_expected = loaded_dev.as_ref().is_some_and(|d| d == expected_dev);
        verify_loaded_vulkan_model(
            &actual_backend,
            loaded_dev.as_ref().map(DeviceMeta::from),
            matches_expected,
            *device_index,
        )?;
    }

    let n_threads = i32::try_from(args.threads).unwrap_or(0);
    let mut session = model
        .session_with(&SessionOptions {
            n_threads,
            ..Default::default()
        })
        .map_err(|e| format!("failed to open transcription session: {e}"))?;
    let load_ms = load_start.elapsed().as_secs_f64() * 1000.0;

    session.set_cancel_token(&cancel.token);

    // Warm-up on 1 s of silence so lazy graph allocation and shader
    // compilation are paid at startup rather than on the first request (rule 3).
    let warmup_start = Instant::now();
    let silence = vec![0.0f32; SAMPLE_RATE as usize];
    session
        .run(&silence, &RunOptions::default())
        .map_err(|e| format!("warm-up inference failed: {e}"))?;
    let warmup_ms = warmup_start.elapsed().as_secs_f64() * 1000.0;

    let caps = model
        .capabilities()
        .map_err(|e| format!("failed to read model capabilities: {e}"))?;
    let arch = model.arch();
    let variant_raw = model.variant();
    let variant = if variant_raw.is_empty() {
        arch.clone()
    } else if variant_raw.starts_with(&arch) {
        variant_raw
    } else {
        format!("{arch}-{variant_raw}")
    };

    let raw_backend = model.backend();
    let device_info = model.device().ok();
    if let SelectedBackend::Vulkan {
        device: expected_dev,
        device_index,
        ..
    } = &selected
    {
        let matches_expected = device_info.as_ref().is_some_and(|d| d == expected_dev);
        verify_loaded_vulkan_model(
            &raw_backend,
            device_info.as_ref().map(DeviceMeta::from),
            matches_expected,
            *device_index,
        )?;
    }
    let backend = canonical_backend_name(&raw_backend);

    let device_name = device_info
        .as_ref()
        .map(|d| d.name.clone())
        .filter(|n| !n.is_empty())
        .unwrap_or_else(|| backend.clone());
    let device = device_info
        .as_ref()
        .map(|d| device_display_label(DeviceMeta::from(d)).to_string())
        .unwrap_or_else(|| backend.clone());
    let device_type = device_info
        .as_ref()
        .map(|d| device_type_str(d.device_type))
        .unwrap_or(if backend == "cpu" { "cpu" } else { "unknown" });

    let (device_index, hardware_gpu, vram_mb) = match (&selected, device_info.as_ref()) {
        (
            SelectedBackend::Vulkan {
                device_index,
                free_before,
                ..
            },
            Some(dev),
        ) => (
            Some(*device_index),
            true,
            free_before.saturating_sub(dev.memory_free) / (1024 * 1024),
        ),
        _ => (None, false, 0),
    };

    emit_backend_selected_marker(
        &backend,
        device_index,
        &device_name,
        &device,
        device_type,
        hardware_gpu,
        vram_mb,
    );

    let can_force_language =
        supports_forced_language(&arch, &caps.languages, caps.supports_language_detect);
    let supports_streaming = caps.supports_streaming;
    let single_language = (caps.languages.len() == 1).then(|| caps.languages[0].clone());

    let effective_threads = if args.threads > 0 {
        args.threads
    } else {
        std::thread::available_parallelism()
            .map(|n| n.get() as u32)
            .unwrap_or(4)
    };

    let ready = ReadyOk {
        protocol: PROTOCOL_VERSION,
        variant,
        backend,
        device,
        threads: effective_threads,
        languages: caps.languages,
        can_force_language,
        supports_streaming,
        load_ms,
        warmup_ms,
        rss_mb: read_rss_mb(),
        vram_mb,
    };
    let engine = Engine::Real(TranscribeAdapter {
        _model: model,
        session,
        can_force_language,
        supports_streaming,
        single_language,
    });
    Ok((engine, ready))
}

fn init_engine(args: &Args, cancel: &CancelSignal) -> Result<(Engine, ReadyOk), String> {
    #[cfg(debug_assertions)]
    if args.fake {
        if args.fake_print_stdout {
            println!("stray stdout noise during fake startup");
            let _ = io::stdout().flush();
            emit_fake_c_stdout(c"stray C stdout noise during fake startup");
        }
        let requested =
            resolve_backend_request(args.backend, std::env::var_os(VULKAN_DEVICE_ENV).as_deref())?;
        let (backend, device_index, device_name, device, device_type) = match requested {
            RequestedBackend::Cpu => (
                "cpu",
                None,
                "fake-device".to_string(),
                "fake-device".to_string(),
                "cpu",
            ),
            RequestedBackend::Vulkan { device_index, .. } => {
                let (name, label) = match device_index {
                    Some(idx) => (format!("fake-vulkan{idx}"), format!("fake-vulkan:{idx}")),
                    None => ("fake-vulkan".to_string(), "fake-device".to_string()),
                };
                ("vulkan", device_index, name, label, "fake")
            }
        };
        emit_backend_selected_marker(
            backend,
            device_index,
            &device_name,
            &device,
            device_type,
            false,
            0,
        );
        let can_force_language = !args.fake_no_force_language;
        let supports_streaming = args.fake_streaming && !args.fake_legacy_ready;
        let detect_language = args
            .fake_detect_language
            .clone()
            .unwrap_or_else(|| "en".to_string());
        let ready = ReadyOk {
            protocol: args.fake_protocol,
            variant: "fake".into(),
            backend: backend.into(),
            device,
            threads: args.threads,
            languages: Vec::new(),
            can_force_language,
            supports_streaming,
            load_ms: 0.0,
            warmup_ms: 0.0,
            rss_mb: read_rss_mb(),
            vram_mb: 0,
        };
        let engine = Engine::Fake {
            delay_ms: args.fake_delay_ms,
            ignore_cancel: args.fake_ignore_cancel,
            crash_after: args.fake_crash_after,
            crash_mid_stream: args.fake_crash_mid_stream,
            garbage_after: args.fake_garbage_after,
            panic_after: args.fake_panic_after,
            print_stdout: args.fake_print_stdout,
            can_force_language,
            supports_streaming,
            silent_chunks: args.fake_stream_silent_chunks,
            stream_pad_bytes: args.fake_stream_pad_bytes,
            detect_language,
            handled: 0,
        };
        return Ok((engine, ready));
    }

    let model_path = args
        .model
        .as_deref()
        .ok_or_else(|| "missing required argument --model <path>".to_string())?;
    load_real_engine(model_path, args, cancel)
}

/// A write error on the frame pipe other than "parent closed" (`BrokenPipe`):
/// a frame may be half written, so nothing sent later can be trusted. Exit at
/// once; the parent sees EOF and reports `RunnerCrashed` right away instead of
/// waiting for a deadline and then killing us.
fn fail_fast(err: &FrameError) -> ! {
    eprintln!("runner: fatal frame pipe error: {err}; exiting");
    let _ = io::stderr().flush();
    std::process::exit(1);
}

fn is_broken_pipe(err: &FrameError) -> bool {
    matches!(err, FrameError::Io(e) if e.kind() == io::ErrorKind::BrokenPipe)
}

/// Write one response frame, never leaving the parent without a terminal frame.
///
/// - Written: returns `true`.
/// - Parent closed (`BrokenPipe`): returns `false`, nothing to tell.
/// - Frame cannot be built (`Oversize`, serialization): the framing layer
///   rejects it before any byte reaches the pipe, so the stream is still in
///   sync. Send the small `substitute` error frame instead and return `false`.
/// - Any other I/O error: [`fail_fast`].
fn send_guarded(
    stdout: &Mutex<BufWriter<FramePipe>>,
    send: impl FnOnce(&mut BufWriter<FramePipe>) -> Result<(), FrameError>,
    substitute: impl FnOnce(&mut BufWriter<FramePipe>, RunnerError) -> Result<(), FrameError>,
) -> bool {
    let mut out = stdout.lock().unwrap_or_else(|e| e.into_inner());
    match send(&mut out) {
        Ok(()) => true,
        Err(e) if is_broken_pipe(&e) => false,
        Err(e @ FrameError::Io(_)) => fail_fast(&e),
        Err(e) => {
            eprintln!("runner: response not sent: {e}");
            let error = RunnerError {
                kind: RunnerErrorKind::Inference,
                message: format!("response not sent: {e}"),
            };
            match substitute(&mut out, error) {
                Ok(()) => {}
                Err(e) if is_broken_pipe(&e) => {}
                Err(e) => fail_fast(&e),
            }
            false
        }
    }
}

fn send_response(stdout: &Mutex<BufWriter<FramePipe>>, resp: &RunnerResponse) {
    let id = resp.id();
    send_guarded(
        stdout,
        |out| write_json(out, resp),
        |out, error| write_json(out, &RunnerResponse::Err { id, error }),
    );
}

/// Write one streaming transcription response frame. Returns `true` only if
/// `resp` itself was sent. On `false` the stream is over for the parent: it was
/// closed, or `resp` was too large and a small terminal `Err` took its place.
/// Callers must abandon the stream either way.
fn send_stream_response(
    stdout: &Mutex<BufWriter<FramePipe>>,
    resp: &TranscribeStreamResponse,
) -> bool {
    let id = resp.id();
    send_guarded(
        stdout,
        |out| write_json(out, resp),
        |out, error| write_json(out, &TranscribeStreamResponse::Err { id, error }),
    )
}

#[cfg(debug_assertions)]
fn send_garbage_frame(stdout: &Mutex<BufWriter<FramePipe>>) {
    let mut out = stdout.lock().unwrap_or_else(|e| e.into_inner());
    // 5-byte header (len = 1, unknown kind = 0xFF) + 1-byte payload.
    let frame = [1u8, 0, 0, 0, 0xFF, 0x00];
    let _ = out.write_all(&frame);
    let _ = out.flush();
}

enum StreamAction {
    Chunk(StreamChunk),
    Abort(RunnerError),
}

fn finish_stream_state(shared: &(Mutex<QueueState>, Condvar), id: u64) -> Option<RunnerError> {
    let (lock, _) = shared;
    let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
    let reader_err = st.streams.remove(&id).and_then(|s| s.failed_by_reader);
    st.record_ended_stream(id);
    st.running_id = None;
    reader_err
}

fn run_stream_job(
    engine: &mut Engine,
    id: u64,
    language: Option<&str>,
    shared: &(Mutex<QueueState>, Condvar),
    cancel: &CancelSignal,
    stdout: &Mutex<BufWriter<FramePipe>>,
) {
    let mut active_stream = match engine.begin_stream(id, language) {
        Ok(stream) => stream,
        Err(error) => {
            let reader_err = finish_stream_state(shared, id);
            let error = reader_err.unwrap_or(error);
            let _ = send_stream_response(stdout, &TranscribeStreamResponse::Err { id, error });
            return;
        }
    };

    #[cfg(debug_assertions)]
    if active_stream.should_send_garbage() {
        drop(active_stream);
        let _ = finish_stream_state(shared, id);
        send_garbage_frame(stdout);
        return;
    }

    // Check if the stream was cancelled or rejected by the reader while
    // `begin_stream` was executing before emitting `Started`.
    let (lock, cvar) = shared;
    {
        let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
        let pre_abort = if st.closed {
            Some(cancelled_error())
        } else {
            match st.streams.get_mut(&id) {
                None => Some(cancelled_error()),
                Some(inbox) => inbox
                    .failed_by_reader
                    .take()
                    .or_else(|| inbox.cancelled.then(cancelled_error)),
            }
        };
        if let Some(error) = pre_abort {
            st.streams.remove(&id);
            st.record_ended_stream(id);
            st.running_id = None;
            drop(st);
            drop(active_stream);
            let _ = send_stream_response(stdout, &TranscribeStreamResponse::Err { id, error });
            return;
        }
    }

    if !send_stream_response(stdout, &TranscribeStreamResponse::Started { id }) {
        drop(active_stream);
        let _ = finish_stream_state(shared, id);
        return;
    }

    loop {
        let action = {
            let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                if st.closed {
                    break StreamAction::Abort(cancelled_error());
                }
                let Some(inbox) = st.streams.get_mut(&id) else {
                    break StreamAction::Abort(cancelled_error());
                };
                if let Some(err) = inbox.failed_by_reader.take() {
                    break StreamAction::Abort(err);
                }
                if inbox.cancelled {
                    break StreamAction::Abort(cancelled_error());
                }
                if let Some(chunk) = inbox.chunks.pop_front() {
                    break StreamAction::Chunk(chunk);
                }
                st = cvar.wait(st).unwrap_or_else(|e| e.into_inner());
            }
        };

        match action {
            StreamAction::Abort(error) => {
                // Dropping `active_stream` runs `transcribe_stream_reset` and
                // returns the session to IDLE before clearing `running_id`.
                drop(active_stream);
                let reader_err = finish_stream_state(shared, id);
                let error = reader_err.unwrap_or(error);
                let _ = send_stream_response(stdout, &TranscribeStreamResponse::Err { id, error });
                return;
            }
            StreamAction::Chunk(StreamChunk::Pcm(pcm)) => match active_stream.feed(&pcm, cancel) {
                Ok(update) => {
                    // `false` = parent closed, or the update was too large and a
                    // terminal `Err` was already sent in its place: end the stream.
                    if !cancel.is_cancelled()
                        && !send_stream_response(
                            stdout,
                            &TranscribeStreamResponse::Update { id, update },
                        )
                    {
                        drop(active_stream);
                        let _ = finish_stream_state(shared, id);
                        return;
                    }
                }
                Err(error) => {
                    drop(active_stream);
                    let reader_err = finish_stream_state(shared, id);
                    let error = if error.kind == RunnerErrorKind::Cancelled {
                        reader_err.unwrap_or(error)
                    } else {
                        error
                    };
                    let _ =
                        send_stream_response(stdout, &TranscribeStreamResponse::Err { id, error });
                    return;
                }
            },
            StreamAction::Chunk(StreamChunk::Finalize) => {
                let result = active_stream.finalize(cancel);
                drop(active_stream);
                let reader_err = finish_stream_state(shared, id);
                let resp = match result {
                    Ok(output) => {
                        if let Some(err) = reader_err {
                            TranscribeStreamResponse::Err { id, error: err }
                        } else {
                            TranscribeStreamResponse::Done { id, output }
                        }
                    }
                    Err(error) => {
                        let error = if error.kind == RunnerErrorKind::Cancelled {
                            reader_err.unwrap_or(error)
                        } else {
                            error
                        };
                        TranscribeStreamResponse::Err { id, error }
                    }
                };
                let _ = send_stream_response(stdout, &resp);
                return;
            }
        }
    }
}

fn run_compute_loop(
    mut engine: Engine,
    shared: Arc<(Mutex<QueueState>, Condvar)>,
    cancel: CancelSignal,
    stdout: Arc<Mutex<BufWriter<FramePipe>>>,
) {
    let (lock, cvar) = &*shared;
    loop {
        let job = {
            let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                if let Some(job) = st.queue.pop_front() {
                    // Reset cancellation while holding the queue lock so a
                    // concurrent `cancel` for this id cannot be lost, and a
                    // late `cancel` for the previous id cannot affect this one.
                    st.running_id = Some(job.id());
                    cancel.reset();
                    break job;
                }
                if st.closed {
                    return;
                }
                st = cvar.wait(st).unwrap_or_else(|e| e.into_inner());
            }
        };

        match job {
            QueuedJob::Transcribe(job) => {
                let resp = engine.run(&job, &cancel);
                {
                    let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
                    st.running_id = None;
                }
                #[cfg(debug_assertions)]
                if engine.should_send_garbage() {
                    send_garbage_frame(&stdout);
                    continue;
                }
                send_response(&stdout, &resp);
            }
            QueuedJob::Stream { id, language } => {
                run_stream_job(
                    &mut engine,
                    id,
                    language.as_deref(),
                    &shared,
                    &cancel,
                    &stdout,
                );
            }
        }
    }
}

fn main() -> ExitCode {
    let frame_pipe = match claim_frame_pipe() {
        Ok(pipe) => pipe,
        Err(e) => {
            eprintln!("runner: failed to isolate stdout frame pipe: {e}");
            return ExitCode::from(1);
        }
    };
    // With workspace panic=unwind, a panic on the compute thread would leave
    // the reader thread alive queueing work nobody runs. Print via the default
    // panic hook to stderr and terminate the runner immediately instead.
    let default_hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        default_hook(info);
        let _ = io::stderr().flush();
        std::process::exit(101);
    }));
    let args = Args::parse();
    let stdout = Arc::new(Mutex::new(BufWriter::new(frame_pipe)));
    let cancel = CancelSignal::new();

    let (engine, ready) = match init_engine(&args, &cancel) {
        Ok(pair) => pair,
        Err(error) => {
            eprintln!("runner: startup failed: {error}");
            let mut out = stdout.lock().unwrap_or_else(|e| e.into_inner());
            let _ = write_json(&mut *out, &ReadyMessage::Err { error });
            return ExitCode::from(1);
        }
    };

    {
        let mut out = stdout.lock().unwrap_or_else(|e| e.into_inner());
        #[cfg(debug_assertions)]
        let legacy_ready = args.fake && args.fake_legacy_ready;
        #[cfg(not(debug_assertions))]
        let legacy_ready = false;

        let write_res = if legacy_ready {
            let mut val =
                serde_json::to_value(ReadyMessage::Ok(ready)).expect("serialize ReadyMessage::Ok");
            if let Some(obj) = val.as_object_mut() {
                obj.remove("supports_streaming");
            }
            write_json(&mut *out, &val)
        } else {
            write_json(&mut *out, &ReadyMessage::Ok(ready))
        };
        if let Err(e) = write_res {
            eprintln!("runner: failed to write ready message: {e}");
            return ExitCode::from(1);
        }
    }

    #[cfg(debug_assertions)]
    if args.fake && args.fake_stop_reading {
        loop {
            std::thread::sleep(Duration::from_secs(60));
        }
    }

    let shared = Arc::new((
        Mutex::new(QueueState {
            queue: VecDeque::new(),
            streams: HashMap::new(),
            ended_streams: VecDeque::new(),
            running_id: None,
            closed: false,
        }),
        Condvar::new(),
    ));

    let compute_handle = {
        let shared = Arc::clone(&shared);
        let cancel = cancel.clone();
        let stdout = Arc::clone(&stdout);
        std::thread::Builder::new()
            .name("runner-compute".into())
            .spawn(move || run_compute_loop(engine, shared, cancel, stdout))
    };

    let compute_handle = match compute_handle {
        Ok(h) => h,
        Err(e) => {
            eprintln!("runner: failed to spawn compute thread: {e}");
            return ExitCode::from(1);
        }
    };

    // 64 KiB matches Linux's default pipe buffer, reducing read syscalls on PCM frames.
    let mut stdin = BufReader::with_capacity(64 * 1024, io::stdin());
    let mut exit_code = ExitCode::SUCCESS;

    loop {
        match read_frame(&mut stdin) {
            Ok(None) => break, // Clean EOF: parent asked us to exit.
            Ok(Some((FrameKind::Json, payload))) => {
                let req: RunnerRequest = match serde_json::from_slice(&payload) {
                    Ok(r) => r,
                    Err(e) => {
                        eprintln!("runner: protocol error (invalid JSON request): {e}");
                        exit_code = ExitCode::from(1);
                        break;
                    }
                };
                match req {
                    RunnerRequest::Transcribe { id, language } => {
                        // A transcribe JSON frame must be followed immediately by its PCM frame.
                        let pcm = match read_pcm_frame(&mut stdin) {
                            Ok(Some((FrameKind::Pcm, pcm))) => Ok(pcm),
                            // Payload already consumed: reject this job, keep the stream.
                            Err(e @ FrameError::InvalidPcmLength(_)) => Err(e),
                            Ok(Some((other, _))) => {
                                eprintln!(
                                    "runner: protocol error: expected PCM frame after transcribe id={id}, got {other:?}"
                                );
                                exit_code = ExitCode::from(1);
                                break;
                            }
                            Ok(None) => {
                                eprintln!(
                                    "runner: protocol error: EOF before PCM frame for id={id}"
                                );
                                exit_code = ExitCode::from(1);
                                break;
                            }
                            Err(e) => {
                                eprintln!("runner: frame error reading PCM for id={id}: {e}");
                                exit_code = ExitCode::from(1);
                                break;
                            }
                        };

                        let pcm = match pcm {
                            Ok(s) if !s.is_empty() => s,
                            Ok(_) => {
                                send_response(
                                    &stdout,
                                    &RunnerResponse::Err {
                                        id,
                                        error: RunnerError {
                                            kind: RunnerErrorKind::InvalidInput,
                                            message: "empty PCM audio".into(),
                                        },
                                    },
                                );
                                continue;
                            }
                            Err(e) => {
                                send_response(
                                    &stdout,
                                    &RunnerResponse::Err {
                                        id,
                                        error: RunnerError {
                                            kind: RunnerErrorKind::InvalidInput,
                                            message: e.to_string(),
                                        },
                                    },
                                );
                                continue;
                            }
                        };

                        let (lock, cvar) = &*shared;
                        let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
                        st.queue.push_back(QueuedJob::Transcribe(TranscribeJob {
                            id,
                            language,
                            pcm,
                        }));
                        cvar.notify_all();
                    }
                    RunnerRequest::StreamBegin { id, language } => {
                        let reject = {
                            let (lock, cvar) = &*shared;
                            let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
                            if st.has_request_id(id) {
                                Some(RunnerError {
                                    kind: RunnerErrorKind::InvalidInput,
                                    message: format!("duplicate request id {id}"),
                                })
                            } else if st.streams.len() >= MAX_OPEN_STREAMS {
                                Some(RunnerError {
                                    kind: RunnerErrorKind::InvalidInput,
                                    message: format!(
                                        "too many open streaming sessions (max {MAX_OPEN_STREAMS})"
                                    ),
                                })
                            } else {
                                st.streams.insert(id, StreamInbox::new());
                                st.queue.push_back(QueuedJob::Stream { id, language });
                                cvar.notify_all();
                                None
                            }
                        };
                        if let Some(error) = reject {
                            let _ = send_stream_response(
                                &stdout,
                                &TranscribeStreamResponse::Err { id, error },
                            );
                        }
                    }
                    RunnerRequest::StreamFeed { id } => {
                        // A stream_feed JSON frame must be followed immediately by its
                        // bounded PCM frame. Oversize/misaligned payloads are drained so
                        // the framing stays synchronized.
                        let pcm = match read_pcm_frame_bounded(&mut stdin, MAX_STREAM_PCM_FRAME_LEN)
                        {
                            Ok(Some((FrameKind::Pcm, pcm))) => Ok(pcm),
                            Err(
                                e @ (FrameError::InvalidPcmLength(_) | FrameError::Oversize { .. }),
                            ) => Err(e),
                            Ok(Some((other, _))) => {
                                eprintln!(
                                    "runner: protocol error: expected PCM frame after stream_feed id={id}, got {other:?}"
                                );
                                exit_code = ExitCode::from(1);
                                break;
                            }
                            Ok(None) => {
                                eprintln!(
                                    "runner: protocol error: EOF before PCM frame for stream_feed id={id}"
                                );
                                exit_code = ExitCode::from(1);
                                break;
                            }
                            Err(e) => {
                                eprintln!(
                                    "runner: frame error reading PCM for stream_feed id={id}: {e}"
                                );
                                exit_code = ExitCode::from(1);
                                break;
                            }
                        };

                        let immediate_err = {
                            let (lock, cvar) = &*shared;
                            let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
                            if let Some(inbox) = st.streams.get_mut(&id) {
                                if inbox.cancelled || inbox.failed_by_reader.is_some() {
                                    None
                                } else if inbox.finalize_received {
                                    let err = RunnerError {
                                        kind: RunnerErrorKind::InvalidInput,
                                        message: "stream_feed received after stream_finalize"
                                            .into(),
                                    };
                                    let res = st.fail_stream_from_reader(id, err, &cancel);
                                    cvar.notify_all();
                                    res
                                } else {
                                    match pcm {
                                        Ok(samples) if samples.is_empty() => {
                                            let err = RunnerError {
                                                kind: RunnerErrorKind::InvalidInput,
                                                message: "empty PCM chunk".into(),
                                            };
                                            let res = st.fail_stream_from_reader(id, err, &cancel);
                                            cvar.notify_all();
                                            res
                                        }
                                        Ok(samples) => {
                                            if inbox.chunks.len() >= MAX_STREAM_QUEUED_CHUNKS {
                                                let err = RunnerError {
                                                    kind: RunnerErrorKind::InvalidInput,
                                                    message: format!(
                                                        "stream input queue limit exceeded (max {MAX_STREAM_QUEUED_CHUNKS} chunks)"
                                                    ),
                                                };
                                                let res =
                                                    st.fail_stream_from_reader(id, err, &cancel);
                                                cvar.notify_all();
                                                res
                                            } else {
                                                inbox.chunks.push_back(StreamChunk::Pcm(samples));
                                                cvar.notify_all();
                                                None
                                            }
                                        }
                                        Err(e) => {
                                            let err = RunnerError {
                                                kind: RunnerErrorKind::InvalidInput,
                                                message: e.to_string(),
                                            };
                                            let res = st.fail_stream_from_reader(id, err, &cancel);
                                            cvar.notify_all();
                                            res
                                        }
                                    }
                                }
                            } else if st.ended_streams.contains(&id) {
                                None
                            } else {
                                Some(RunnerError {
                                    kind: RunnerErrorKind::InvalidInput,
                                    message: format!("unknown stream id {id}"),
                                })
                            }
                        };
                        if let Some(error) = immediate_err {
                            let _ = send_stream_response(
                                &stdout,
                                &TranscribeStreamResponse::Err { id, error },
                            );
                        }
                    }
                    RunnerRequest::StreamFinalize { id } => {
                        let immediate_err = {
                            let (lock, cvar) = &*shared;
                            let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
                            if let Some(inbox) = st.streams.get_mut(&id) {
                                if inbox.cancelled || inbox.failed_by_reader.is_some() {
                                    None
                                } else if inbox.finalize_received {
                                    let err = RunnerError {
                                        kind: RunnerErrorKind::InvalidInput,
                                        message: "duplicate stream_finalize".into(),
                                    };
                                    let res = st.fail_stream_from_reader(id, err, &cancel);
                                    cvar.notify_all();
                                    res
                                } else {
                                    inbox.finalize_received = true;
                                    inbox.chunks.push_back(StreamChunk::Finalize);
                                    cvar.notify_all();
                                    None
                                }
                            } else if st.ended_streams.contains(&id) {
                                None
                            } else {
                                Some(RunnerError {
                                    kind: RunnerErrorKind::InvalidInput,
                                    message: format!("unknown stream id {id}"),
                                })
                            }
                        };
                        if let Some(error) = immediate_err {
                            let _ = send_stream_response(
                                &stdout,
                                &TranscribeStreamResponse::Err { id, error },
                            );
                        }
                    }
                    RunnerRequest::Chat { id, .. } => {
                        send_response(
                            &stdout,
                            &RunnerResponse::Err {
                                id,
                                error: RunnerError {
                                    kind: RunnerErrorKind::InvalidInput,
                                    message: "chat is not supported by melstride-runner-transcribe"
                                        .into(),
                                },
                            },
                        );
                    }
                    RunnerRequest::Cancel { id } => {
                        let removed = {
                            let (lock, cvar) = &*shared;
                            let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
                            if st.running_id == Some(id) {
                                if let Some(inbox) = st.streams.get_mut(&id) {
                                    inbox.cancelled = true;
                                    inbox.chunks.clear();
                                }
                                cancel.cancel();
                                cvar.notify_all();
                                false
                            } else if let Some(pos) = st.queue.iter().position(|j| j.id() == id) {
                                let removed_job = st.queue.remove(pos);
                                if matches!(removed_job, Some(QueuedJob::Stream { .. })) {
                                    st.streams.remove(&id);
                                    st.record_ended_stream(id);
                                }
                                true
                            } else {
                                false
                            }
                        };
                        if removed {
                            send_response(
                                &stdout,
                                &RunnerResponse::Err {
                                    id,
                                    error: cancelled_error(),
                                },
                            );
                        }
                    }
                }
            }
            Ok(Some((FrameKind::Pcm, _))) => {
                eprintln!("runner: protocol error: unexpected PCM frame without request header");
                exit_code = ExitCode::from(1);
                break;
            }
            Err(e) => {
                eprintln!("runner: protocol/frame error: {e}");
                exit_code = ExitCode::from(1);
                break;
            }
        }
    }

    // D5: EOF (or protocol error) cancels the running request, drops queued
    // work, and waits for the compute thread to finish before exiting.
    {
        let (lock, cvar) = &*shared;
        let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
        st.closed = true;
        st.queue.clear();
        for inbox in st.streams.values_mut() {
            inbox.cancelled = true;
            inbox.chunks.clear();
        }
        if st.running_id.is_some() {
            cancel.cancel();
        }
        cvar.notify_all();
    }

    if compute_handle.join().is_err() {
        eprintln!("runner: compute thread panicked");
        return ExitCode::from(1);
    }

    exit_code
}

#[cfg(test)]
mod tests {
    use super::*;
    use transcribe_cpp::{Segment, Token};

    #[test]
    fn captions_cannot_extend_into_whisper_padding() {
        let clip = Transcript {
            segments: vec![
                Segment {
                    t0_ms: 13000,
                    t1_ms: 37680,
                    text: "Last words".into(),
                    ..Default::default()
                },
                Segment {
                    t0_ms: 38000,
                    t1_ms: 37200,
                    text: "Tail".into(),
                    ..Default::default()
                },
            ],
            ..Default::default()
        };
        let captions = build_segments(&clip, 29.435);
        assert_eq!((captions[0].start, captions[0].end), (13.0, 29.435));
        assert_eq!((captions[1].start, captions[1].end), (29.435, 29.435));
        assert_eq!(captions[1].text, "Tail");
        let tokens = Transcript {
            tokens: vec![Token {
                t0_ms: -100,
                t1_ms: 5000,
                text: "Word".into(),
                ..Default::default()
            }],
            ..Default::default()
        };
        let caption = &build_segments(&tokens, 1.0)[0];
        assert_eq!((caption.start, caption.end), (0.0, 1.0));
    }

    #[test]
    fn update_texts_skips_unchanged_and_duplicate_full_text() {
        let snap = || ("ab cd".to_string(), "ab".to_string(), " cd".to_string());
        // Unchanged: snapshot is never taken.
        let none = update_texts(false, || panic!("snapshot taken for unchanged update"));
        assert_eq!(none, Default::default());
        // Changed with committed/tentative: `text` duplicate dropped.
        assert_eq!(
            update_texts(true, snap),
            (String::new(), "ab".into(), " cd".into())
        );
        // Changed but only `full` available: kept, so `display_text()` still works.
        assert_eq!(
            update_texts(true, || ("hi".into(), String::new(), String::new())),
            ("hi".to_string(), String::new(), String::new())
        );
    }

    #[test]
    fn segments_prefer_timed_model_segments() {
        let t = Transcript {
            text: "Hello world. Goodbye.".into(),
            segments: vec![
                Segment {
                    t0_ms: 0,
                    t1_ms: 1200,
                    text: "Hello world.".into(),
                    ..Default::default()
                },
                Segment {
                    t0_ms: 1300,
                    t1_ms: 2500,
                    text: "Goodbye.".into(),
                    ..Default::default()
                },
            ],
            ..Default::default()
        };
        let segs = build_segments(&t, 2.5);
        assert_eq!(segs.len(), 2);
        assert_eq!(segs[0].start, 0.0);
        assert_eq!(segs[0].end, 1.2);
        assert_eq!(segs[0].text, "Hello world.");
        assert_eq!(segs[1].start, 1.3);
        assert_eq!(segs[1].end, 2.5);
        assert_eq!(segs[1].text, "Goodbye.");
    }

    #[test]
    fn segments_group_tokens_at_sentence_punctuation() {
        let t = Transcript {
            text: "Hello world! How are you? Fine".into(),
            tokens: vec![
                Token {
                    t0_ms: 0,
                    t1_ms: 400,
                    text: "Hello".into(),
                    ..Default::default()
                },
                Token {
                    t0_ms: 400,
                    t1_ms: 900,
                    text: " world!".into(),
                    ..Default::default()
                },
                Token {
                    t0_ms: 1000,
                    t1_ms: 1500,
                    text: " How are".into(),
                    ..Default::default()
                },
                Token {
                    t0_ms: 1500,
                    t1_ms: 2000,
                    text: " you?".into(),
                    ..Default::default()
                },
                Token {
                    t0_ms: 2100,
                    t1_ms: 2600,
                    text: " Fine".into(),
                    ..Default::default()
                },
            ],
            ..Default::default()
        };
        let segs = build_segments(&t, 3.0);
        assert_eq!(segs.len(), 3);
        assert_eq!(segs[0].text, "Hello world!");
        assert_eq!((segs[0].start, segs[0].end), (0.0, 0.9));
        assert_eq!(segs[1].text, "How are you?");
        assert_eq!((segs[1].start, segs[1].end), (1.0, 2.0));
        assert_eq!(segs[2].text, "Fine");
        assert_eq!((segs[2].start, segs[2].end), (2.1, 2.6));
    }

    #[test]
    fn read_pcm_frame_decodes_samples_then_clean_eof() {
        let samples = [0.0f32, -1.5, 0.25];
        let mut wire = Vec::new();
        melstride_core::runner::write_pcm(&mut wire, &samples).unwrap();

        let mut r = wire.as_slice();
        let (kind, pcm) = read_pcm_frame(&mut r).unwrap().unwrap();
        assert_eq!(kind, FrameKind::Pcm);
        assert_eq!(pcm, samples);
        assert!(read_pcm_frame(&mut r).unwrap().is_none());
    }

    #[test]
    fn read_pcm_frame_drains_rejected_payloads() {
        use melstride_core::runner::{write_frame, write_pcm};

        let mut wire = Vec::new();
        write_frame(&mut wire, FrameKind::Pcm, &[1, 2, 3, 4, 5]).unwrap();
        write_frame(&mut wire, FrameKind::Json, b"{}").unwrap();
        write_pcm(&mut wire, &[0.5]).unwrap();

        let mut r = wire.as_slice();
        assert!(matches!(
            read_pcm_frame(&mut r),
            Err(FrameError::InvalidPcmLength(5))
        ));
        let (kind, _) = read_pcm_frame(&mut r).unwrap().unwrap();
        assert_eq!(kind, FrameKind::Json);
        let (kind, pcm) = read_pcm_frame(&mut r).unwrap().unwrap();
        assert_eq!(kind, FrameKind::Pcm);
        assert_eq!(pcm, [0.5]);
    }

    #[test]
    fn read_pcm_frame_reports_truncation() {
        // Aligned PCM, misaligned PCM and wrong-kind frames, cut in header and payload.
        for (kind, len) in [
            (FrameKind::Pcm, 8),
            (FrameKind::Pcm, 7),
            (FrameKind::Json, 8),
        ] {
            let mut wire = Vec::new();
            melstride_core::runner::write_frame(&mut wire, kind, &vec![0u8; len]).unwrap();
            for cut in [3, wire.len() - 1] {
                assert!(
                    matches!(
                        read_pcm_frame(&mut &wire[..cut]),
                        Err(FrameError::UnexpectedEof)
                    ),
                    "kind={kind:?} len={len} cut={cut}"
                );
            }
        }
    }

    #[test]
    fn read_pcm_frame_rejects_oversize_header() {
        let mut wire = u32::MAX.to_le_bytes().to_vec();
        wire.push(FrameKind::Pcm as u8);
        assert!(matches!(
            read_pcm_frame(&mut wire.as_slice()),
            Err(FrameError::Oversize { .. })
        ));
    }

    #[test]
    fn segments_fallback_to_single_clip_segment() {
        let t = Transcript {
            text: " plain transcript ".into(),
            ..Default::default()
        };
        let segs = build_segments(&t, 4.2);
        assert_eq!(segs.len(), 1);
        assert_eq!(segs[0].start, 0.0);
        assert_eq!(segs[0].end, 4.2);
        assert_eq!(segs[0].text, "plain transcript");

        let empty = Transcript::default();
        assert!(build_segments(&empty, 1.0).is_empty());
    }

    #[test]
    fn required_vram_is_one_point_two_times_file_size() {
        assert_eq!(required_vram_bytes(100), 120);
        assert_eq!(required_vram_bytes(101), 122);
        assert_eq!(required_vram_bytes(739_508_576), 887_410_292);
    }

    #[test]
    fn output_language_resolution() {
        assert_eq!(
            resolve_output_language(Some("fr"), false, Some("en"), None),
            "fr"
        );
        assert_eq!(resolve_output_language(None, true, Some("de"), None), "de");
        assert_eq!(resolve_output_language(None, false, Some("de"), None), "");
        assert_eq!(resolve_output_language(None, false, None, Some("en")), "en");
    }

    #[test]
    fn forced_language_capability_matches_architecture() {
        let multi: Vec<String> = ["en", "fr", "de"].into_iter().map(String::from).collect();
        let en_only: Vec<String> = vec!["en".into()];

        assert!(supports_forced_language("whisper", &multi, true));
        assert!(!supports_forced_language("whisper", &en_only, false));
        assert!(!supports_forced_language("parakeet", &multi, true));
        assert!(!supports_forced_language("parakeet", &multi, false));
    }

    #[test]
    fn timed_segments_trim_whitespace_and_skip_blank_entries() {
        let t = Transcript {
            text: " Hello world. ".into(),
            segments: vec![
                Segment {
                    t0_ms: 0,
                    t1_ms: 500,
                    text: "   ".into(),
                    ..Default::default()
                },
                Segment {
                    t0_ms: 500,
                    t1_ms: 1500,
                    text: " Hello world. ".into(),
                    ..Default::default()
                },
            ],
            ..Default::default()
        };
        let segs = build_segments(&t, 1.5);
        assert_eq!(segs.len(), 1);
        assert_eq!(segs[0].start, 0.5);
        assert_eq!(segs[0].end, 1.5);
        assert_eq!(segs[0].text, "Hello world.");
    }

    #[test]
    fn read_pcm_frame_bounded_drains_oversize_stream_chunk_without_desync() {
        use melstride_core::runner::{write_frame, write_pcm};

        let mut wire = Vec::new();
        // 32 bytes > 16-byte stream cap, followed by a valid JSON and PCM frame.
        write_pcm(&mut wire, &[0.25f32; 8]).unwrap();
        write_frame(&mut wire, FrameKind::Json, b"{}").unwrap();
        write_pcm(&mut wire, &[0.75f32; 2]).unwrap();

        let mut r = wire.as_slice();
        assert!(matches!(
            read_pcm_frame_bounded(&mut r, 16),
            Err(FrameError::Oversize { len: 32, max: 16 })
        ));
        let (kind, _) = read_pcm_frame_bounded(&mut r, 16).unwrap().unwrap();
        assert_eq!(kind, FrameKind::Json);
        let (kind, pcm) = read_pcm_frame_bounded(&mut r, 16).unwrap().unwrap();
        assert_eq!(kind, FrameKind::Pcm);
        assert_eq!(pcm, [0.75, 0.75]);
    }

    #[test]
    fn map_transcribe_error_maps_not_implemented_and_aborted() {
        let not_impl = map_transcribe_error(TranscribeError::NotImplemented("no stream".into()));
        assert_eq!(not_impl.kind, RunnerErrorKind::InvalidInput);

        let aborted = map_transcribe_error(TranscribeError::Aborted {
            message: "cancelled".into(),
            partial: None,
        });
        assert_eq!(aborted.kind, RunnerErrorKind::Cancelled);
    }

    #[test]
    fn queue_state_fail_stream_from_reader_handles_queued_vs_running() {
        let cancel = CancelSignal::new();
        let mut st = QueueState {
            queue: VecDeque::new(),
            streams: HashMap::new(),
            ended_streams: VecDeque::new(),
            running_id: None,
            closed: false,
        };

        // Queued stream: removed immediately and returned for reader emission.
        st.streams.insert(1, StreamInbox::new());
        st.queue.push_back(QueuedJob::Stream {
            id: 1,
            language: None,
        });
        let err = RunnerError {
            kind: RunnerErrorKind::InvalidInput,
            message: "bad chunk".into(),
        };
        let returned = st.fail_stream_from_reader(1, err.clone(), &cancel);
        assert_eq!(returned, Some(err.clone()));
        assert!(!st.streams.contains_key(&1));
        assert!(st.queue.is_empty());
        assert!(st.ended_streams.contains(&1));
        assert!(!cancel.is_cancelled());

        // Running stream: records reader error, clears buffered chunks, signals cancel.
        let mut running_inbox = StreamInbox::new();
        running_inbox
            .chunks
            .push_back(StreamChunk::Pcm(vec![0.1; 16]));
        st.streams.insert(2, running_inbox);
        st.running_id = Some(2);
        let returned = st.fail_stream_from_reader(2, err.clone(), &cancel);
        assert!(returned.is_none());
        assert!(cancel.is_cancelled());
        let inbox = st.streams.get(&2).unwrap();
        assert!(inbox.chunks.is_empty());
        assert_eq!(inbox.failed_by_reader, Some(err));
    }

    fn meta<'a>(
        name: &'a str,
        description: &'a str,
        kind: &'a str,
        device_type: DeviceType,
        memory_free_mb: u64,
    ) -> DeviceMeta<'a> {
        DeviceMeta {
            name,
            description,
            kind,
            device_type,
            memory_free: memory_free_mb * 1024 * 1024,
        }
    }

    #[test]
    fn parse_vulkan_device_env_accepts_non_negative_integers_and_rejects_invalid() {
        assert_eq!(parse_vulkan_device_env(None).unwrap(), None);
        assert_eq!(parse_vulkan_device_env(Some(OsStr::new(""))).unwrap(), None);
        assert_eq!(
            parse_vulkan_device_env(Some(OsStr::new("0"))).unwrap(),
            Some(0)
        );
        assert_eq!(
            parse_vulkan_device_env(Some(OsStr::new("2"))).unwrap(),
            Some(2)
        );
        for bad in ["-1", "abc", "0,1", " 0", "0 ", "+0", "0x0", "1.0", " "] {
            let err = parse_vulkan_device_env(Some(OsStr::new(bad))).unwrap_err();
            assert!(
                err.contains(VULKAN_DEVICE_ENV) && err.contains(bad),
                "unexpected error for {bad:?}: {err}"
            );
        }
    }

    #[test]
    fn resolve_backend_request_preserves_cpu_default_and_honors_explicit_opt_in() {
        // Default (--backend auto, unset/empty env) stays CPU even in Vulkan builds.
        assert_eq!(
            resolve_backend_request(BackendArg::Auto, None).unwrap(),
            RequestedBackend::Cpu
        );
        assert_eq!(
            resolve_backend_request(BackendArg::Auto, Some(OsStr::new(""))).unwrap(),
            RequestedBackend::Cpu
        );
        // Explicit opt-in via MELSTRIDE_VULKAN_DEVICE=0 with default --backend auto.
        assert_eq!(
            resolve_backend_request(BackendArg::Auto, Some(OsStr::new("0"))).unwrap(),
            RequestedBackend::Vulkan {
                device_index: Some(0),
                via_env: true,
            }
        );
        // Explicit --backend cpu wins over MELSTRIDE_VULKAN_DEVICE.
        assert_eq!(
            resolve_backend_request(BackendArg::Cpu, Some(OsStr::new("0"))).unwrap(),
            RequestedBackend::Cpu
        );
        // Explicit --backend vulkan with or without env.
        assert_eq!(
            resolve_backend_request(BackendArg::Vulkan, None).unwrap(),
            RequestedBackend::Vulkan {
                device_index: None,
                via_env: false,
            }
        );
        assert_eq!(
            resolve_backend_request(BackendArg::Vulkan, Some(OsStr::new("1"))).unwrap(),
            RequestedBackend::Vulkan {
                device_index: Some(1),
                via_env: true,
            }
        );
        // Invalid env fails under auto and vulkan.
        assert!(resolve_backend_request(BackendArg::Auto, Some(OsStr::new("bad"))).is_err());
        assert!(resolve_backend_request(BackendArg::Vulkan, Some(OsStr::new("-1"))).is_err());
    }

    #[test]
    fn software_vulkan_reason_accepts_hardware_gpus_and_rejects_software_or_cpu() {
        let hardware = [
            meta(
                "Vulkan0",
                "Intel(R) Iris(R) Xe Graphics (ADL GT2)",
                "vulkan",
                DeviceType::Igpu,
                4096,
            ),
            meta(
                "Vulkan0",
                "NVIDIA GeForce RTX 3060",
                "vulkan",
                DeviceType::Gpu,
                12288,
            ),
            meta(
                "Vulkan1",
                "AMD Radeon RX 6700 XT (RADV NAVI22)",
                "vulkan",
                DeviceType::Gpu,
                12288,
            ),
            meta(
                "Vulkan0",
                "AMD Radeon Graphics (RADV RENOIR)",
                "vulkan",
                DeviceType::Igpu,
                4096,
            ),
        ];
        for dev in hardware {
            assert_eq!(
                software_vulkan_reason(dev),
                None,
                "unexpectedly rejected hardware GPU: {dev:?}"
            );
        }

        let rejected = [
            meta(
                "Vulkan0",
                "llvmpipe (LLVM 15.0.7, 256 bits)",
                "vulkan",
                DeviceType::Gpu,
                8192,
            ),
            meta("Vulkan0", "Lavapipe", "vulkan", DeviceType::Gpu, 8192),
            meta(
                "Vulkan0",
                "SwiftShader Device (Subzero)",
                "vulkan",
                DeviceType::Gpu,
                8192,
            ),
            meta(
                "Vulkan0",
                "Microsoft Basic Render Driver",
                "vulkan",
                DeviceType::Gpu,
                8192,
            ),
            meta(
                "Vulkan0",
                "Microsoft Direct3D12 (WARP)",
                "vulkan",
                DeviceType::Gpu,
                8192,
            ),
            meta("Vulkan0", "Mesa softpipe", "vulkan", DeviceType::Gpu, 8192),
            meta(
                "Vulkan0",
                "virtio-gpu Venus",
                "vulkan",
                DeviceType::Gpu,
                8192,
            ),
            meta(
                "Vulkan0",
                "Vulkan CPU Renderer",
                "vulkan",
                DeviceType::Gpu,
                8192,
            ),
            meta(
                "Vulkan0",
                "NVIDIA GeForce RTX 3060",
                "vulkan",
                DeviceType::Cpu,
                8192,
            ),
            meta(
                "Vulkan0",
                "Unknown Accel",
                "vulkan",
                DeviceType::Accel,
                8192,
            ),
            meta("CPU", "CPU", "cpu", DeviceType::Cpu, 16384),
        ];
        for dev in rejected {
            assert!(
                software_vulkan_reason(dev).is_some(),
                "must reject software/non-GPU device: {dev:?}"
            );
        }
    }

    #[test]
    fn select_vulkan_device_index_enforces_hardware_index_vram_and_no_cpu_fallback() {
        let model_bytes = 500 * 1024 * 1024; // needs 600 MB free
        let devs = [
            meta("CPU", "CPU", "cpu", DeviceType::Cpu, 16384),
            meta(
                "Vulkan0",
                "Intel(R) Iris(R) Xe Graphics (ADL GT2)",
                "vulkan",
                DeviceType::Igpu,
                4096,
            ),
            meta(
                "Vulkan1",
                "llvmpipe (LLVM 15.0.7, 256 bits)",
                "vulkan",
                DeviceType::Gpu,
                8192,
            ),
            meta(
                "Vulkan2",
                "NVIDIA GeForce RTX 4060",
                "vulkan",
                DeviceType::Gpu,
                8192,
            ),
        ];

        // Vulkan index 0 selects devs[1] (skipping CPU at devs[0]).
        assert_eq!(
            select_vulkan_device_index(&devs, true, true, Some(0), true, model_bytes).unwrap(),
            (1, 0)
        );
        // Vulkan index 2 selects devs[3].
        assert_eq!(
            select_vulkan_device_index(&devs, true, true, Some(2), true, model_bytes).unwrap(),
            (3, 2)
        );
        // Vulkan index 1 (llvmpipe) fails clearly instead of jumping or falling back.
        let err =
            select_vulkan_device_index(&devs, true, true, Some(1), true, model_bytes).unwrap_err();
        assert!(
            err.contains("llvmpipe") && err.contains("fallback"),
            "{err}"
        );

        // Out-of-range index fails clearly and lists available devices.
        let err =
            select_vulkan_device_index(&devs, true, true, Some(9), true, model_bytes).unwrap_err();
        assert!(
            err.contains("out of range") && err.contains("Vulkan0"),
            "{err}"
        );

        // Insufficient VRAM fails clearly rather than falling back to CPU.
        let huge_model = 4 * 1024 * 1024 * 1024; // needs 4.8 GiB > 4096 MiB on Vulkan0
        let err =
            select_vulkan_device_index(&devs, true, true, Some(0), true, huge_model).unwrap_err();
        assert!(
            err.contains("insufficient free VRAM") && err.contains("refusing CPU fallback"),
            "{err}"
        );

        // Uncompiled Vulkan build fails clearly.
        let err = select_vulkan_device_index(&devs, false, false, Some(0), true, model_bytes)
            .unwrap_err();
        assert!(err.contains("without Vulkan support"), "{err}");

        // Unavailable runtime Vulkan fails clearly.
        let err = select_vulkan_device_index(&devs[..1], true, false, Some(0), true, model_bytes)
            .unwrap_err();
        assert!(err.contains("no hardware Vulkan device"), "{err}");

        // `--backend vulkan` without explicit index ignores software device and picks best hardware GPU.
        assert_eq!(
            select_vulkan_device_index(&devs, true, true, None, false, model_bytes).unwrap(),
            (3, 2)
        );

        // `--backend vulkan` with ONLY software Vulkan fails clearly.
        let sw_only = [devs[0], devs[2]];
        let err =
            select_vulkan_device_index(&sw_only, true, true, None, false, model_bytes).unwrap_err();
        assert!(
            err.contains("software") && err.contains("llvmpipe"),
            "{err}"
        );
    }

    #[test]
    fn parse_vulkan_backend_index_and_canonical_name_handle_indexed_devices() {
        assert_eq!(parse_vulkan_backend_index("vulkan"), Ok(None));
        assert_eq!(parse_vulkan_backend_index("Vulkan"), Ok(None));
        assert_eq!(parse_vulkan_backend_index("Vulkan0"), Ok(Some(0)));
        assert_eq!(parse_vulkan_backend_index("vulkan0"), Ok(Some(0)));
        assert_eq!(parse_vulkan_backend_index("VULKAN1"), Ok(Some(1)));
        assert_eq!(parse_vulkan_backend_index("Vulkan12"), Ok(Some(12)));

        for bad in [
            "",
            "cpu",
            "CPU",
            "metal",
            "CUDA0",
            "Vulkan00",
            "Vulkan01",
            "Vulkan-0",
            "Vulkan+0",
            "Vulkan0a",
            "Vulkan 0",
            "Vulkan0 ",
            "Vulkan99999999999999999999999999999",
        ] {
            assert_eq!(
                parse_vulkan_backend_index(bad),
                Err(()),
                "must reject malformed/non-Vulkan backend {bad:?}"
            );
        }

        assert_eq!(canonical_backend_name("Vulkan0"), "vulkan");
        assert_eq!(canonical_backend_name("Vulkan1"), "vulkan");
        assert_eq!(canonical_backend_name("vulkan"), "vulkan");
        assert_eq!(canonical_backend_name("CPU"), "cpu");
        assert_eq!(canonical_backend_name("Metal"), "metal");
    }

    #[test]
    fn verify_loaded_vulkan_model_accepts_matching_indexed_device_and_rejects_wrong_or_software() {
        let igpu0 = meta(
            "Vulkan0",
            "Intel(R) Iris(R) Xe Graphics (ADL GT2)",
            "vulkan",
            DeviceType::Igpu,
            4096,
        );
        let dgpu0 = meta(
            "Vulkan0",
            "NVIDIA GeForce RTX 3060",
            "vulkan",
            DeviceType::Gpu,
            8192,
        );
        let dgpu1 = meta(
            "Vulkan1",
            "AMD Radeon RX 6700 XT (RADV NAVI22)",
            "vulkan",
            DeviceType::Gpu,
            12288,
        );

        // Real ggml_vulkan reports indexed "Vulkan<N>" for both model.backend() and device.name.
        assert!(verify_loaded_vulkan_model("Vulkan0", Some(igpu0), true, 0).is_ok());
        assert!(verify_loaded_vulkan_model("vulkan0", Some(dgpu0), true, 0).is_ok());
        assert!(verify_loaded_vulkan_model("Vulkan1", Some(dgpu1), true, 1).is_ok());
        // Generic unindexed "vulkan" backend is also accepted when device.name matches index.
        assert!(verify_loaded_vulkan_model("vulkan", Some(dgpu0), true, 0).is_ok());

        // Wrong indexed Vulkan backend or device name must be rejected.
        let err = verify_loaded_vulkan_model("Vulkan1", Some(dgpu0), true, 0).unwrap_err();
        assert!(
            err.contains("Vulkan1") && err.contains("wrong-device"),
            "{err}"
        );
        let err = verify_loaded_vulkan_model("Vulkan0", Some(dgpu1), true, 1).unwrap_err();
        assert!(
            err.contains("Vulkan0") && err.contains("wrong-device"),
            "{err}"
        );
        let err = verify_loaded_vulkan_model("Vulkan0", Some(dgpu1), true, 0).unwrap_err();
        assert!(err.contains("Vulkan1") && err.contains("Vulkan0"), "{err}");
        let err = verify_loaded_vulkan_model("vulkan", Some(dgpu1), true, 0).unwrap_err();
        assert!(err.contains("Vulkan1") && err.contains("Vulkan0"), "{err}");
        let unindexed_dev = meta(
            "Vulkan",
            "NVIDIA GeForce RTX 3060",
            "vulkan",
            DeviceType::Gpu,
            8192,
        );
        let err = verify_loaded_vulkan_model("Vulkan0", Some(unindexed_dev), true, 0).unwrap_err();
        assert!(err.contains("Vulkan0"), "{err}");

        // Malformed indexed backend strings must be rejected.
        for bad in [
            "Vulkan00", "Vulkan01", "Vulkan-0", "Vulkan0a", "cpu", "CPU", "",
        ] {
            let err = verify_loaded_vulkan_model(bad, Some(igpu0), true, 0).unwrap_err();
            assert!(err.contains("fallback"), "bad={bad:?}: {err}");
        }

        let err = verify_loaded_vulkan_model("Vulkan0", None, false, 0).unwrap_err();
        assert!(err.contains("no resolved"), "{err}");

        let err = verify_loaded_vulkan_model("Vulkan0", Some(dgpu0), false, 0).unwrap_err();
        assert!(err.contains("different device"), "{err}");

        // Software / CPU / virtual renderers must still be rejected even with matching "Vulkan0".
        for sw in [
            meta(
                "Vulkan0",
                "llvmpipe (LLVM 15.0.7, 256 bits)",
                "vulkan",
                DeviceType::Gpu,
                8192,
            ),
            meta("Vulkan0", "Lavapipe", "vulkan", DeviceType::Gpu, 8192),
            meta(
                "Vulkan0",
                "virtio-gpu Venus",
                "vulkan",
                DeviceType::Gpu,
                8192,
            ),
            meta(
                "Vulkan0",
                "Intel(R) Iris(R) Xe Graphics (ADL GT2)",
                "vulkan",
                DeviceType::Cpu,
                8192,
            ),
            meta("CPU", "CPU", "cpu", DeviceType::Cpu, 16384),
        ] {
            let err = verify_loaded_vulkan_model("Vulkan0", Some(sw), true, 0).unwrap_err();
            assert!(err.contains("fallback"), "sw={sw:?}: {err}");
        }
    }

    #[test]
    fn format_backend_selected_marker_emits_stable_single_line_json() {
        let line = format_backend_selected_marker(
            "vulkan",
            Some(0),
            "Vulkan0",
            "Intel(R) Iris(R) Xe Graphics (ADL GT2)",
            "igpu",
            true,
            812,
        );
        assert!(!line.contains('\n'));
        let raw = line
            .strip_prefix(BACKEND_SELECTED_PREFIX)
            .expect("marker prefix");
        let v: serde_json::Value = serde_json::from_str(raw).expect("valid JSON");
        assert_eq!(v["backend"], "vulkan");
        assert_eq!(v["device_index"], 0);
        assert_eq!(v["device_name"], "Vulkan0");
        assert_eq!(v["device"], "Intel(R) Iris(R) Xe Graphics (ADL GT2)");
        assert_eq!(v["device_type"], "igpu");
        assert_eq!(v["hardware_gpu"], true);
        assert_eq!(v["vram_mb"], 812);
    }
}
