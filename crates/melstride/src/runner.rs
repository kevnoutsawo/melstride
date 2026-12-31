//! Thin capability adapters (`RunnerTranscriber`, `RunnerChat`) built on top of
//! the shared [`RunnerProcess`] supervisor (docs/RUNNER.md D3/D4/D6, Slice 3).

use std::collections::VecDeque;
use std::ffi::{OsStr, OsString};
use std::path::{Path, PathBuf};
use std::time::Duration;

use melstride_core::capability::{
    BoxFuture, Capability, Chat, ChatMessage, ChatOptions, CostHint, Provider, ProviderDescriptor,
    ResultStream, Transcribe, TranscribeSession, TranscriptEvent,
};
use melstride_core::runner::{
    ChatDelta, ChatDone, FrameError, MAX_FRAME_LEN, MAX_STREAM_PCM_SAMPLES, ReadyOk, RunnerError,
    RunnerErrorKind, RunnerInfo, RunnerRequest, TranscribeOk, TranscribeStreamDelta,
};
use melstride_core::{AudioBuffer, MelstrideError, Transcription, TranscriptionSegment};
use melstride_models::ModelInfo;
use tokio::sync::mpsc;

pub use crate::runner_process::{
    DEFAULT_DEADLINE_BASE, DEFAULT_READY_TIMEOUT, ProcessReply, ProcessStreamEvent, RequestBinary,
    RunnerProcess, RunnerProcessConfig, RunnerStream, read_frame_async, runner_binary_path,
    write_json_async,
};

/// Executable basename for the default CPU `transcribe.cpp` runner subprocess.
pub const TRANSCRIBE_RUNNER_BIN: &str = "melstride-runner-transcribe";

/// Executable basename for the opt-in Vulkan `transcribe.cpp` runner subprocess.
pub const TRANSCRIBE_VULKAN_RUNNER_BIN: &str = "melstride-runner-transcribe-vulkan";

/// Environment variable for explicit opt-in Vulkan device selection (0-based numeric index).
pub const VULKAN_DEVICE_ENV: &str = "MELSTRIDE_VULKAN_DEVICE";

/// Environment keys forwarded to CPU `melstride-runner-transcribe` beyond the base
/// allowlist (`PATH`, `HOME`, `LANG`, `XDG_*`). Keeps Vulkan env isolated from CPU runs.
pub(crate) const TRANSCRIBE_CPU_EXTRA_ENV: &[&str] = &["TRANSCRIBE_"];

/// Environment keys forwarded to `melstride-runner-transcribe-vulkan` beyond the base
/// allowlist (`PATH`, `HOME`, `LANG`, `XDG_*`). Exact keys avoid exposing
/// unrelated `MELSTRIDE_*` secrets such as `MELSTRIDE_API_KEY`.
pub(crate) const TRANSCRIBE_EXTRA_ENV: &[&str] = &[
    "TRANSCRIBE_",
    "MELSTRIDE_VULKAN_DEVICE",
    "VK_ICD_FILENAMES",
    "VK_DRIVER_FILES",
];

/// Effective transcription runner target resolved from `[daemon] runner_backend`,
/// `MELSTRIDE_VULKAN_DEVICE`, and host OS.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TranscribeRunnerSelection {
    /// Default CPU runner (`melstride-runner-transcribe`).
    Cpu,
    /// Opt-in Vulkan runner (`melstride-runner-transcribe-vulkan`), never falling back to CPU.
    Vulkan { device_index: Option<usize> },
}

impl TranscribeRunnerSelection {
    /// Executable basename for this selection (without platform `.exe` suffix).
    pub fn bin_name(self) -> &'static str {
        match self {
            Self::Cpu => TRANSCRIBE_RUNNER_BIN,
            Self::Vulkan { .. } => TRANSCRIBE_VULKAN_RUNNER_BIN,
        }
    }

    pub(crate) fn extra_env_prefixes(self) -> &'static [&'static str] {
        match self {
            Self::Cpu => TRANSCRIBE_CPU_EXTRA_ENV,
            Self::Vulkan { .. } => TRANSCRIBE_EXTRA_ENV,
        }
    }
}

/// Parse `MELSTRIDE_VULKAN_DEVICE` into an optional 0-based Vulkan device index.
/// Unset or empty disables opt-in Vulkan (preserving CPU default). Any other
/// value must be a base-10 non-negative integer (e.g. `0`).
pub fn parse_vulkan_device_env(raw: Option<&OsStr>) -> Result<Option<usize>, String> {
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

/// Resolve the effective transcription runner from `[daemon] runner_backend`
/// (`auto | cpu | vulkan`), `MELSTRIDE_VULKAN_DEVICE`, and `target_os`.
///
/// - Unset or empty `MELSTRIDE_VULKAN_DEVICE` with `auto` or `cpu` selects CPU.
/// - `MELSTRIDE_VULKAN_DEVICE=<N>` with `auto` or `vulkan` selects
///   `melstride-runner-transcribe-vulkan` exclusively (never CPU).
/// - Explicit `cpu` always selects CPU.
/// - macOS is CPU-only: any Vulkan request fails clearly without CPU fallback.
pub fn resolve_transcribe_runner_for_os(
    backend: &str,
    vulkan_device_env: Option<&OsStr>,
    target_os: &str,
) -> Result<TranscribeRunnerSelection, String> {
    let normalized = backend.trim().to_ascii_lowercase();
    match normalized.as_str() {
        "cpu" => Ok(TranscribeRunnerSelection::Cpu),
        "auto" => match parse_vulkan_device_env(vulkan_device_env)? {
            None => Ok(TranscribeRunnerSelection::Cpu),
            Some(idx) => {
                if target_os == "macos" {
                    return Err(format!(
                        "Vulkan GPU backend ({VULKAN_DEVICE_ENV}={idx}) is not supported on macOS (CPU-only); \
                         unset {VULKAN_DEVICE_ENV} to use CPU"
                    ));
                }
                Ok(TranscribeRunnerSelection::Vulkan {
                    device_index: Some(idx),
                })
            }
        },
        "vulkan" => {
            let device_index = parse_vulkan_device_env(vulkan_device_env)?;
            if target_os == "macos" {
                return Err(format!(
                    "Vulkan GPU backend is not supported on macOS (CPU-only); \
                     use [daemon] runner_backend = \"cpu\" or \"auto\" and unset {VULKAN_DEVICE_ENV}"
                ));
            }
            Ok(TranscribeRunnerSelection::Vulkan { device_index })
        }
        _ => Err(format!(
            "invalid [daemon] runner_backend '{backend}' (expected auto, cpu, or vulkan)"
        )),
    }
}

/// Resolve the effective transcription runner for the current environment and host OS.
pub fn resolve_transcribe_runner(backend: &str) -> Result<TranscribeRunnerSelection, String> {
    resolve_transcribe_runner_for_os(
        backend,
        std::env::var_os(VULKAN_DEVICE_ENV).as_deref(),
        std::env::consts::OS,
    )
}

/// Executable basename for the `llama.cpp` GGUF chat runner subprocess.
pub const LLAMA_RUNNER_BIN: &str = "melstride-runner-llama";

/// Default per-token / prefill progress deadline for local GGUF chat on CPU.
const CHAT_DEFAULT_STEP_DEADLINE: Duration = Duration::from_secs(30);

const STREAM_SAMPLE_RATE: f32 = 16_000.0;

/// Bounded per-frame PCM slice size sent in each `stream_feed` frame (1.0 s =
/// 64 KiB, matching Linux's default pipe buffer and <= [`MAX_STREAM_PCM_SAMPLES`]).
const STREAM_FEED_CHUNK_SAMPLES: usize = 16_000;

/// Maximum unacknowledged `stream_feed` frames in flight on the wire at once.
const MAX_INFLIGHT_STREAM_FEEDS: usize = 4;

/// Bounded input audio chunk channel capacity for [`TranscribeSession::audio`].
const STREAM_AUDIO_CHANNEL_CAP: usize = 16;

/// Bounded output event channel capacity for [`TranscribeSession::events`].
const STREAM_EVENTS_CHANNEL_CAP: usize = 64;

/// Default time a native stream may sit with no audio from the caller (and no
/// feed in flight) before it is cancelled so it stops pinning the runner.
pub const DEFAULT_STREAM_IDLE_TIMEOUT: Duration = Duration::from_secs(30);

/// Extra deadline granted per second of audio still buffered inside the model
/// (the model may need that long to flush it on a feed or on finalize).
const STREAM_BUFFERED_DEADLINE_FACTOR: f32 = 2.0;

/// Upper bound on the buffered-audio allowance, so a lying or wedged runner
/// still hits a finite deadline.
const STREAM_BUFFERED_DEADLINE_CAP: Duration = Duration::from_secs(120);

/// Deadline for one feed (`audio_secs` = chunk length) or for finalize
/// (`audio_secs` = 0): `base + audio_secs + min(buffered * factor, cap)`.
/// `base` stays the floor, so small test overrides keep their meaning.
fn stream_step_budget(base: Duration, audio_secs: f32, buffered_secs: f32) -> Duration {
    let extra = (buffered_secs * STREAM_BUFFERED_DEADLINE_FACTOR)
        .clamp(0.0, STREAM_BUFFERED_DEADLINE_CAP.as_secs_f32());
    base + Duration::from_secs_f32(audio_secs.max(0.0)) + Duration::from_secs_f32(extra)
}

/// Options controlling how `melstride` locates, spawns, and supervises a
/// transcription runner subprocess.
#[derive(Debug, Clone)]
pub struct RunnerSpawnOptions {
    /// Override directory containing runner binaries; `None` or empty uses the
    /// directory of `melstride`'s own executable (never `PATH`).
    pub runner_dir: Option<PathBuf>,
    /// CPU thread count passed via `--threads`.
    pub threads: u32,
    /// Calibrated override for Whisper Tiny only, absent when threads are explicit.
    pub tiny_threads: Option<u32>,
    /// Compute backend passed via `--backend` (`auto | cpu | vulkan`).
    pub backend: String,
    /// Base request deadline before adding 1x audio duration (default 10 s).
    pub deadline_base: Duration,
    /// Startup handshake timeout (default 60 s).
    pub ready_timeout: Duration,
    /// Native streaming sessions idle (no audio, nothing in flight) for this
    /// long are cancelled with `RunnerTimeout` (default 30 s).
    pub stream_idle_timeout: Duration,
    /// Extra CLI arguments appended after standard flags (used by tests for `--fake*`).
    pub extra_args: Vec<String>,
}

impl Default for RunnerSpawnOptions {
    fn default() -> Self {
        Self {
            runner_dir: None,
            threads: 0,
            tiny_threads: None,
            backend: "auto".to_string(),
            deadline_base: DEFAULT_DEADLINE_BASE,
            ready_timeout: DEFAULT_READY_TIMEOUT,
            stream_idle_timeout: DEFAULT_STREAM_IDLE_TIMEOUT,
            extra_args: Vec::new(),
        }
    }
}

fn map_runner_error(error: RunnerError) -> MelstrideError {
    match error.kind {
        RunnerErrorKind::InvalidInput => MelstrideError::InvalidInput(error.message),
        RunnerErrorKind::Inference | RunnerErrorKind::Cancelled => {
            MelstrideError::Asr(error.message)
        }
    }
}

fn map_chat_runner_error(error: RunnerError) -> MelstrideError {
    match error.kind {
        RunnerErrorKind::InvalidInput => MelstrideError::InvalidInput(error.message),
        RunnerErrorKind::Inference | RunnerErrorKind::Cancelled => {
            MelstrideError::Polish(error.message)
        }
    }
}

/// Reject audio exceeding the single-frame PCM wire ceiling before writing so
/// oversized clips return HTTP 400 (`InvalidInput`) instead of looking like a
/// runner crash.
fn check_audio_frame_size(sample_count: usize, sample_rate: u32) -> Result<(), MelstrideError> {
    let max_samples = MAX_FRAME_LEN / 4;
    if sample_count > max_samples {
        let rate = u64::from(sample_rate.max(1));
        let max_minutes = (max_samples as u64) / (rate * 60);
        let got_minutes = sample_count as f64 / (rate as f64 * 60.0);
        return Err(MelstrideError::InvalidInput(format!(
            "audio too long ({got_minutes:.1} minutes; maximum is {max_minutes} minutes)"
        )));
    }
    Ok(())
}

/// Resolve the `language` field sent on the wire from the per-request override,
/// the daemon's configured default, and the runner's advertised capabilities.
fn effective_language(
    ready: &ReadyOk,
    default_language: Option<&str>,
    requested: Option<String>,
) -> Option<String> {
    if let Some(lang) = requested {
        let trimmed = lang.trim();
        if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("auto") {
            return None;
        }
        return Some(trimmed.to_string());
    }
    if ready.can_force_language
        && let Some(default) = default_language
        && (ready.languages.is_empty() || ready.languages.iter().any(|l| l == default))
    {
        return Some(default.to_string());
    }
    None
}

async fn transcribe_on_process(
    process: RunnerProcess,
    default_language: Option<String>,
    audio: AudioBuffer,
    language: Option<String>,
) -> Result<Transcription, MelstrideError> {
    check_audio_frame_size(audio.samples.len(), audio.sample_rate)?;
    let lang = effective_language(process.ready_info(), default_language.as_deref(), language);
    let duration_secs = audio.duration_secs().max(0.0);
    // ponytail: this deadline also counts time spent queued inside the
    // runner. Harmless with `parallel = 1` (the default); with more, start
    // the timer when the runner begins the job, or cap in-flight requests
    // per runner at 1.
    let deadline = process.deadline_base() + Duration::from_secs_f32(duration_secs);

    let reply = process
        .request(
            |id| {
                serde_json::to_vec(&RunnerRequest::Transcribe { id, language: lang })
                    .map_err(FrameError::from)
            },
            Some(RequestBinary::Pcm(audio.samples)),
            deadline,
        )
        .await?;

    match reply {
        ProcessReply::Ok(payload) => match serde_json::from_slice::<TranscribeOk>(&payload) {
            Ok(output) => Ok(Transcription {
                text: output.text,
                language: output.language,
                segments: output.segments,
                audio_duration_secs: output.duration_s,
                timings: Some(output.timings),
            }),
            Err(e) => {
                let msg = format!("runner protocol error (invalid JSON response: {e})");
                process.fail_protocol(msg.clone()).await;
                Err(MelstrideError::RunnerCrashed(msg))
            }
        },
        ProcessReply::Err(error) => Err(map_runner_error(error)),
    }
}

/// Transcription provider backed by a dedicated `melstride-runner-transcribe` child process.
pub struct RunnerTranscriber {
    descriptor: ProviderDescriptor,
    process: RunnerProcess,
    default_language: Option<String>,
    stream_idle_timeout: Duration,
}

impl RunnerTranscriber {
    /// Spawn the selected transcription runner (`melstride-runner-transcribe` by
    /// default, or `melstride-runner-transcribe-vulkan` when Vulkan is opted in)
    /// for `info` at `model_path` and wait for its `ready` handshake (with
    /// `opts.ready_timeout`, default 60 s).
    pub async fn spawn(
        info: &ModelInfo,
        model_path: &Path,
        default_language: Option<String>,
        opts: &RunnerSpawnOptions,
    ) -> Result<Self, MelstrideError> {
        let selection = resolve_transcribe_runner(&opts.backend).map_err(MelstrideError::Config)?;
        let mut args = vec![
            OsString::from("--model"),
            model_path.as_os_str().to_os_string(),
            OsString::from("--threads"),
            OsString::from(
                if info.reference == "whisper:tiny" {
                    opts.tiny_threads.unwrap_or(opts.threads)
                } else {
                    opts.threads
                }
                .to_string(),
            ),
            OsString::from("--backend"),
            OsString::from(&opts.backend),
        ];
        args.extend(opts.extra_args.iter().map(OsString::from));

        let process = RunnerProcess::spawn(RunnerProcessConfig {
            bin_name: selection.bin_name(),
            runner_dir: opts.runner_dir.as_deref(),
            label: &info.reference,
            args,
            extra_env_prefixes: selection.extra_env_prefixes(),
            ready_timeout: opts.ready_timeout,
            deadline_base: opts.deadline_base,
        })
        .await?;

        let descriptor = ProviderDescriptor {
            id: info.reference.clone(),
            capabilities: vec![Capability::Transcribe],
            streaming: process.ready_info().supports_streaming,
            local: true,
            cost_hint: CostHint::Free,
        };

        Ok(Self {
            descriptor,
            process,
            default_language,
            stream_idle_timeout: opts.stream_idle_timeout,
        })
    }

    /// Open a streaming transcription session with an optional per-session
    /// language override (`None` uses the transcriber's configured default).
    ///
    /// Uses native streaming IPC (`stream_begin` / bounded `stream_feed` /
    /// `stream_finalize`) when the runner advertises `supports_streaming: true`,
    /// and transparently falls back to buffered offline `transcribe` for old
    /// runners and offline-only models.
    ///
    /// A runner computes one native stream at a time; other sessions and
    /// offline requests wait behind it. To keep a stalled caller from pinning
    /// the runner, a native session that receives no audio for
    /// [`RunnerSpawnOptions::stream_idle_timeout`] (and has nothing in flight)
    /// is cancelled with `RunnerTimeout`. Must be called inside a Tokio runtime.
    pub fn start_session_with_language(&self, language: Option<String>) -> TranscribeSession {
        const _: () = assert!(STREAM_FEED_CHUNK_SAMPLES <= MAX_STREAM_PCM_SAMPLES);
        let (audio_tx, audio_rx) = mpsc::channel::<Vec<f32>>(STREAM_AUDIO_CHANNEL_CAP);
        let (events_tx, events_rx) = mpsc::channel(STREAM_EVENTS_CHANNEL_CAP);
        let process = self.process.clone();
        let default_language = self.default_language.clone();
        if self.process.ready_info().supports_streaming {
            tokio::spawn(run_native_stream_session(
                process,
                default_language,
                language,
                self.stream_idle_timeout,
                audio_rx,
                events_tx,
            ));
        } else {
            tokio::spawn(run_offline_stream_session(
                process,
                default_language,
                language,
                audio_rx,
                events_tx,
            ));
        }
        TranscribeSession {
            audio: audio_tx,
            events: events_rx,
        }
    }

    /// `false` once the runner subprocess has exited or been killed.
    pub fn is_healthy(&self) -> bool {
        self.process.is_healthy()
    }

    /// Metadata reported by the runner in its startup handshake.
    pub fn info(&self) -> &RunnerInfo {
        self.process.info()
    }

    /// Full `ready` handshake payload from this runner.
    pub fn ready_info(&self) -> &ReadyOk {
        self.process.ready_info()
    }
}

impl Provider for RunnerTranscriber {
    fn descriptor(&self) -> &ProviderDescriptor {
        &self.descriptor
    }

    fn healthy(&self) -> bool {
        self.is_healthy()
    }

    fn runner_info(&self) -> Option<RunnerInfo> {
        Some(self.info().clone())
    }
}

impl Transcribe for RunnerTranscriber {
    fn transcribe(
        &self,
        audio: AudioBuffer,
        language: Option<String>,
    ) -> BoxFuture<'_, Result<Transcription, MelstrideError>> {
        let process = self.process.clone();
        let default_language = self.default_language.clone();
        Box::pin(
            async move { transcribe_on_process(process, default_language, audio, language).await },
        )
    }

    fn start_session(&self) -> TranscribeSession {
        self.start_session_with_language(None)
    }
}

async fn emit_final_segments(
    events_tx: &mpsc::Sender<Result<TranscriptEvent, MelstrideError>>,
    segments: Vec<TranscriptionSegment>,
    text: String,
    duration_s: f32,
) {
    let to_emit = if !segments.is_empty() {
        segments
    } else {
        let trimmed = text.trim();
        if trimmed.is_empty() {
            Vec::new()
        } else {
            vec![TranscriptionSegment {
                start: 0.0,
                end: duration_s,
                text: trimmed.to_string(),
            }]
        }
    };
    for seg in to_emit {
        let send_fut = events_tx.send(Ok(TranscriptEvent::Final(seg)));
        tokio::select! {
            biased;
            _ = events_tx.closed() => return,
            res = send_fut => {
                if res.is_err() {
                    return;
                }
            }
        }
    }
}

async fn run_offline_stream_session(
    process: RunnerProcess,
    default_language: Option<String>,
    requested_language: Option<String>,
    mut audio_rx: mpsc::Receiver<Vec<f32>>,
    events_tx: mpsc::Sender<Result<TranscriptEvent, MelstrideError>>,
) {
    let mut samples = Vec::new();
    loop {
        let chunk = tokio::select! {
            biased;
            _ = events_tx.closed() => return,
            chunk = audio_rx.recv() => chunk,
        };
        match chunk {
            Some(c) => {
                if let Err(err) =
                    check_audio_frame_size(samples.len().saturating_add(c.len()), 16_000)
                {
                    let _ = events_tx.send(Err(err)).await;
                    return;
                }
                samples.extend(c);
            }
            None => break,
        }
    }
    let result = tokio::select! {
        biased;
        _ = events_tx.closed() => return,
        res = transcribe_on_process(
            process,
            default_language,
            AudioBuffer::new(samples),
            requested_language,
        ) => res,
    };
    match result {
        Ok(t) => emit_final_segments(&events_tx, t.segments, t.text, t.audio_duration_secs).await,
        Err(err) => {
            let _ = events_tx.send(Err(err)).await;
        }
    }
}

enum StreamControl {
    Continue,
    Finish,
}

#[allow(clippy::too_many_arguments)]
async fn handle_native_stream_event(
    ev: Result<ProcessStreamEvent, MelstrideError>,
    stream: &mut RunnerStream,
    inflight_durations: &mut VecDeque<f32>,
    finalized: bool,
    deadline_base: Duration,
    step_deadline: &mut Option<(tokio::time::Instant, Duration)>,
    buffered_secs: &mut f32,
    last_partial: &mut Option<String>,
    pending_partial: &mut Option<String>,
    events_tx: &mpsc::Sender<Result<TranscriptEvent, MelstrideError>>,
) -> StreamControl {
    match ev {
        Ok(ProcessStreamEvent::Delta(payload)) => {
            match serde_json::from_slice::<TranscribeStreamDelta>(&payload) {
                Ok(TranscribeStreamDelta::Update(upd)) => {
                    if inflight_durations.pop_front().is_none() {
                        let msg =
                            "runner protocol error (unexpected stream update with no feed in flight)"
                                .to_string();
                        stream.fail_protocol(msg.clone()).await;
                        let _ = events_tx
                            .send(Err(MelstrideError::RunnerCrashed(msg)))
                            .await;
                        return StreamControl::Finish;
                    }
                    *buffered_secs = upd.buffered_ms.max(0) as f32 / 1000.0;
                    *step_deadline = if let Some(&next_secs) = inflight_durations.front() {
                        let dur = stream_step_budget(deadline_base, next_secs, *buffered_secs);
                        Some((tokio::time::Instant::now() + dur, dur))
                    } else if finalized {
                        // Finalize flushes whatever is still buffered in the model.
                        let dur = stream_step_budget(deadline_base, 0.0, *buffered_secs);
                        Some((tokio::time::Instant::now() + dur, dur))
                    } else {
                        None
                    };
                    if upd.result_changed || upd.committed_changed || upd.tentative_changed {
                        let display = upd.display_text();
                        let trimmed = display.trim();
                        if !trimmed.is_empty() && last_partial.as_deref() != Some(trimmed) {
                            *last_partial = Some(trimmed.to_string());
                            if pending_partial.is_some() {
                                *pending_partial = Some(trimmed.to_string());
                                match events_tx.try_reserve() {
                                    Ok(permit) => {
                                        if let Some(p) = pending_partial.take() {
                                            permit.send(Ok(TranscriptEvent::Partial(p)));
                                        }
                                    }
                                    Err(mpsc::error::TrySendError::Full(_)) => {}
                                    Err(mpsc::error::TrySendError::Closed(_)) => {
                                        return StreamControl::Finish;
                                    }
                                }
                            } else {
                                match events_tx
                                    .try_send(Ok(TranscriptEvent::Partial(trimmed.to_string())))
                                {
                                    Ok(()) => {}
                                    Err(mpsc::error::TrySendError::Full(Ok(
                                        TranscriptEvent::Partial(p),
                                    ))) => {
                                        *pending_partial = Some(p);
                                    }
                                    Err(mpsc::error::TrySendError::Closed(_)) => {
                                        return StreamControl::Finish;
                                    }
                                    Err(_) => {}
                                }
                            }
                        }
                    }
                    StreamControl::Continue
                }
                Ok(TranscribeStreamDelta::Started) => {
                    let msg = "runner protocol error (duplicate stream started frame)".to_string();
                    stream.fail_protocol(msg.clone()).await;
                    let _ = events_tx
                        .send(Err(MelstrideError::RunnerCrashed(msg)))
                        .await;
                    StreamControl::Finish
                }
                Err(e) => {
                    let msg = format!("runner protocol error (invalid stream update JSON: {e})");
                    stream.fail_protocol(msg.clone()).await;
                    let _ = events_tx
                        .send(Err(MelstrideError::RunnerCrashed(msg)))
                        .await;
                    StreamControl::Finish
                }
            }
        }
        Ok(ProcessStreamEvent::Done(payload)) => {
            if !finalized {
                let msg = "runner protocol error (stream done received before stream_finalize)"
                    .to_string();
                stream.fail_protocol(msg.clone()).await;
                let _ = events_tx
                    .send(Err(MelstrideError::RunnerCrashed(msg)))
                    .await;
                return StreamControl::Finish;
            }
            match serde_json::from_slice::<TranscribeOk>(&payload) {
                Ok(output) => {
                    *pending_partial = None;
                    emit_final_segments(events_tx, output.segments, output.text, output.duration_s)
                        .await;
                }
                Err(e) => {
                    let msg = format!("runner protocol error (invalid stream done JSON: {e})");
                    stream.fail_protocol(msg.clone()).await;
                    let _ = events_tx
                        .send(Err(MelstrideError::RunnerCrashed(msg)))
                        .await;
                }
            }
            StreamControl::Finish
        }
        Ok(ProcessStreamEvent::Err(error)) => {
            let _ = events_tx.send(Err(map_runner_error(error))).await;
            StreamControl::Finish
        }
        Err(err) => {
            let _ = events_tx.send(Err(err)).await;
            StreamControl::Finish
        }
    }
}

async fn run_native_stream_session(
    process: RunnerProcess,
    default_language: Option<String>,
    requested_language: Option<String>,
    idle_timeout: Duration,
    mut audio_rx: mpsc::Receiver<Vec<f32>>,
    events_tx: mpsc::Sender<Result<TranscriptEvent, MelstrideError>>,
) {
    let lang = effective_language(
        process.ready_info(),
        default_language.as_deref(),
        requested_language,
    );
    let open_res = tokio::select! {
        biased;
        _ = events_tx.closed() => return,
        res = process.open_stream(move |id| {
            serde_json::to_vec(&RunnerRequest::StreamBegin { id, language: lang })
                .map_err(FrameError::from)
        }) => res,
    };
    let mut stream = match open_res {
        Ok(s) => s,
        Err(err) => {
            let _ = events_tx.send(Err(err)).await;
            return;
        }
    };

    let start_deadline = stream.deadline_base();
    let start_res = tokio::select! {
        biased;
        _ = events_tx.closed() => return,
        res = tokio::time::timeout(start_deadline, stream.recv()) => res,
    };
    let start_event = match start_res {
        Ok(ev) => ev,
        Err(_elapsed) => stream.timeout_cleanup(start_deadline).await,
    };
    match start_event {
        Ok(ProcessStreamEvent::Delta(payload)) => {
            match serde_json::from_slice::<TranscribeStreamDelta>(&payload) {
                Ok(TranscribeStreamDelta::Started) => {}
                Ok(TranscribeStreamDelta::Update(_)) => {
                    let msg =
                        "runner protocol error (stream update received before started)".to_string();
                    stream.fail_protocol(msg.clone()).await;
                    let _ = events_tx
                        .send(Err(MelstrideError::RunnerCrashed(msg)))
                        .await;
                    return;
                }
                Err(e) => {
                    let msg = format!("runner protocol error (invalid stream start JSON: {e})");
                    stream.fail_protocol(msg.clone()).await;
                    let _ = events_tx
                        .send(Err(MelstrideError::RunnerCrashed(msg)))
                        .await;
                    return;
                }
            }
        }
        Ok(ProcessStreamEvent::Done(_)) => {
            let msg = "runner protocol error (stream done received before started)".to_string();
            stream.fail_protocol(msg.clone()).await;
            let _ = events_tx
                .send(Err(MelstrideError::RunnerCrashed(msg)))
                .await;
            return;
        }
        Ok(ProcessStreamEvent::Err(error)) => {
            let _ = events_tx.send(Err(map_runner_error(error))).await;
            return;
        }
        Err(err) => {
            let _ = events_tx.send(Err(err)).await;
            return;
        }
    }

    let deadline_base = stream.deadline_base();
    let mut inflight_durations: VecDeque<f32> = VecDeque::with_capacity(MAX_INFLIGHT_STREAM_FEEDS);
    let mut pending_chunk: Option<(Vec<f32>, usize)> = None;
    let mut input_closed = false;
    let mut finalized = false;
    let mut step_deadline: Option<(tokio::time::Instant, Duration)> = None;
    let mut buffered_secs = 0.0f32;
    let mut idle_deadline: Option<tokio::time::Instant> = None;
    let mut last_partial: Option<String> = None;
    let mut pending_partial: Option<String> = None;

    loop {
        if events_tx.is_closed() {
            return;
        }

        // Idle = waiting only on the caller: nothing in flight, queued, or
        // closing. Armed on the first idle pass, cleared by any busy pass or
        // by audio, so runner-side work never counts toward the idle limit.
        if !inflight_durations.is_empty() || pending_chunk.is_some() || input_closed || finalized {
            idle_deadline = None;
        } else if idle_deadline.is_none() {
            idle_deadline = Some(tokio::time::Instant::now() + idle_timeout);
        }

        while let Some(ev) = stream.try_recv() {
            if matches!(
                handle_native_stream_event(
                    ev,
                    &mut stream,
                    &mut inflight_durations,
                    finalized,
                    deadline_base,
                    &mut step_deadline,
                    &mut buffered_secs,
                    &mut last_partial,
                    &mut pending_partial,
                    &events_tx,
                )
                .await,
                StreamControl::Finish
            ) {
                return;
            }
        }

        if let Some((at, dur)) = step_deadline
            && tokio::time::Instant::now() >= at
        {
            let term = stream.timeout_cleanup(dur).await;
            let _ = handle_native_stream_event(
                term,
                &mut stream,
                &mut inflight_durations,
                finalized,
                deadline_base,
                &mut step_deadline,
                &mut buffered_secs,
                &mut last_partial,
                &mut pending_partial,
                &events_tx,
            )
            .await;
            return;
        }

        if !finalized && inflight_durations.len() < MAX_INFLIGHT_STREAM_FEEDS {
            if let Some((buf, offset)) = pending_chunk.take() {
                let end = (offset + STREAM_FEED_CHUNK_SAMPLES).min(buf.len());
                let slice = if offset == 0 && end == buf.len() {
                    buf
                } else {
                    let sub = buf[offset..end].to_vec();
                    if end < buf.len() {
                        pending_chunk = Some((buf, end));
                    }
                    sub
                };
                let chunk_secs = slice.len() as f32 / STREAM_SAMPLE_RATE;
                let send_res = tokio::select! {
                    biased;
                    _ = events_tx.closed() => return,
                    res = stream.send_frame(
                        |id| {
                            serde_json::to_vec(&RunnerRequest::StreamFeed { id })
                                .map_err(FrameError::from)
                        },
                        Some(RequestBinary::Pcm(slice)),
                    ) => res,
                };
                if let Err(err) = send_res {
                    let _ = events_tx.send(Err(err)).await;
                    return;
                }
                let was_idle = inflight_durations.is_empty();
                inflight_durations.push_back(chunk_secs);
                if was_idle {
                    let dur = stream_step_budget(deadline_base, chunk_secs, buffered_secs);
                    step_deadline = Some((tokio::time::Instant::now() + dur, dur));
                }
                continue;
            }

            if input_closed {
                let send_res = tokio::select! {
                    biased;
                    _ = events_tx.closed() => return,
                    res = stream.send_frame(
                        |id| {
                            serde_json::to_vec(&RunnerRequest::StreamFinalize { id })
                                .map_err(FrameError::from)
                        },
                        None,
                    ) => res,
                };
                if let Err(err) = send_res {
                    let _ = events_tx.send(Err(err)).await;
                    return;
                }
                finalized = true;
                if step_deadline.is_none() {
                    let dur = stream_step_budget(deadline_base, 0.0, buffered_secs);
                    step_deadline = Some((tokio::time::Instant::now() + dur, dur));
                }
                continue;
            }
        }

        let can_read_audio = !input_closed
            && pending_chunk.is_none()
            && inflight_durations.len() < MAX_INFLIGHT_STREAM_FEEDS;
        let has_pending_partial = pending_partial.is_some();

        let sleep_fut = async {
            match step_deadline {
                Some((at, _)) => tokio::time::sleep_until(at).await,
                None => std::future::pending().await,
            }
        };
        let idle_fut = async {
            match idle_deadline {
                Some(at) => tokio::time::sleep_until(at).await,
                None => std::future::pending().await,
            }
        };

        tokio::select! {
            biased;
            _ = events_tx.closed() => return,
            ev = stream.recv() => {
                if matches!(
                    handle_native_stream_event(
                        ev,
                        &mut stream,
                        &mut inflight_durations,
                        finalized,
                        deadline_base,
                        &mut step_deadline,
                        &mut buffered_secs,
                        &mut last_partial,
                        &mut pending_partial,
                        &events_tx,
                    )
                    .await,
                    StreamControl::Finish
                ) {
                    return;
                }
            }
            _ = sleep_fut => {
                if let Some((_, dur)) = step_deadline {
                    let term = stream.timeout_cleanup(dur).await;
                    let _ = handle_native_stream_event(
                        term,
                        &mut stream,
                        &mut inflight_durations,
                        finalized,
                        deadline_base,
                        &mut step_deadline,
                        &mut buffered_secs,
                        &mut last_partial,
                        &mut pending_partial,
                        &events_tx,
                    )
                    .await;
                    return;
                }
            }
            permit = events_tx.reserve(), if has_pending_partial => {
                match permit {
                    Ok(permit) => {
                        if let Some(p) = pending_partial.take() {
                            permit.send(Ok(TranscriptEvent::Partial(p)));
                        }
                    }
                    Err(_) => return,
                }
            }
            chunk = audio_rx.recv(), if can_read_audio => {
                match chunk {
                    Some(samples) if samples.is_empty() => {}
                    Some(samples) => {
                        idle_deadline = None;
                        pending_chunk = Some((samples, 0));
                    }
                    None => {
                        input_closed = true;
                    }
                }
            }
            // Last in the biased order: audio or a runner event that is ready
            // at the same instant wins over the idle cancel.
            _ = idle_fut => {
                // Drop first: `RunnerStream::drop` sends `cancel`, freeing the
                // compute thread even if the consumer never drains `events`.
                drop(stream);
                let err = MelstrideError::RunnerTimeout(format!(
                    "stream idle: no audio received for {idle_timeout:?}"
                ));
                let _ = tokio::time::timeout(deadline_base, events_tx.send(Err(err))).await;
                return;
            }
        }
    }
}

/// Chat provider backed by a dedicated `melstride-runner-llama` child process.
pub struct RunnerChat {
    descriptor: ProviderDescriptor,
    process: RunnerProcess,
}

impl RunnerChat {
    /// Spawn `melstride-runner-llama` for `info` at `model_path` and wait for its
    /// `ready` handshake (with `opts.ready_timeout`, default 60 s).
    pub async fn spawn(
        info: &ModelInfo,
        model_path: &Path,
        opts: &RunnerSpawnOptions,
    ) -> Result<Self, MelstrideError> {
        let mut args = vec![
            OsString::from("--model"),
            model_path.as_os_str().to_os_string(),
            OsString::from("--threads"),
            OsString::from(opts.threads.to_string()),
            OsString::from("--backend"),
            OsString::from(&opts.backend),
        ];
        args.extend(opts.extra_args.iter().map(OsString::from));

        let process = RunnerProcess::spawn(RunnerProcessConfig {
            bin_name: LLAMA_RUNNER_BIN,
            runner_dir: opts.runner_dir.as_deref(),
            label: &info.reference,
            args,
            extra_env_prefixes: &["LLAMA_", "GGML_"],
            ready_timeout: opts.ready_timeout,
            deadline_base: opts.deadline_base,
        })
        .await?;

        let descriptor = ProviderDescriptor {
            id: info.reference.clone(),
            capabilities: vec![Capability::Chat],
            streaming: true,
            local: true,
            cost_hint: CostHint::Free,
        };

        Ok(Self {
            descriptor,
            process,
        })
    }

    /// `false` once the runner subprocess has exited or been killed.
    pub fn is_healthy(&self) -> bool {
        self.process.is_healthy()
    }

    /// Metadata reported by the runner in its startup handshake.
    pub fn info(&self) -> &RunnerInfo {
        self.process.info()
    }

    /// Full `ready` handshake payload from this runner.
    pub fn ready_info(&self) -> &ReadyOk {
        self.process.ready_info()
    }

    fn step_deadline(&self) -> Duration {
        let base = self.process.deadline_base();
        if base == DEFAULT_DEADLINE_BASE {
            CHAT_DEFAULT_STEP_DEADLINE
        } else {
            base
        }
    }
}

impl Provider for RunnerChat {
    fn descriptor(&self) -> &ProviderDescriptor {
        &self.descriptor
    }

    fn healthy(&self) -> bool {
        self.is_healthy()
    }

    fn runner_info(&self) -> Option<RunnerInfo> {
        Some(self.info().clone())
    }
}

impl Chat for RunnerChat {
    fn chat(&self, messages: Vec<ChatMessage>) -> ResultStream<String> {
        self.chat_with(messages, ChatOptions::default())
    }

    fn chat_with(&self, messages: Vec<ChatMessage>, options: ChatOptions) -> ResultStream<String> {
        if messages.is_empty() {
            let (tx, rx) = mpsc::channel(1);
            let _ = tx.try_send(Err(MelstrideError::InvalidInput(
                "messages must not be empty".into(),
            )));
            return rx;
        }

        let process = self.process.clone();
        let mut events = process.request_stream(
            move |id| {
                serde_json::to_vec(&RunnerRequest::Chat {
                    id,
                    messages,
                    max_tokens: options.max_tokens,
                    temperature: options.temperature,
                })
                .map_err(FrameError::from)
            },
            None,
            self.step_deadline(),
        );

        let (tx, rx) = mpsc::channel(32);
        tokio::spawn(async move {
            loop {
                let ev = tokio::select! {
                    biased;
                    _ = tx.closed() => return,
                    ev = events.recv() => ev,
                };
                let Some(ev) = ev else {
                    return;
                };
                match ev {
                    Ok(ProcessStreamEvent::Delta(payload)) => {
                        match serde_json::from_slice::<ChatDelta>(&payload) {
                            Ok(d) => {
                                if !d.delta.is_empty() && tx.send(Ok(d.delta)).await.is_err() {
                                    return;
                                }
                            }
                            Err(e) => {
                                let msg =
                                    format!("runner protocol error (invalid chat delta JSON: {e})");
                                process.fail_protocol(msg.clone()).await;
                                let _ = tx.send(Err(MelstrideError::RunnerCrashed(msg))).await;
                                return;
                            }
                        }
                    }
                    Ok(ProcessStreamEvent::Done(payload)) => {
                        if let Err(e) = serde_json::from_slice::<ChatDone>(&payload) {
                            let msg =
                                format!("runner protocol error (invalid chat done JSON: {e})");
                            process.fail_protocol(msg.clone()).await;
                            let _ = tx.send(Err(MelstrideError::RunnerCrashed(msg))).await;
                        }
                        return;
                    }
                    Ok(ProcessStreamEvent::Err(error)) => {
                        let _ = tx.send(Err(map_chat_runner_error(error))).await;
                        return;
                    }
                    Err(err) => {
                        let _ = tx.send(Err(err)).await;
                        return;
                    }
                }
            }
        });
        rx
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn audio_past_pcm_frame_limit_returns_invalid_input_naming_minutes() {
        let max_samples = MAX_FRAME_LEN / 4;
        assert!(check_audio_frame_size(max_samples, 16_000).is_ok());

        let err = check_audio_frame_size(max_samples + 1, 16_000).unwrap_err();
        match err {
            MelstrideError::InvalidInput(msg) => {
                assert!(
                    msg.contains("139 minutes"),
                    "expected limit in minutes in error message, got: {msg}"
                );
            }
            other => panic!("expected MelstrideError::InvalidInput, got {other:?}"),
        }
    }

    #[test]
    fn stream_step_budget_is_duration_aware_bounded_and_keeps_small_bases() {
        let base = Duration::from_millis(150);
        // Nothing buffered: exactly the legacy `base + audio` budget.
        assert_eq!(stream_step_budget(base, 0.0, 0.0), base);
        assert_eq!(
            stream_step_budget(base, 1.0, 0.0),
            base + Duration::from_secs(1)
        );
        // Buffered audio extends the budget by `factor` seconds per second.
        assert_eq!(
            stream_step_budget(base, 0.0, 5.0),
            base + Duration::from_secs(10)
        );
        // Bounded: an absurd buffered_ms cannot push past the cap.
        assert_eq!(
            stream_step_budget(base, 0.0, 1.0e9),
            base + STREAM_BUFFERED_DEADLINE_CAP
        );
        // Negative inputs (bad runner data) never shrink below the floor.
        assert_eq!(stream_step_budget(base, -3.0, -3.0), base);
    }

    #[test]
    fn spawn_options_default_idle_timeout_is_bounded_and_nonzero() {
        let opts = RunnerSpawnOptions::default();
        assert_eq!(opts.stream_idle_timeout, DEFAULT_STREAM_IDLE_TIMEOUT);
        assert!(opts.stream_idle_timeout > Duration::ZERO);
    }

    #[test]
    fn runner_error_kind_maps_invalid_input_and_inference() {
        let invalid = map_runner_error(RunnerError {
            kind: RunnerErrorKind::InvalidInput,
            message: "empty PCM audio".into(),
        });
        assert!(matches!(invalid, MelstrideError::InvalidInput(m) if m == "empty PCM audio"));

        let inference = map_runner_error(RunnerError {
            kind: RunnerErrorKind::Inference,
            message: "decoder failed".into(),
        });
        assert!(matches!(inference, MelstrideError::Asr(m) if m == "decoder failed"));

        let chat_invalid = map_chat_runner_error(RunnerError {
            kind: RunnerErrorKind::InvalidInput,
            message: "prompt too long".into(),
        });
        assert!(matches!(chat_invalid, MelstrideError::InvalidInput(m) if m == "prompt too long"));

        let chat_inf = map_chat_runner_error(RunnerError {
            kind: RunnerErrorKind::Inference,
            message: "llama decode failed".into(),
        });
        assert!(matches!(chat_inf, MelstrideError::Polish(m) if m == "llama decode failed"));
    }

    #[test]
    fn effective_language_respects_capabilities_and_auto_override() {
        let whisper_ready: ReadyOk = serde_json::from_value(serde_json::json!({
            "protocol": 1,
            "languages": ["en", "fr", "de"],
            "can_force_language": true
        }))
        .unwrap();
        // Default language applies when model can force language and supports it.
        assert_eq!(
            effective_language(&whisper_ready, Some("en"), None),
            Some("en".into())
        );
        // Explicit "auto" overrides the configured default.
        assert_eq!(
            effective_language(&whisper_ready, Some("en"), Some("auto".into())),
            None
        );
        // Explicit request language overrides default.
        assert_eq!(
            effective_language(&whisper_ready, Some("en"), Some("fr".into())),
            Some("fr".into())
        );
        // Default outside runtime language list does not force an unsupported code.
        assert_eq!(effective_language(&whisper_ready, Some("yue"), None), None);

        let parakeet_ready: ReadyOk = serde_json::from_value(serde_json::json!({
            "protocol": 1,
            "languages": ["en", "fr"],
            "can_force_language": false
        }))
        .unwrap();
        // Model that cannot force language ignores configured default.
        assert_eq!(effective_language(&parakeet_ready, Some("en"), None), None);
        // Explicit request hint is still forwarded.
        assert_eq!(
            effective_language(&parakeet_ready, Some("en"), Some("fr".into())),
            Some("fr".into())
        );
    }

    #[test]
    fn parse_vulkan_device_env_validates_indices() {
        assert_eq!(parse_vulkan_device_env(None).unwrap(), None);
        assert_eq!(parse_vulkan_device_env(Some(OsStr::new(""))).unwrap(), None);
        assert_eq!(
            parse_vulkan_device_env(Some(OsStr::new("0"))).unwrap(),
            Some(0)
        );
        assert_eq!(
            parse_vulkan_device_env(Some(OsStr::new("3"))).unwrap(),
            Some(3)
        );
        for bad in ["-1", "abc", "0,1", " 0", "0 ", "+0", "0x0", "1.0", " "] {
            let err = parse_vulkan_device_env(Some(OsStr::new(bad))).unwrap_err();
            assert!(
                err.contains(VULKAN_DEVICE_ENV) && err.contains(bad),
                "unexpected error for {bad:?}: {err}"
            );
        }
        let overflow = "999999999999999999999999999999999";
        let err = parse_vulkan_device_env(Some(OsStr::new(overflow))).unwrap_err();
        assert!(err.contains("out of range"), "{err}");
    }

    #[test]
    fn transcribe_runner_selection_separates_cpu_vulkan_and_preserves_macos_cpu_only() {
        for os in ["linux", "windows"] {
            // Default: unset or empty env selects CPU binary without Vulkan env forwarding.
            for env_val in [None, Some(OsStr::new(""))] {
                let sel = resolve_transcribe_runner_for_os("auto", env_val, os).unwrap();
                assert_eq!(sel, TranscribeRunnerSelection::Cpu);
                assert_eq!(sel.bin_name(), TRANSCRIBE_RUNNER_BIN);
                assert_eq!(sel.extra_env_prefixes(), TRANSCRIBE_CPU_EXTRA_ENV);
            }

            // Opt-in MELSTRIDE_VULKAN_DEVICE=<idx> selects Vulkan binary exclusively.
            for (raw, idx) in [("0", 0), ("1", 1), ("2", 2)] {
                let sel =
                    resolve_transcribe_runner_for_os("auto", Some(OsStr::new(raw)), os).unwrap();
                assert_eq!(
                    sel,
                    TranscribeRunnerSelection::Vulkan {
                        device_index: Some(idx)
                    }
                );
                assert_eq!(sel.bin_name(), TRANSCRIBE_VULKAN_RUNNER_BIN);
                assert_eq!(sel.extra_env_prefixes(), TRANSCRIBE_EXTRA_ENV);
            }

            // Explicit runner_backend = "vulkan" selects Vulkan binary with or without index.
            assert_eq!(
                resolve_transcribe_runner_for_os("vulkan", None, os).unwrap(),
                TranscribeRunnerSelection::Vulkan { device_index: None }
            );
            assert_eq!(
                resolve_transcribe_runner_for_os("Vulkan", Some(OsStr::new("1")), os).unwrap(),
                TranscribeRunnerSelection::Vulkan {
                    device_index: Some(1)
                }
            );

            // Explicit runner_backend = "cpu" stays on CPU even if MELSTRIDE_VULKAN_DEVICE is set.
            assert_eq!(
                resolve_transcribe_runner_for_os("cpu", Some(OsStr::new("0")), os).unwrap(),
                TranscribeRunnerSelection::Cpu
            );

            // Invalid env or backend fails clearly.
            assert!(resolve_transcribe_runner_for_os("auto", Some(OsStr::new("-1")), os).is_err());
            assert!(resolve_transcribe_runner_for_os("vulkan", Some(OsStr::new("x")), os).is_err());
            assert!(resolve_transcribe_runner_for_os("cuda", None, os).is_err());
        }

        // macOS stays strictly CPU-only.
        assert_eq!(
            resolve_transcribe_runner_for_os("auto", None, "macos").unwrap(),
            TranscribeRunnerSelection::Cpu
        );
        assert_eq!(
            resolve_transcribe_runner_for_os("auto", Some(OsStr::new("")), "macos").unwrap(),
            TranscribeRunnerSelection::Cpu
        );
        assert_eq!(
            resolve_transcribe_runner_for_os("cpu", Some(OsStr::new("0")), "macos").unwrap(),
            TranscribeRunnerSelection::Cpu
        );
        let mac_env_err =
            resolve_transcribe_runner_for_os("auto", Some(OsStr::new("0")), "macos").unwrap_err();
        assert!(
            mac_env_err.contains("macOS") && mac_env_err.contains("CPU-only"),
            "{mac_env_err}"
        );
        let mac_cfg_err = resolve_transcribe_runner_for_os("vulkan", None, "macos").unwrap_err();
        assert!(
            mac_cfg_err.contains("macOS") && mac_cfg_err.contains("CPU-only"),
            "{mac_cfg_err}"
        );
    }
}
