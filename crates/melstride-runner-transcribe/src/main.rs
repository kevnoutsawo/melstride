//! `melstride-runner-transcribe` — subprocess ASR runner powered by `transcribe.cpp`.
//!
//! Speaks the `melstride_core::runner` length-prefixed pipe protocol over stdin/stdout;
//! diagnostic logs go exclusively to stderr so stdout carries only frames.
//!
//! Architecture (docs/RUNNER.md D5):
//! - Main thread (reader): reads frames from stdin, pushes `transcribe` + PCM
//!   jobs into a FIFO queue, cancels queued jobs directly (replying `cancelled`),
//!   and signals the running job's [`CancelSignal`] on `cancel` or stdin EOF.
//! - Compute thread: owns the loaded `Model` and single `Session`, pops jobs
//!   one at a time, resets the cancel signal before each run, and writes JSON
//!   responses through a mutex-guarded buffered stdout.

use std::collections::VecDeque;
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
    FrameError, FrameKind, FramePipe, PROTOCOL_VERSION, ReadyMessage, ReadyOk, RunnerError,
    RunnerErrorKind, RunnerRequest, RunnerResponse, RunnerTimings, TranscribeOk, claim_frame_pipe,
    read_frame, read_frame_header, write_json,
};
use transcribe_cpp::{
    Backend, CancelToken, Device, DeviceType, Error as TranscribeError, Model, ModelOptions,
    RunOptions, Session, SessionOptions, TimestampKind, Transcript, backend_available, devices,
};

const SAMPLE_RATE: f32 = 16_000.0;

/// Read the next frame, decoding a PCM payload straight into its sample buffer.
///
/// Other frame kinds are drained and returned with no samples. A PCM payload whose
/// length is not a multiple of 4 is also drained before `InvalidPcmLength` is
/// returned, so the stream stays aligned on the next frame.
fn read_pcm_frame(r: &mut impl Read) -> Result<Option<(FrameKind, Vec<f32>)>, FrameError> {
    let Some((kind, len)) = read_frame_header(r)? else {
        return Ok(None);
    };
    if kind != FrameKind::Pcm || !len.is_multiple_of(4) {
        let drained = io::copy(&mut r.by_ref().take(len as u64), &mut io::sink())?;
        if drained != len as u64 {
            return Err(FrameError::UnexpectedEof);
        }
        return if kind == FrameKind::Pcm {
            Err(FrameError::InvalidPcmLength(len))
        } else {
            Ok(Some((kind, Vec::new())))
        };
    }

    // `len` is already capped by the header validation, so this allocation is bounded.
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

struct Job {
    id: u64,
    language: Option<String>,
    pcm: Vec<f32>,
}

struct QueueState {
    queue: VecDeque<Job>,
    running_id: Option<u64>,
    closed: bool,
}

/// Model-specific `transcribe.cpp` adapter (loads Parakeet GGUF, Whisper `.bin`,
/// etc. and carries runtime capability metadata for the shared execution loop).
struct TranscribeAdapter {
    // Held so `Session` stays bound to its loaded weights.
    _model: Model,
    session: Session,
    can_force_language: bool,
    single_language: Option<String>,
}

impl TranscribeAdapter {
    fn run(&mut self, job: &Job) -> RunnerResponse {
        // transcribe.cpp expects `None` for auto-detection; passing `"auto"` fails
        // `accepts_language` on architectures that do not declare it as an alias.
        let lang_hint = job
            .language
            .as_deref()
            .map(str::trim)
            .filter(|l| !l.is_empty() && !l.eq_ignore_ascii_case("auto"))
            .map(str::to_string);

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
}

enum Engine {
    Real(TranscribeAdapter),
    #[cfg(debug_assertions)]
    Fake {
        delay_ms: u64,
        ignore_cancel: bool,
        crash_after: Option<u64>,
        garbage_after: Option<u64>,
        panic_after: Option<u64>,
        print_stdout: bool,
        can_force_language: bool,
        detect_language: String,
        handled: u64,
    },
}

impl Engine {
    fn run(&mut self, job: &Job, _cancel: &CancelSignal) -> RunnerResponse {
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
    job: &Job,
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

/// Choose a GPU device index if one fits `1.2 * model_size_bytes`.
fn pick_fitting_gpu_index<'a>(
    candidates: impl IntoIterator<Item = (usize, &'a Device)>,
    needed_bytes: u64,
) -> Option<usize> {
    candidates
        .into_iter()
        .filter(|(_, d)| d.memory_free >= needed_bytes)
        .max_by_key(|(_, d)| d.memory_free)
        .map(|(idx, _)| idx)
}

/// Build `ModelOptions` for the requested backend, checking GPU free memory
/// against 1.2x the model file size so VRAM never spills (D5).
fn choose_model_options(
    backend: BackendArg,
    model_size_bytes: u64,
) -> Result<(ModelOptions, Option<u64>), String> {
    let needed = required_vram_bytes(model_size_bytes);
    let need_mb = needed / (1024 * 1024);

    match backend {
        BackendArg::Cpu => Ok((
            ModelOptions {
                backend: Backend::Cpu,
                ..Default::default()
            },
            None,
        )),
        BackendArg::Auto => {
            let devs = devices();
            let gpus: Vec<(usize, &Device)> = devs
                .iter()
                .enumerate()
                .filter(|(_, d)| matches!(d.device_type, DeviceType::Gpu | DeviceType::Igpu))
                .collect();
            if gpus.is_empty() {
                return Ok((
                    ModelOptions {
                        backend: Backend::Cpu,
                        ..Default::default()
                    },
                    None,
                ));
            }
            if let Some(idx) = pick_fitting_gpu_index(gpus.iter().copied(), needed) {
                let dev = devs[idx].clone();
                let before_free = dev.memory_free;
                return Ok((
                    ModelOptions {
                        backend: Backend::Auto,
                        device: Some(dev),
                        ..Default::default()
                    },
                    Some(before_free),
                ));
            }
            let max_free_mb =
                gpus.iter().map(|(_, d)| d.memory_free).max().unwrap_or(0) / (1024 * 1024);
            eprintln!(
                "runner: GPU free memory ({max_free_mb} MB) < 1.2x model size ({need_mb} MB); loading on CPU"
            );
            Ok((
                ModelOptions {
                    backend: Backend::Cpu,
                    ..Default::default()
                },
                None,
            ))
        }
        BackendArg::Vulkan => {
            if !backend_available(Backend::Vulkan) {
                return Err(
                    "vulkan backend requested, but no Vulkan device is available in this build"
                        .into(),
                );
            }
            let devs = devices();
            let vk_devs: Vec<(usize, &Device)> = devs
                .iter()
                .enumerate()
                .filter(|(_, d)| d.kind.eq_ignore_ascii_case("vulkan"))
                .collect();
            if let Some(idx) = pick_fitting_gpu_index(vk_devs.iter().copied(), needed) {
                let dev = devs[idx].clone();
                let before_free = dev.memory_free;
                return Ok((
                    ModelOptions {
                        backend: Backend::Vulkan,
                        device: Some(dev),
                        ..Default::default()
                    },
                    Some(before_free),
                ));
            }
            let max_free_mb = vk_devs
                .iter()
                .map(|(_, d)| d.memory_free)
                .max()
                .unwrap_or(0)
                / (1024 * 1024);
            eprintln!(
                "runner: Vulkan free memory ({max_free_mb} MB) < 1.2x model size ({need_mb} MB); loading on CPU"
            );
            Ok((
                ModelOptions {
                    backend: Backend::Cpu,
                    ..Default::default()
                },
                None,
            ))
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
    let meta = std::fs::metadata(model_path)
        .map_err(|e| format!("cannot read model {}: {e}", model_path.display()))?;
    let (model_opts, gpu_free_before) = choose_model_options(args.backend, meta.len())?;

    let load_start = Instant::now();
    let model = Model::load_with(model_path, &model_opts)
        .map_err(|e| format!("failed to load model {}: {e}", model_path.display()))?;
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

    let backend = model.backend().to_ascii_lowercase();
    let device_info = model.device().ok();
    let device = device_info
        .as_ref()
        .map(|d| {
            if !d.description.is_empty() {
                d.description.clone()
            } else {
                d.name.clone()
            }
        })
        .unwrap_or_else(|| backend.clone());

    let vram_mb = match (gpu_free_before, device_info.as_ref()) {
        (Some(before), Some(dev)) if backend != "cpu" => {
            before.saturating_sub(dev.memory_free) / (1024 * 1024)
        }
        _ => 0,
    };

    let can_force_language =
        supports_forced_language(&arch, &caps.languages, caps.supports_language_detect);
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
        load_ms,
        warmup_ms,
        rss_mb: read_rss_mb(),
        vram_mb,
    };
    let engine = Engine::Real(TranscribeAdapter {
        _model: model,
        session,
        can_force_language,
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
        let backend = match args.backend {
            BackendArg::Auto | BackendArg::Cpu => "cpu",
            BackendArg::Vulkan => "vulkan",
        };
        let can_force_language = !args.fake_no_force_language;
        let detect_language = args
            .fake_detect_language
            .clone()
            .unwrap_or_else(|| "en".to_string());
        let ready = ReadyOk {
            protocol: args.fake_protocol,
            variant: "fake".into(),
            backend: backend.into(),
            device: "fake-device".into(),
            threads: args.threads,
            languages: Vec::new(),
            can_force_language,
            load_ms: 0.0,
            warmup_ms: 0.0,
            rss_mb: read_rss_mb(),
            vram_mb: 0,
        };
        let engine = Engine::Fake {
            delay_ms: args.fake_delay_ms,
            ignore_cancel: args.fake_ignore_cancel,
            crash_after: args.fake_crash_after,
            garbage_after: args.fake_garbage_after,
            panic_after: args.fake_panic_after,
            print_stdout: args.fake_print_stdout,
            can_force_language,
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

fn send_response(stdout: &Mutex<BufWriter<FramePipe>>, resp: &RunnerResponse) {
    let mut out = stdout.lock().unwrap_or_else(|e| e.into_inner());
    if let Err(e) = write_json(&mut *out, resp) {
        // Parent closing stdout during shutdown is expected; log other I/O errors.
        if !matches!(&e, FrameError::Io(io_err) if io_err.kind() == io::ErrorKind::BrokenPipe) {
            eprintln!("runner: failed to write response: {e}");
        }
    }
}

#[cfg(debug_assertions)]
fn send_garbage_frame(stdout: &Mutex<BufWriter<FramePipe>>) {
    let mut out = stdout.lock().unwrap_or_else(|e| e.into_inner());
    // 5-byte header (len = 1, unknown kind = 0xFF) + 1-byte payload.
    let frame = [1u8, 0, 0, 0, 0xFF, 0x00];
    let _ = out.write_all(&frame);
    let _ = out.flush();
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
                    st.running_id = Some(job.id);
                    cancel.reset();
                    break job;
                }
                if st.closed {
                    return;
                }
                st = cvar.wait(st).unwrap_or_else(|e| e.into_inner());
            }
        };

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
        if let Err(e) = write_json(&mut *out, &ReadyMessage::Ok(ready)) {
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
                        st.queue.push_back(Job { id, language, pcm });
                        cvar.notify_one();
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
                            let (lock, _) = &*shared;
                            let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
                            if st.running_id == Some(id) {
                                cancel.cancel();
                                false
                            } else if let Some(pos) = st.queue.iter().position(|j| j.id == id) {
                                st.queue.remove(pos);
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
                                    error: RunnerError {
                                        kind: RunnerErrorKind::Cancelled,
                                        message: "cancelled".into(),
                                    },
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
}
