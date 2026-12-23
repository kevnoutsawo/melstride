//! `melstride-runner-llama` — subprocess GGUF chat runner powered by `llama.cpp`.
//!
//! Speaks the `melstride_core::runner` length-prefixed pipe protocol over stdin/stdout;
//! diagnostic logs go exclusively to stderr so stdout carries only frames.
//!
//! Architecture (docs/RUNNER.md D5, Slice 3):
//! - Main thread (reader): reads JSON frames from stdin, pushes `chat` jobs into
//!   a FIFO queue, cancels queued jobs directly (replying `cancelled`), and
//!   signals the running job's [`CancelSignal`] on `cancel` or stdin EOF.
//! - Compute thread: owns the loaded `LlamaModel` (when compiled with `--features
//!   llama-cpp`), pops jobs one at a time, resets the cancel signal under the
//!   queue lock before each run, and streams `ChatRunnerResponse::Delta` frames
//!   followed by one terminal `Done` or `Err` frame through buffered stdout.

use std::collections::VecDeque;
use std::io::{self, BufReader, BufWriter, Write};
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
#[cfg(debug_assertions)]
use std::time::Duration;

use clap::{Parser, ValueEnum};
use melstride_core::capability::ChatMessage;
use melstride_core::runner::{
    ChatDone, ChatRunnerResponse, ChatRunnerTimings, FrameError, FrameKind, PROTOCOL_VERSION,
    ReadyMessage, ReadyOk, RunnerError, RunnerErrorKind, RunnerRequest, read_frame, write_json,
};

const DEFAULT_CTX_SIZE: u32 = 4096;
const DEFAULT_MAX_TOKENS: u32 = 512;

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum BackendArg {
    Auto,
    Cpu,
    Vulkan,
}

#[derive(Parser, Debug)]
#[command(
    name = "melstride-runner-llama",
    version,
    about = "Melstride GGUF chat subprocess runner (llama.cpp)"
)]
struct Args {
    /// Path to the GGUF model file.
    #[arg(long)]
    model: Option<PathBuf>,

    /// CPU thread count (0 = auto available parallelism).
    #[arg(long, default_value_t = 0)]
    threads: u32,

    /// Compute backend selection.
    #[arg(long, value_enum, default_value_t = BackendArg::Auto)]
    backend: BackendArg,

    /// Context window size in tokens.
    #[arg(long, default_value_t = DEFAULT_CTX_SIZE)]
    ctx_size: u32,

    /// Debug-only fake mode for lifecycle tests (skips loading a GGUF model).
    #[cfg(debug_assertions)]
    #[arg(long)]
    fake: bool,

    /// Debug-only artificial prefill delay per fake request, in milliseconds.
    #[cfg(debug_assertions)]
    #[arg(long, default_value_t = 0)]
    fake_delay_ms: u64,

    /// Debug-only artificial delay before each fake token delta, in milliseconds.
    #[cfg(debug_assertions)]
    #[arg(long, default_value_t = 0)]
    fake_token_delay_ms: u64,

    /// Debug-only: abort the runner on the Nth request (1-based) before replying.
    #[cfg(debug_assertions)]
    #[arg(long)]
    fake_crash_after: Option<u64>,

    /// Debug-only: emit one delta frame then abort mid-stream.
    #[cfg(debug_assertions)]
    #[arg(long)]
    fake_crash_mid_stream: bool,

    /// Debug-only: override the protocol version reported in `ready`.
    #[cfg(debug_assertions)]
    #[arg(long, default_value_t = PROTOCOL_VERSION)]
    fake_protocol: u32,

    /// Debug-only: ignore `cancel` during fake delays to simulate a hung runner.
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
}

/// Shared cancellation primitive checked between prefill batches and decode tokens,
/// plus an interruptible wait for debug `--fake-delay-ms`.
#[derive(Clone)]
struct CancelSignal {
    flag: Arc<AtomicBool>,
    wake: Arc<(Mutex<bool>, Condvar)>,
}

impl CancelSignal {
    fn new() -> Self {
        Self {
            flag: Arc::new(AtomicBool::new(false)),
            wake: Arc::new((Mutex::new(false), Condvar::new())),
        }
    }

    fn cancel(&self) {
        self.flag.store(true, Ordering::Release);
        let (lock, cvar) = &*self.wake;
        let mut cancelled = lock.lock().unwrap_or_else(|e| e.into_inner());
        *cancelled = true;
        cvar.notify_all();
    }

    fn reset(&self) {
        self.flag.store(false, Ordering::Release);
        let (lock, _) = &*self.wake;
        let mut cancelled = lock.lock().unwrap_or_else(|e| e.into_inner());
        *cancelled = false;
    }

    fn is_cancelled(&self) -> bool {
        self.flag.load(Ordering::Acquire)
    }

    #[cfg(debug_assertions)]
    fn sleep_cancellable(&self, duration: Duration) -> bool {
        if duration.is_zero() {
            return self.is_cancelled();
        }
        let deadline = std::time::Instant::now() + duration;
        let (lock, cvar) = &*self.wake;
        let mut cancelled = lock.lock().unwrap_or_else(|e| e.into_inner());
        while !*cancelled {
            let rem = deadline.saturating_duration_since(std::time::Instant::now());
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
    messages: Vec<ChatMessage>,
    max_tokens: Option<u32>,
    temperature: Option<f32>,
}

struct QueueState {
    queue: VecDeque<Job>,
    running_id: Option<u64>,
    closed: bool,
}

/// Incremental UTF-8 decoder for byte-level BPE token pieces that may split a
/// multi-byte UTF-8 codepoint across adjacent generated tokens.
#[derive(Default)]
struct Utf8StreamDecoder {
    pending: Vec<u8>,
}

impl Utf8StreamDecoder {
    fn push(&mut self, bytes: &[u8]) -> String {
        if bytes.is_empty() {
            return String::new();
        }
        self.pending.extend_from_slice(bytes);
        let mut out = String::new();
        loop {
            match std::str::from_utf8(&self.pending) {
                Ok(valid) => {
                    out.push_str(valid);
                    self.pending.clear();
                    break;
                }
                Err(err) => {
                    let valid_up_to = err.valid_up_to();
                    if valid_up_to > 0 {
                        // SAFETY: `from_utf8` verified `0..valid_up_to` is valid UTF-8.
                        let prefix =
                            unsafe { std::str::from_utf8_unchecked(&self.pending[..valid_up_to]) };
                        out.push_str(prefix);
                        self.pending.drain(..valid_up_to);
                    }
                    match err.error_len() {
                        Some(bad_len) => {
                            out.push('\u{FFFD}');
                            self.pending.drain(..bad_len);
                        }
                        None => {
                            // Trailing incomplete UTF-8 sequence (1..=3 bytes); await next token.
                            break;
                        }
                    }
                }
            }
        }
        out
    }

    fn finish(&mut self) -> String {
        if self.pending.is_empty() {
            String::new()
        } else {
            self.pending.clear();
            "\u{FFFD}".to_string()
        }
    }
}

/// Fallback ChatML prompt formatter used when a GGUF file embeds no
/// `tokenizer.chat_template` metadata.
fn format_chatml_fallback(messages: &[ChatMessage]) -> String {
    let mut prompt = String::new();
    for msg in messages {
        prompt.push_str("<|im_start|>");
        prompt.push_str(msg.role.as_str());
        prompt.push('\n');
        prompt.push_str(&msg.content);
        prompt.push_str("<|im_end|>\n");
    }
    prompt.push_str("<|im_start|>assistant\n");
    prompt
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

fn read_cpu_device_name() -> String {
    #[cfg(target_os = "linux")]
    {
        if let Ok(cpuinfo) = std::fs::read_to_string("/proc/cpuinfo") {
            for line in cpuinfo.lines() {
                if let Some((k, v)) = line.split_once(':')
                    && k.trim() == "model name"
                {
                    let name = v.trim();
                    if !name.is_empty() {
                        return name.to_string();
                    }
                }
            }
        }
        "cpu".to_string()
    }
    #[cfg(not(target_os = "linux"))]
    {
        "cpu".to_string()
    }
}

fn cancelled_error() -> RunnerError {
    RunnerError {
        kind: RunnerErrorKind::Cancelled,
        message: "cancelled".into(),
    }
}

#[cfg(unix)]
type FramePipe = std::fs::File;
#[cfg(not(unix))]
type FramePipe = io::Stdout;

/// Duplicate fd 1 into a private descriptor for length-prefixed frames and
/// redirect fd 1 to fd 2 so stray stdout output from native `llama.cpp` / `ggml`
/// code lands on stderr instead of corrupting the frame pipe.
#[cfg(unix)]
fn claim_frame_pipe() -> io::Result<FramePipe> {
    use std::os::fd::AsFd;
    let owned = io::stdout().as_fd().try_clone_to_owned()?;
    // SAFETY: fd 1 (stdout) and fd 2 (stderr) are standard descriptors;
    // `dup2(2, 1)` atomically redirects fd 1 to stderr while `owned` keeps
    // pointing at the original parent-connected stdout pipe.
    if unsafe { libc::dup2(2, 1) } < 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(std::fs::File::from(owned))
}

#[cfg(not(unix))]
fn claim_frame_pipe() -> io::Result<FramePipe> {
    Ok(io::stdout())
}

/// Write one chat response frame. Returns `false` if the parent closed the pipe.
fn send_chat_frame(stdout: &Mutex<BufWriter<FramePipe>>, resp: &ChatRunnerResponse) -> bool {
    let mut out = stdout.lock().unwrap_or_else(|e| e.into_inner());
    match write_json(&mut *out, resp) {
        Ok(()) => true,
        Err(FrameError::Io(io_err)) if io_err.kind() == io::ErrorKind::BrokenPipe => false,
        Err(e) => {
            eprintln!("runner: failed to write chat frame: {e}");
            false
        }
    }
}

#[cfg(debug_assertions)]
fn send_garbage_frame(stdout: &Mutex<BufWriter<FramePipe>>) {
    let mut out = stdout.lock().unwrap_or_else(|e| e.into_inner());
    let frame = [1u8, 0, 0, 0, 0xFF, 0x00];
    let _ = out.write_all(&frame);
    let _ = out.flush();
}

#[cfg(feature = "llama-cpp")]
mod real {
    use std::num::NonZeroU32;
    use std::path::Path;
    use std::sync::Mutex;
    use std::time::Instant;

    use llama_cpp_2::context::params::LlamaContextParams;
    use llama_cpp_2::llama_backend::LlamaBackend;
    use llama_cpp_2::llama_batch::LlamaBatch;
    use llama_cpp_2::model::params::LlamaModelParams;
    use llama_cpp_2::model::{AddBos, LlamaChatMessage, LlamaModel};
    use llama_cpp_2::sampling::LlamaSampler;
    use melstride_core::capability::ChatMessage;
    use melstride_core::runner::{
        ChatDone, ChatRunnerResponse, ChatRunnerTimings, PROTOCOL_VERSION, ReadyOk, RunnerError,
        RunnerErrorKind,
    };

    use super::{
        Args, BackendArg, CancelSignal, DEFAULT_MAX_TOKENS, FramePipe, Job, Utf8StreamDecoder,
        cancelled_error, format_chatml_fallback, read_cpu_device_name, read_rss_mb,
        send_chat_frame,
    };

    const PREFILL_BATCH: usize = 256;
    const DEFAULT_TEMPERATURE: f32 = 0.7;
    const SAMPLER_SEED: u32 = 0x4d45_4c53;

    pub(super) struct LlamaAdapter {
        model: LlamaModel,
        backend: LlamaBackend,
        n_ctx: u32,
        n_threads: i32,
    }

    pub(super) fn load(model_path: &Path, args: &Args) -> Result<(LlamaAdapter, ReadyOk), String> {
        let _meta = std::fs::metadata(model_path)
            .map_err(|e| format!("cannot read model {}: {e}", model_path.display()))?;
        if args.ctx_size < 64 {
            return Err(format!(
                "--ctx-size must be at least 64 tokens (got {})",
                args.ctx_size
            ));
        }

        // ponytail: CPU-only llama-cpp-2 build in slice 3; when GPU offload
        // features are enabled in Phase 5 packaging, inspect free device VRAM
        // against 1.2x model size before offloading layers.
        match args.backend {
            BackendArg::Auto | BackendArg::Cpu => {}
            BackendArg::Vulkan => {
                return Err(
                    "vulkan backend requested, but Vulkan offload is not enabled in this build"
                        .into(),
                );
            }
        }

        let effective_threads = if args.threads > 0 {
            args.threads
        } else {
            std::thread::available_parallelism()
                .map(|n| n.get() as u32)
                .unwrap_or(4)
        };
        let n_threads = i32::try_from(effective_threads).unwrap_or(4).max(1);

        let load_start = Instant::now();
        let backend = LlamaBackend::init()
            .map_err(|e| format!("failed to initialize llama.cpp backend: {e}"))?;
        let model_params = LlamaModelParams::default().with_n_gpu_layers(0);
        let model = LlamaModel::load_from_file(&backend, model_path, &model_params)
            .map_err(|e| format!("failed to load model {}: {e}", model_path.display()))?;
        let load_ms = load_start.elapsed().as_secs_f64() * 1000.0;

        // Rule 3 warm-up: run a 1-token BOS decode so mmapped weight pages and
        // ggml threadpool buffers are initialized before `ready` is reported.
        let warmup_start = Instant::now();
        {
            let warmup_ctx_params = LlamaContextParams::default()
                .with_n_ctx(NonZeroU32::new(64))
                .with_n_batch(8)
                .with_n_threads(n_threads)
                .with_n_threads_batch(n_threads);
            let mut warmup_ctx = model
                .new_context(&backend, warmup_ctx_params)
                .map_err(|e| format!("failed to create warm-up context: {e}"))?;
            let mut batch = LlamaBatch::new(8, 1);
            batch
                .add(model.token_bos(), 0, &[0], true)
                .map_err(|e| format!("warm-up batch failed: {e}"))?;
            warmup_ctx
                .decode(&mut batch)
                .map_err(|e| format!("warm-up decode failed: {e}"))?;
        }
        let warmup_ms = warmup_start.elapsed().as_secs_f64() * 1000.0;

        let variant = model_path
            .file_stem()
            .and_then(|s| s.to_str())
            .filter(|s| !s.is_empty())
            .unwrap_or("gguf")
            .to_string();

        let ready = ReadyOk {
            protocol: PROTOCOL_VERSION,
            variant,
            backend: "cpu".into(),
            device: read_cpu_device_name(),
            threads: effective_threads,
            languages: Vec::new(),
            can_force_language: false,
            load_ms,
            warmup_ms,
            rss_mb: read_rss_mb(),
            vram_mb: 0,
        };

        let adapter = LlamaAdapter {
            model,
            backend,
            n_ctx: args.ctx_size,
            n_threads,
        };
        Ok((adapter, ready))
    }

    impl LlamaAdapter {
        fn format_prompt(&self, messages: &[ChatMessage]) -> Result<String, RunnerError> {
            for m in messages {
                if m.content.contains('\0') {
                    return Err(RunnerError {
                        kind: RunnerErrorKind::InvalidInput,
                        message: "chat message content must not contain NUL bytes".into(),
                    });
                }
            }
            match self.model.chat_template(None) {
                Ok(tmpl) => {
                    let mut llama_msgs = Vec::with_capacity(messages.len());
                    for m in messages {
                        let msg =
                            LlamaChatMessage::new(m.role.as_str().to_string(), m.content.clone())
                                .map_err(|e| RunnerError {
                                kind: RunnerErrorKind::InvalidInput,
                                message: format!("invalid chat message: {e}"),
                            })?;
                        llama_msgs.push(msg);
                    }
                    self.model
                        .apply_chat_template(&tmpl, &llama_msgs, true)
                        .map_err(|e| RunnerError {
                            kind: RunnerErrorKind::Inference,
                            message: format!("failed to apply model chat template: {e}"),
                        })
                }
                Err(_) => Ok(format_chatml_fallback(messages)),
            }
        }

        pub(super) fn run(
            &mut self,
            job: &Job,
            cancel: &CancelSignal,
            stdout: &Mutex<std::io::BufWriter<FramePipe>>,
        ) {
            if let Err(error) = self.run_inner(job, cancel, stdout) {
                let _ = send_chat_frame(stdout, &ChatRunnerResponse::Err { id: job.id, error });
            }
        }

        fn run_inner(
            &mut self,
            job: &Job,
            cancel: &CancelSignal,
            stdout: &Mutex<std::io::BufWriter<FramePipe>>,
        ) -> Result<(), RunnerError> {
            if job.messages.is_empty() {
                return Err(RunnerError {
                    kind: RunnerErrorKind::InvalidInput,
                    message: "messages must not be empty".into(),
                });
            }
            if cancel.is_cancelled() {
                return Err(cancelled_error());
            }

            let prompt = self.format_prompt(&job.messages)?;
            let mut tokens = self
                .model
                .str_to_token(&prompt, AddBos::Always)
                .map_err(|e| RunnerError {
                    kind: RunnerErrorKind::InvalidInput,
                    message: format!("tokenization failed: {e}"),
                })?;

            let bos = self.model.token_bos();
            if tokens.len() >= 2 && tokens[0] == bos && tokens[1] == bos {
                tokens.remove(0);
            }
            if tokens.is_empty() {
                tokens.push(bos);
            }

            let n_ctx_usize = self.n_ctx as usize;
            if tokens.len() >= n_ctx_usize {
                return Err(RunnerError {
                    kind: RunnerErrorKind::InvalidInput,
                    message: format!(
                        "prompt too long ({} tokens; context window is {} tokens)",
                        tokens.len(),
                        self.n_ctx
                    ),
                });
            }

            // ponytail: allocates a fresh KV context per request so multi-client
            // requests never leak KV/recurrent state across turns; reuse a cleared
            // context or prefix cache if per-request context allocation shows up in bench.
            let n_batch = (PREFILL_BATCH as u32).min(self.n_ctx);
            let ctx_params = LlamaContextParams::default()
                .with_n_ctx(NonZeroU32::new(self.n_ctx))
                .with_n_batch(n_batch)
                .with_n_threads(self.n_threads)
                .with_n_threads_batch(self.n_threads);
            let mut ctx = self
                .model
                .new_context(&self.backend, ctx_params)
                .map_err(|e| RunnerError {
                    kind: RunnerErrorKind::Inference,
                    message: format!("failed to create llama.cpp context: {e}"),
                })?;

            let mut batch = LlamaBatch::new(n_batch as usize, 1);
            let prefill_start = Instant::now();
            let last_prompt_idx = tokens.len() - 1;
            let mut offset = 0usize;
            for chunk in tokens.chunks(n_batch as usize) {
                if cancel.is_cancelled() {
                    return Err(cancelled_error());
                }
                batch.clear();
                for (i, &tok) in chunk.iter().enumerate() {
                    let pos = offset + i;
                    let want_logits = pos == last_prompt_idx;
                    batch
                        .add(tok, pos as i32, &[0], want_logits)
                        .map_err(|e| RunnerError {
                            kind: RunnerErrorKind::Inference,
                            message: format!("failed to add prompt token to batch: {e}"),
                        })?;
                }
                ctx.decode(&mut batch).map_err(|e| RunnerError {
                    kind: RunnerErrorKind::Inference,
                    message: format!("prompt decode failed: {e}"),
                })?;
                offset += chunk.len();
            }
            let prompt_ms = prefill_start.elapsed().as_secs_f64() * 1000.0;

            if cancel.is_cancelled() {
                return Err(cancelled_error());
            }

            let available_ctx = (n_ctx_usize - tokens.len()) as u32;
            let max_gen = job
                .max_tokens
                .unwrap_or(DEFAULT_MAX_TOKENS)
                .min(available_ctx);

            let temp = job.temperature.unwrap_or(DEFAULT_TEMPERATURE);
            let mut sampler = if temp <= 0.0 {
                LlamaSampler::greedy()
            } else {
                LlamaSampler::chain_simple([
                    LlamaSampler::temp(temp),
                    LlamaSampler::top_p(0.95, 1),
                    LlamaSampler::dist(SAMPLER_SEED),
                ])
            };

            let decode_start = Instant::now();
            let mut decoder = Utf8StreamDecoder::default();
            let mut completion_tokens = 0u32;

            for (n_decoded, step) in (tokens.len()..).zip(0..max_gen) {
                if cancel.is_cancelled() {
                    return Err(cancelled_error());
                }

                let new_token = sampler.sample(&ctx, -1);
                if self.model.is_eog_token(new_token) {
                    break;
                }

                let piece_bytes = self
                    .model
                    .token_to_piece_bytes(new_token, 512, false, None)
                    .map_err(|e| RunnerError {
                        kind: RunnerErrorKind::Inference,
                        message: format!("token detokenization failed: {e}"),
                    })?;
                completion_tokens += 1;

                let delta = decoder.push(&piece_bytes);
                if !delta.is_empty()
                    && !send_chat_frame(stdout, &ChatRunnerResponse::Delta { id: job.id, delta })
                {
                    return Ok(());
                }

                if step + 1 >= max_gen {
                    break;
                }
                if cancel.is_cancelled() {
                    return Err(cancelled_error());
                }

                batch.clear();
                batch
                    .add(new_token, n_decoded as i32, &[0], true)
                    .map_err(|e| RunnerError {
                        kind: RunnerErrorKind::Inference,
                        message: format!("failed to add generated token: {e}"),
                    })?;
                ctx.decode(&mut batch).map_err(|e| RunnerError {
                    kind: RunnerErrorKind::Inference,
                    message: format!("token decode failed: {e}"),
                })?;
            }

            let trailing = decoder.finish();
            if !trailing.is_empty()
                && !send_chat_frame(
                    stdout,
                    &ChatRunnerResponse::Delta {
                        id: job.id,
                        delta: trailing,
                    },
                )
            {
                return Ok(());
            }

            let decode_ms = decode_start.elapsed().as_secs_f64() * 1000.0;
            let _ = send_chat_frame(
                stdout,
                &ChatRunnerResponse::Done {
                    id: job.id,
                    summary: ChatDone {
                        prompt_tokens: tokens.len() as u32,
                        completion_tokens,
                        timings: ChatRunnerTimings {
                            prompt_ms,
                            decode_ms,
                        },
                    },
                },
            );
            Ok(())
        }
    }
}

enum Engine {
    #[cfg(feature = "llama-cpp")]
    Real(real::LlamaAdapter),
    #[cfg(debug_assertions)]
    Fake {
        delay_ms: u64,
        token_delay_ms: u64,
        ignore_cancel: bool,
        crash_after: Option<u64>,
        crash_mid_stream: bool,
        garbage_after: Option<u64>,
        panic_after: Option<u64>,
        print_stdout: bool,
        ctx_size: u32,
        handled: u64,
    },
    #[cfg(not(any(feature = "llama-cpp", debug_assertions)))]
    Unavailable,
}

impl Engine {
    fn run(&mut self, job: &Job, cancel: &CancelSignal, stdout: &Mutex<BufWriter<FramePipe>>) {
        match self {
            #[cfg(feature = "llama-cpp")]
            Engine::Real(adapter) => adapter.run(job, cancel, stdout),
            #[cfg(debug_assertions)]
            Engine::Fake {
                delay_ms,
                token_delay_ms,
                ignore_cancel,
                crash_after,
                crash_mid_stream,
                garbage_after,
                panic_after,
                print_stdout,
                ctx_size,
                handled,
            } => {
                *handled += 1;
                if garbage_after.is_some_and(|n| *handled > n) {
                    send_garbage_frame(stdout);
                    return;
                }
                run_fake(
                    *delay_ms,
                    *token_delay_ms,
                    *ignore_cancel,
                    *crash_after,
                    *crash_mid_stream,
                    *panic_after,
                    *print_stdout,
                    *ctx_size,
                    *handled,
                    job,
                    cancel,
                    stdout,
                );
            }
            #[cfg(not(any(feature = "llama-cpp", debug_assertions)))]
            Engine::Unavailable => {
                let _ = (job, cancel, stdout);
            }
        }
    }
}

#[cfg(debug_assertions)]
#[allow(clippy::too_many_arguments)]
fn run_fake(
    delay_ms: u64,
    token_delay_ms: u64,
    ignore_cancel: bool,
    crash_after: Option<u64>,
    crash_mid_stream: bool,
    panic_after: Option<u64>,
    print_stdout: bool,
    ctx_size: u32,
    handled: u64,
    job: &Job,
    cancel: &CancelSignal,
    stdout: &Mutex<BufWriter<FramePipe>>,
) {
    if print_stdout {
        println!(
            "stray stdout noise before chat request #{handled} (id={})",
            job.id
        );
        let _ = io::stdout().flush();
    }
    if panic_after.is_some_and(|n| handled > n) {
        panic!(
            "fake llama runner: deliberate panic on request #{handled} (id={})",
            job.id
        );
    }
    if crash_after.is_some_and(|n| handled >= n) {
        eprintln!(
            "fake llama runner: deliberate crash on request #{handled} (id={})",
            job.id
        );
        let _ = io::stderr().flush();
        std::process::abort();
    }
    if job.messages.is_empty() {
        let _ = send_chat_frame(
            stdout,
            &ChatRunnerResponse::Err {
                id: job.id,
                error: RunnerError {
                    kind: RunnerErrorKind::InvalidInput,
                    message: "messages must not be empty".into(),
                },
            },
        );
        return;
    }

    let formatted = format_chatml_fallback(&job.messages);
    let prompt_tokens = (formatted.split_whitespace().count() as u32).max(1);
    if prompt_tokens >= ctx_size {
        let _ = send_chat_frame(
            stdout,
            &ChatRunnerResponse::Err {
                id: job.id,
                error: RunnerError {
                    kind: RunnerErrorKind::InvalidInput,
                    message: format!(
                        "prompt too long ({prompt_tokens} tokens; context window is {ctx_size} tokens)"
                    ),
                },
            },
        );
        return;
    }

    if ignore_cancel {
        std::thread::sleep(Duration::from_millis(delay_ms));
    } else if cancel.sleep_cancellable(Duration::from_millis(delay_ms)) {
        let _ = send_chat_frame(
            stdout,
            &ChatRunnerResponse::Err {
                id: job.id,
                error: cancelled_error(),
            },
        );
        return;
    }

    let last_user = job
        .messages
        .iter()
        .rfind(|m| m.role == melstride_core::capability::ChatRole::User)
        .map(|m| m.content.trim())
        .filter(|s| !s.is_empty())
        .unwrap_or("ok");
    let reply = format!("fake chat: {last_user}");
    let pieces = split_fake_tokens(&reply);
    let max_gen = job.max_tokens.unwrap_or(DEFAULT_MAX_TOKENS) as usize;
    let _temp = job.temperature;

    let mut decoder = Utf8StreamDecoder::default();
    let mut emitted = 0u32;
    for piece in pieces.into_iter().take(max_gen) {
        if ignore_cancel {
            std::thread::sleep(Duration::from_millis(token_delay_ms));
        } else if cancel.sleep_cancellable(Duration::from_millis(token_delay_ms)) {
            let _ = send_chat_frame(
                stdout,
                &ChatRunnerResponse::Err {
                    id: job.id,
                    error: cancelled_error(),
                },
            );
            return;
        }

        let delta = decoder.push(piece.as_bytes());
        emitted += 1;
        if !delta.is_empty()
            && !send_chat_frame(stdout, &ChatRunnerResponse::Delta { id: job.id, delta })
        {
            return;
        }

        if crash_mid_stream {
            eprintln!(
                "fake llama runner: deliberate mid-stream crash on request #{handled} (id={})",
                job.id
            );
            let _ = io::stderr().flush();
            std::process::abort();
        }
    }

    let trailing = decoder.finish();
    if !trailing.is_empty() {
        let _ = send_chat_frame(
            stdout,
            &ChatRunnerResponse::Delta {
                id: job.id,
                delta: trailing,
            },
        );
    }

    let _ = send_chat_frame(
        stdout,
        &ChatRunnerResponse::Done {
            id: job.id,
            summary: ChatDone {
                prompt_tokens,
                completion_tokens: emitted,
                timings: ChatRunnerTimings {
                    prompt_ms: delay_ms as f64,
                    decode_ms: (token_delay_ms.saturating_mul(u64::from(emitted))) as f64,
                },
            },
        },
    );
}

#[cfg(debug_assertions)]
fn split_fake_tokens(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut current = String::new();
    for ch in text.chars() {
        if ch == ' ' && !current.is_empty() {
            out.push(std::mem::take(&mut current));
        }
        current.push(ch);
    }
    if !current.is_empty() {
        out.push(current);
    }
    out
}

fn init_engine(args: &Args) -> Result<(Engine, ReadyOk), String> {
    #[cfg(debug_assertions)]
    if args.fake {
        if args.fake_print_stdout {
            println!("stray stdout noise during fake llama startup");
            let _ = io::stdout().flush();
        }
        let backend = match args.backend {
            BackendArg::Auto | BackendArg::Cpu => "cpu",
            BackendArg::Vulkan => "vulkan",
        };
        let ready = ReadyOk {
            protocol: args.fake_protocol,
            variant: "fake-llama".into(),
            backend: backend.into(),
            device: "fake-device".into(),
            threads: args.threads,
            languages: Vec::new(),
            can_force_language: false,
            load_ms: 0.0,
            warmup_ms: 0.0,
            rss_mb: read_rss_mb(),
            vram_mb: 0,
        };
        let engine = Engine::Fake {
            delay_ms: args.fake_delay_ms,
            token_delay_ms: args.fake_token_delay_ms,
            ignore_cancel: args.fake_ignore_cancel,
            crash_after: args.fake_crash_after,
            crash_mid_stream: args.fake_crash_mid_stream,
            garbage_after: args.fake_garbage_after,
            panic_after: args.fake_panic_after,
            print_stdout: args.fake_print_stdout,
            ctx_size: args.ctx_size,
            handled: 0,
        };
        return Ok((engine, ready));
    }

    let model_path = args
        .model
        .as_deref()
        .ok_or_else(|| "missing required argument --model <path.gguf>".to_string())?;

    #[cfg(feature = "llama-cpp")]
    {
        let (adapter, ready) = real::load(model_path, args)?;
        Ok((Engine::Real(adapter), ready))
    }

    #[cfg(not(feature = "llama-cpp"))]
    {
        let _ = (
            model_path,
            args.threads,
            args.backend,
            args.ctx_size,
            DEFAULT_MAX_TOKENS,
            format_chatml_fallback,
            read_cpu_device_name,
            read_rss_mb,
            cancelled_error,
            Utf8StreamDecoder::default,
            Utf8StreamDecoder::push,
            Utf8StreamDecoder::finish,
        );
        #[cfg(not(debug_assertions))]
        if false {
            return Ok((
                Engine::Unavailable,
                ReadyOk {
                    protocol: PROTOCOL_VERSION,
                    variant: String::new(),
                    backend: String::new(),
                    device: String::new(),
                    threads: 0,
                    languages: Vec::new(),
                    can_force_language: false,
                    load_ms: 0.0,
                    warmup_ms: 0.0,
                    rss_mb: 0,
                    vram_mb: 0,
                },
            ));
        }
        Err(
            "melstride-runner-llama was built without the `llama-cpp` feature — \
             rebuild with `cargo build --release -p melstride-runner-llama --features llama-cpp`"
                .to_string(),
        )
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

        engine.run(&job, &cancel, &stdout);
        {
            let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
            st.running_id = None;
        }
    }
}

fn main() -> ExitCode {
    if std::env::args_os()
        .nth(1)
        .is_some_and(|arg| arg == "--probe-chat")
    {
        return if cfg!(feature = "llama-cpp") {
            ExitCode::SUCCESS
        } else {
            ExitCode::FAILURE
        };
    }
    let frame_pipe = match claim_frame_pipe() {
        Ok(pipe) => pipe,
        Err(e) => {
            eprintln!("runner: failed to isolate frame pipe on fd 1: {e}");
            return ExitCode::from(1);
        }
    };
    let default_hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        default_hook(info);
        let _ = io::stderr().flush();
        std::process::exit(101);
    }));
    let args = Args::parse();
    let stdout = Arc::new(Mutex::new(BufWriter::new(frame_pipe)));
    let cancel = CancelSignal::new();

    let (engine, ready) = match init_engine(&args) {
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
            .name("llama-compute".into())
            .spawn(move || run_compute_loop(engine, shared, cancel, stdout))
    };

    let compute_handle = match compute_handle {
        Ok(h) => h,
        Err(e) => {
            eprintln!("runner: failed to spawn compute thread: {e}");
            return ExitCode::from(1);
        }
    };

    let mut stdin = BufReader::with_capacity(64 * 1024, io::stdin());
    let mut exit_code = ExitCode::SUCCESS;

    loop {
        match read_frame(&mut stdin) {
            Ok(None) => break,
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
                    RunnerRequest::Chat {
                        id,
                        messages,
                        max_tokens,
                        temperature,
                    } => {
                        let (lock, cvar) = &*shared;
                        let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
                        st.queue.push_back(Job {
                            id,
                            messages,
                            max_tokens,
                            temperature,
                        });
                        cvar.notify_one();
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
                            let _ = send_chat_frame(
                                &stdout,
                                &ChatRunnerResponse::Err {
                                    id,
                                    error: RunnerError {
                                        kind: RunnerErrorKind::Cancelled,
                                        message: "cancelled".into(),
                                    },
                                },
                            );
                        }
                    }
                    RunnerRequest::Transcribe { id, .. } => {
                        eprintln!(
                            "runner: protocol error: transcribe request id={id} sent to llama chat runner"
                        );
                        exit_code = ExitCode::from(1);
                        break;
                    }
                }
            }
            Ok(Some((FrameKind::Pcm, _))) => {
                eprintln!("runner: protocol error: unexpected PCM frame on llama chat runner");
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
    use melstride_core::capability::ChatRole;

    #[test]
    fn utf8_stream_decoder_reassembles_split_multibyte_sequences() {
        let mut dec = Utf8StreamDecoder::default();
        // "café 🦀" split mid-codepoint across BPE byte tokens.
        let bytes = "café 🦀!".as_bytes();
        assert_eq!(dec.push(&bytes[..4]), "caf"); // 'é' is 2 bytes (0xC3, 0xA9): only 0xC3 pushed
        assert_eq!(dec.push(&bytes[4..7]), "é "); // 0xA9 completes 'é', plus ' ', plus first byte of 🦀
        assert_eq!(dec.push(&bytes[7..9]), ""); // bytes 2..=3 of 🦀: still incomplete
        assert_eq!(dec.push(&bytes[9..]), "🦀!");
        assert_eq!(dec.finish(), "");
    }

    #[test]
    fn utf8_stream_decoder_replaces_invalid_and_truncated_bytes() {
        let mut dec = Utf8StreamDecoder::default();
        assert_eq!(dec.push(&[b'h', 0xFF, b'i']), "h\u{FFFD}i");
        assert_eq!(dec.push(&[0xE2, 0x82]), ""); // truncated 3-byte sequence at EOS
        assert_eq!(dec.finish(), "\u{FFFD}");
    }

    #[test]
    fn chatml_fallback_formats_roles_and_assistant_turn() {
        let prompt = format_chatml_fallback(&[
            ChatMessage {
                role: ChatRole::System,
                content: "Be concise.".into(),
            },
            ChatMessage {
                role: ChatRole::User,
                content: "Hi".into(),
            },
        ]);
        assert_eq!(
            prompt,
            "<|im_start|>system\nBe concise.<|im_end|>\n\
             <|im_start|>user\nHi<|im_end|>\n\
             <|im_start|>assistant\n"
        );
    }

    #[cfg(debug_assertions)]
    #[test]
    fn fake_token_splitter_preserves_text_and_respects_word_boundaries() {
        let pieces = split_fake_tokens("fake chat: hello world");
        assert_eq!(pieces, vec!["fake", " chat:", " hello", " world"]);
        assert_eq!(pieces.concat(), "fake chat: hello world");
    }
}
