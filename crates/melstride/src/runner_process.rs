//! Shared subprocess runner transport and lifecycle supervisor (`RunnerProcess`).
//!
//! Model-family agnostic core extracted from `melstride::runner` (docs/RUNNER.md
//! D3/D4/D6): owns executable-adjacent discovery, sanitized spawn, startup
//! handshake and protocol version check, request IDs and pending response
//! routing, whole-frame writes, cancellation, deadlines, stderr capture,
//! health/crash notification, and bounded non-blocking shutdown/reaping.
//!
//! Capability adapters (such as `RunnerTranscriber`) layer typed request and
//! response payloads on top without duplicating process management.

use std::collections::{HashMap, VecDeque};
use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use melstride_core::MelstrideError;
use melstride_core::runner::{
    FRAME_HEADER_LEN, FrameError, FrameKind, MAX_FRAME_LEN, PROTOCOL_VERSION, ReadyMessage,
    ReadyOk, RunnerError, RunnerErrorKind, RunnerInfo, RunnerRequest, decode_header, encode_header,
};
use serde::{Deserialize, Serialize};
use tokio::io::{AsyncBufReadExt, AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt, BufReader};
use tokio::process::{Child, ChildStdin, ChildStdout, Command};
use tokio::sync::{mpsc, oneshot};

/// Bytes of runner stderr retained for crash diagnostics (D3).
const STDERR_TAIL_MAX: usize = 4096;

/// Default startup handshake timeout (D6).
pub const DEFAULT_READY_TIMEOUT: Duration = Duration::from_secs(60);

/// Default base request deadline before capability-specific slack (D6).
pub const DEFAULT_DEADLINE_BASE: Duration = Duration::from_secs(10);

/// Grace period after sending `cancel` on deadline or closing stdin on drop (D6).
const SHUTDOWN_GRACE: Duration = Duration::from_secs(2);

/// Upper bound on synchronous `child.wait()` after `SIGKILL` before handing
/// an uninterruptible kernel wait off to a background reaper task.
const FORCED_REAP_TIMEOUT: Duration = Duration::from_millis(500);

/// Launch specification for any subprocess runner speaking protocol v1.
#[derive(Debug, Clone)]
pub struct RunnerProcessConfig<'a> {
    /// Executable basename (e.g. `"melstride-runner-transcribe"`).
    pub bin_name: &'a str,
    /// Optional directory override containing runner binaries (never consults `PATH`).
    pub runner_dir: Option<&'a Path>,
    /// Label for logs and error messages (typically the model reference).
    pub label: &'a str,
    /// CLI arguments passed to the runner binary.
    pub args: Vec<OsString>,
    /// Additional environment variable prefixes (ending in `_`, e.g. `"TRANSCRIBE_"`)
    /// or exact variable names (e.g. `"MELSTRIDE_VULKAN_DEVICE"`) forwarded beyond
    /// the base allowlist (`PATH`, `HOME`, `LANG`, `XDG_*`).
    pub extra_env_prefixes: &'a [&'a str],
    /// Startup handshake timeout.
    pub ready_timeout: Duration,
    /// Base timeout used for frame writes and as the adapter's default deadline base.
    pub deadline_base: Duration,
}

/// Optional binary frame written atomically after a JSON request frame.
pub enum RequestBinary {
    /// Raw 16 kHz mono `f32` PCM samples encoded as a [`FrameKind::Pcm`] frame.
    Pcm(Vec<f32>),
}

/// Decoded outcome of one runner request at the transport boundary.
#[derive(Debug)]
pub enum ProcessReply {
    /// `ok: true` response carrying the raw JSON frame bytes for the adapter to parse.
    Ok(Vec<u8>),
    /// `ok: false` structured runner error (`cancelled` | `invalid_input` | `inference`).
    Err(RunnerError),
}

/// Decoded item from a streaming runner request ([`RunnerProcess::request_stream`]).
#[derive(Debug)]
pub enum ProcessStreamEvent {
    /// Intermediate streaming frame (`ok: true, done: false`) carrying raw JSON bytes.
    Delta(Vec<u8>),
    /// Terminal completion frame (`ok: true, done: true`) carrying raw JSON bytes.
    Done(Vec<u8>),
    /// Terminal structured runner error (`ok: false`).
    Err(RunnerError),
}

/// User-installed executables are isolated by engine version and host.
pub fn managed_runner_dir() -> Result<PathBuf, MelstrideError> {
    let dm = melstride_models::DownloadManager::with_default_dir()
        .map_err(|e| MelstrideError::Model(e.to_string()))?;
    let dir = dm
        .model_dir()
        .with_file_name("runners")
        .join(env!("CARGO_PKG_VERSION"))
        .join(format!(
            "{}-{}",
            std::env::consts::OS,
            std::env::consts::ARCH
        ));
    if !dir.is_absolute() {
        return Err(MelstrideError::Config(
            "runner data directory must be absolute".into(),
        ));
    }
    Ok(dir)
}

fn usable_runner(path: &Path) -> bool {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        path.metadata()
            .is_ok_and(|m| m.is_file() && m.permissions().mode() & 0o111 != 0)
    }
    #[cfg(not(unix))]
    path.is_file()
}

fn is_managed_runner(bin_name: &str) -> bool {
    matches!(
        bin_name,
        "melstride-runner-transcribe"
            | "melstride-runner-transcribe-vulkan"
            | "melstride-runner-llama"
            | "melstride-runner-onnx"
    )
}

fn runner_filename(bin_name: &str, exe_suffix: &str) -> String {
    if !exe_suffix.is_empty()
        && bin_name
            .len()
            .checked_sub(exe_suffix.len())
            .is_some_and(|start| bin_name[start..].eq_ignore_ascii_case(exe_suffix))
    {
        bin_name.to_owned()
    } else {
        format!("{bin_name}{exe_suffix}")
    }
}

/// Directory containing the executable or shared library (DLL) that owns this code.
///
/// On Windows, when `melstride` is embedded inside a DLL (such as `melstride_ffi.dll`
/// loaded by `python.exe` or `node.exe`), `std::env::current_exe()` points to the host
/// process rather than the directory holding `melstride_ffi.dll` and its sibling runners.
#[cfg(windows)]
fn current_module_dir() -> Option<PathBuf> {
    use std::os::windows::ffi::OsStringExt;

    type HModule = *mut std::ffi::c_void;
    const GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS: u32 = 0x0000_0004;
    const GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT: u32 = 0x0000_0002;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetModuleHandleExW(
            dw_flags: u32,
            lp_module_name: *const u16,
            ph_module: *mut HModule,
        ) -> i32;
        fn GetModuleFileNameW(h_module: HModule, lp_filename: *mut u16, n_size: u32) -> u32;
    }

    let mut module: HModule = std::ptr::null_mut();
    let addr = current_module_dir as *const () as *const u16;
    // SAFETY: `addr` points to a function inside this loaded module;
    // `UNCHANGED_REFCOUNT` avoids incrementing the module refcount.
    let ok = unsafe {
        GetModuleHandleExW(
            GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
            addr,
            &mut module,
        )
    };
    if ok == 0 || module.is_null() {
        return None;
    }

    let mut len = 260usize;
    loop {
        let mut buf = vec![0u16; len];
        // SAFETY: `buf` has capacity `len` UTF-16 code units.
        let written = unsafe { GetModuleFileNameW(module, buf.as_mut_ptr(), len as u32) } as usize;
        if written == 0 {
            return None;
        }
        if written < len {
            buf.truncate(written);
            let path = PathBuf::from(OsString::from_wide(&buf));
            return path.parent().map(Path::to_path_buf);
        }
        if len >= 32_768 {
            return None;
        }
        len = (len * 2).min(32_768);
    }
}

#[cfg(not(windows))]
fn current_module_dir() -> Option<PathBuf> {
    None
}

fn missing_runner_error(
    bin_name: &str,
    candidate: &Path,
    extra_candidate: Option<&Path>,
) -> MelstrideError {
    let location = match extra_candidate {
        Some(extra) => format!("{} or {}", candidate.display(), extra.display()),
        None => candidate.display().to_string(),
    };
    if bin_name == crate::runner::TRANSCRIBE_VULKAN_RUNNER_BIN {
        return MelstrideError::Model(format!(
            "Vulkan runner binary not found or not executable at {location} — install it with \
             `melstride backend install transcribe-vulkan` (or build \
             `cargo build --release -p melstride-runner-transcribe --features vulkan` as \
             `{bin_name}`); refusing CPU fallback (unset MELSTRIDE_VULKAN_DEVICE to use CPU)"
        ));
    }
    let features = match bin_name {
        "melstride-runner-onnx" => " --features onnx",
        "melstride-runner-llama" => " --features llama-cpp",
        _ => "",
    };
    MelstrideError::Model(format!(
        "runner binary not found or not executable at {location} — build it with `cargo build --release -p {bin_name}{features}` \
         or install the matching managed backend"
    ))
}

fn resolve_runner_binary_with(
    runner_dir: Option<&Path>,
    managed_dir: Option<&Path>,
    exe_dir: Option<&Path>,
    module_dir: Option<&Path>,
    bin_name: &str,
    exe_suffix: &str,
    usable: impl Fn(&Path) -> bool,
) -> Result<PathBuf, MelstrideError> {
    let filename = runner_filename(bin_name, exe_suffix);
    if let Some(dir) = runner_dir.filter(|d| !d.as_os_str().is_empty()) {
        let candidate = dir.join(&filename);
        return if usable(&candidate) {
            Ok(candidate)
        } else {
            Err(missing_runner_error(bin_name, &candidate, None))
        };
    }

    if is_managed_runner(bin_name)
        && let Some(root) = managed_dir
    {
        let path = root.join(&filename);
        if usable(&path) {
            return Ok(path);
        }
    }

    let primary_candidate = exe_dir.map(|d| d.join(&filename));
    if let Some(candidate) = primary_candidate.as_ref()
        && usable(candidate)
    {
        return Ok(candidate.clone());
    }

    let secondary_candidate = module_dir
        .filter(|m| exe_dir != Some(*m))
        .map(|d| d.join(&filename));
    if let Some(candidate) = secondary_candidate.as_ref()
        && usable(candidate)
    {
        return Ok(candidate.clone());
    }

    match (primary_candidate, secondary_candidate) {
        (Some(primary), extra) => Err(missing_runner_error(bin_name, &primary, extra.as_deref())),
        (None, Some(secondary)) => Err(missing_runner_error(bin_name, &secondary, None)),
        (None, None) => Err(MelstrideError::Model(
            "melstride executable has no parent directory".into(),
        )),
    }
}

/// Resolve an explicit override, then a managed runner, then a sibling of the
/// executable (and on Windows, the loaded DLL module). Never search PATH.
pub fn runner_binary_path(
    runner_dir: Option<&Path>,
    bin_name: &str,
) -> Result<PathBuf, MelstrideError> {
    let explicit = runner_dir.filter(|d| !d.as_os_str().is_empty());
    let managed = if explicit.is_none() && is_managed_runner(bin_name) {
        managed_runner_dir().ok()
    } else {
        None
    };
    let exe_dir = if explicit.is_none() {
        let exe = std::env::current_exe().map_err(|e| {
            MelstrideError::Model(format!("cannot locate melstride executable: {e}"))
        })?;
        exe.parent().map(Path::to_path_buf)
    } else {
        None
    };
    let module_dir = if explicit.is_none() {
        current_module_dir()
    } else {
        None
    };
    resolve_runner_binary_with(
        explicit,
        managed.as_deref(),
        exe_dir.as_deref(),
        module_dir.as_deref(),
        bin_name,
        std::env::consts::EXE_SUFFIX,
        usable_runner,
    )
}

fn env_entry_matches(key: &str, entry: &str, case_insensitive: bool) -> bool {
    if case_insensitive {
        if entry.ends_with('_') {
            key.get(..entry.len())
                .is_some_and(|prefix| prefix.eq_ignore_ascii_case(entry))
        } else {
            key.eq_ignore_ascii_case(entry)
        }
    } else if entry.ends_with('_') {
        key.starts_with(entry)
    } else {
        key == entry
    }
}

fn allowed_env_key_for_platform(key: &str, extra_prefixes: &[&str], is_windows: bool) -> bool {
    if is_windows
        && [
            "PATH",
            "SystemRoot",
            "SystemDrive",
            "WINDIR",
            "TEMP",
            "TMP",
            "LOCALAPPDATA",
            "APPDATA",
            "USERPROFILE",
            "PROGRAMDATA",
        ]
        .iter()
        .any(|name| key.eq_ignore_ascii_case(name))
    {
        return true;
    }
    matches!(key, "PATH" | "HOME" | "LANG")
        || key.starts_with("XDG_")
        || extra_prefixes
            .iter()
            .any(|entry| env_entry_matches(key, entry, is_windows))
}

/// Environment variables forwarded into a runner subprocess (D6).
///
/// Entries in `extra_prefixes` ending with `_` match by prefix (e.g.
/// `"TRANSCRIBE_"`), while other entries match exact variable names (e.g.
/// `"MELSTRIDE_VULKAN_DEVICE"`).
pub(crate) fn allowed_env_key(key: &str, extra_prefixes: &[&str]) -> bool {
    allowed_env_key_for_platform(key, extra_prefixes, cfg!(windows))
}

fn build_command(bin: &Path, args: &[OsString], extra_env_prefixes: &[&str]) -> Command {
    let mut cmd = Command::new(bin);
    cmd.kill_on_drop(true)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .env_clear();

    for (k, v) in std::env::vars_os() {
        if let Some(key) = k.to_str()
            && allowed_env_key(key, extra_env_prefixes)
        {
            cmd.env(k, v);
        }
    }

    cmd.args(args);
    cmd
}

// ── Async frame codec (reusing melstride-core header validation) ─────────

/// Read one length-prefixed frame asynchronously. Returns `Ok(None)` on clean
/// EOF at a frame boundary.
pub async fn read_frame_async<R: AsyncRead + Unpin>(
    r: &mut R,
) -> Result<Option<(FrameKind, Vec<u8>)>, FrameError> {
    let mut header = [0u8; FRAME_HEADER_LEN];
    let mut got = 0;
    while got < header.len() {
        let n = r.read(&mut header[got..]).await?;
        if n == 0 {
            return if got == 0 {
                Ok(None)
            } else {
                Err(FrameError::UnexpectedEof)
            };
        }
        got += n;
    }
    let (kind, len) = decode_header(header)?;
    let mut payload = vec![0u8; len];
    if let Err(e) = r.read_exact(&mut payload).await {
        return Err(if e.kind() == std::io::ErrorKind::UnexpectedEof {
            FrameError::UnexpectedEof
        } else {
            FrameError::Io(e)
        });
    }
    Ok(Some((kind, payload)))
}

/// Write a JSON frame and flush.
pub async fn write_json_async<W: AsyncWrite + Unpin, T: Serialize>(
    w: &mut W,
    msg: &T,
) -> Result<(), FrameError> {
    let payload = serde_json::to_vec(msg)?;
    write_json_bytes_async(w, &payload).await
}

async fn write_json_bytes_async<W: AsyncWrite + Unpin>(
    w: &mut W,
    payload: &[u8],
) -> Result<(), FrameError> {
    let header = encode_header(FrameKind::Json, payload.len())?;
    let mut frame = Vec::with_capacity(FRAME_HEADER_LEN + payload.len());
    frame.extend_from_slice(&header);
    frame.extend_from_slice(payload);
    w.write_all(&frame).await?;
    w.flush().await?;
    Ok(())
}

/// Write a request JSON frame and optional trailing binary frame, flushing once.
pub(crate) async fn write_request_async<W: AsyncWrite + Unpin>(
    w: &mut W,
    json: &[u8],
    binary: Option<&RequestBinary>,
) -> Result<(), FrameError> {
    match binary {
        None => write_json_bytes_async(w, json).await,
        Some(RequestBinary::Pcm(samples)) => {
            let json_header = encode_header(FrameKind::Json, json.len())?;
            let pcm_bytes = samples.len().checked_mul(4).ok_or(FrameError::Oversize {
                len: usize::MAX,
                max: MAX_FRAME_LEN,
            })?;
            let pcm_header = encode_header(FrameKind::Pcm, pcm_bytes)?;

            // Coalesce JSON header, JSON body, and PCM header into a single write.
            let mut prefix = Vec::with_capacity(FRAME_HEADER_LEN + json.len() + FRAME_HEADER_LEN);
            prefix.extend_from_slice(&json_header);
            prefix.extend_from_slice(json);
            prefix.extend_from_slice(&pcm_header);
            w.write_all(&prefix).await?;

            // ponytail: one copy of the audio per request through the pipe. If IPC ever
            // exceeds 1 ms p50 (hour-long uploads on the server profile), pass samples
            // through a shared-memory file (memfd) instead.
            let mut buf = [0u8; 64 * 1024];
            for chunk in samples.chunks(buf.len() / 4) {
                let out = &mut buf[..chunk.len() * 4];
                for (dst, &sample) in out.as_chunks_mut::<4>().0.iter_mut().zip(chunk) {
                    *dst = sample.to_le_bytes();
                }
                w.write_all(out).await?;
            }
            w.flush().await?;
            Ok(())
        }
    }
}

// ── Rolling stderr buffer (last 4 KB) ────────────────────────────────

#[derive(Default)]
struct StderrTail {
    buf: VecDeque<u8>,
}

impl StderrTail {
    fn push(&mut self, bytes: &[u8]) {
        if bytes.len() >= STDERR_TAIL_MAX {
            self.buf.clear();
            self.buf.extend(&bytes[bytes.len() - STDERR_TAIL_MAX..]);
            return;
        }
        let excess = (self.buf.len() + bytes.len()).saturating_sub(STDERR_TAIL_MAX);
        if excess > 0 {
            self.buf.drain(..excess);
        }
        self.buf.extend(bytes);
    }

    fn text(&self) -> String {
        let (a, b) = self.buf.as_slices();
        let mut all = Vec::with_capacity(a.len() + b.len());
        all.extend_from_slice(a);
        all.extend_from_slice(b);
        String::from_utf8_lossy(&all).trim().to_string()
    }
}

fn spawn_stderr_task(
    stderr: tokio::process::ChildStderr,
    label: String,
    tail: Arc<Mutex<StderrTail>>,
) -> tokio::task::JoinHandle<()> {
    tokio::spawn(async move {
        let mut reader = BufReader::new(stderr);
        let mut line = Vec::new();
        loop {
            line.clear();
            match reader.read_until(b'\n', &mut line).await {
                Ok(0) => break,
                Ok(_) => {
                    tail.lock().unwrap_or_else(|e| e.into_inner()).push(&line);
                    let text = String::from_utf8_lossy(&line);
                    let trimmed = text.trim_end_matches(['\r', '\n']);
                    if !trimmed.is_empty() {
                        if trimmed.starts_with("runner:") {
                            tracing::info!(target: "melstride_runner", model = %label, "{trimmed}");
                        } else {
                            tracing::debug!(target: "melstride_runner", model = %label, "{trimmed}");
                        }
                    }
                }
                Err(e) => {
                    tracing::debug!(model = %label, "runner stderr read ended: {e}");
                    break;
                }
            }
        }
    })
}

// ── Generic response envelope routing ────────────────────────────────

const fn default_true() -> bool {
    true
}

#[derive(Deserialize)]
struct ResponseEnvelope {
    id: u64,
    ok: bool,
    #[serde(default = "default_true")]
    done: bool,
    #[serde(default)]
    error: Option<RunnerError>,
}

type StreamCleanup = (Vec<Vec<u8>>, Result<ProcessStreamEvent, MelstrideError>);

enum ProcessResponse {
    Ok { payload: Vec<u8> },
    Err { error: RunnerError },
}

enum ProcessFrame {
    Delta { id: u64, payload: Vec<u8> },
    Done { id: u64, payload: Vec<u8> },
    Err { id: u64, error: RunnerError },
}

impl ProcessFrame {
    fn id(&self) -> u64 {
        match self {
            ProcessFrame::Delta { id, .. }
            | ProcessFrame::Done { id, .. }
            | ProcessFrame::Err { id, .. } => *id,
        }
    }
}

fn decode_response_frame(payload: Vec<u8>) -> Result<ProcessFrame, String> {
    let env: ResponseEnvelope =
        serde_json::from_slice(&payload).map_err(|e| format!("invalid JSON response: {e}"))?;
    if env.ok {
        if env.done {
            Ok(ProcessFrame::Done {
                id: env.id,
                payload,
            })
        } else {
            Ok(ProcessFrame::Delta {
                id: env.id,
                payload,
            })
        }
    } else {
        let error = env
            .error
            .ok_or_else(|| "invalid JSON response: missing field `error`".to_string())?;
        Ok(ProcessFrame::Err { id: env.id, error })
    }
}

// ── Pending map, cancellation, and reaping ───────────────────────────

enum PendingSender {
    Unary(oneshot::Sender<Result<ProcessResponse, MelstrideError>>),
    Stream(mpsc::UnboundedSender<Result<ProcessFrame, MelstrideError>>),
}

impl PendingSender {
    fn send_crash(self, err: MelstrideError) {
        match self {
            PendingSender::Unary(tx) => {
                let _ = tx.send(Err(err));
            }
            PendingSender::Stream(tx) => {
                let _ = tx.send(Err(err));
            }
        }
    }
}

type PendingMap = HashMap<u64, PendingSender>;

// Registration and teardown share this lock. Teardown sets alive=false before
// draining, so a request is either rejected or included in that drain.
fn register_pending(
    pending: &Mutex<PendingMap>,
    alive: &AtomicBool,
    id: u64,
    sender: PendingSender,
) -> bool {
    let mut pending = pending.lock().unwrap_or_else(|e| e.into_inner());
    if !alive.load(Ordering::Acquire) {
        return false;
    }
    pending.insert(id, sender);
    true
}

async fn reap_killed_child(mut child: Child) {
    // SIGKILL cannot immediately terminate an uninterruptible kernel wait.
    // Bound the caller's wait; retain ownership to reap when the kernel returns.
    if tokio::time::timeout(FORCED_REAP_TIMEOUT, child.wait())
        .await
        .is_err()
    {
        tokio::spawn(async move {
            let _ = child.wait().await;
        });
    }
}

const WRITE_PENDING: u8 = 0;
const WRITE_STARTED: u8 = 1;
const WRITE_SKIPPED: u8 = 2;

/// Tracks whether a request's detached write task has claimed `stdin` and
/// started writing its frame, or was skipped before writing anything.
struct WriteState(AtomicU8);

impl WriteState {
    fn new() -> Self {
        Self(AtomicU8::new(WRITE_PENDING))
    }

    fn is_skipped(&self) -> bool {
        self.0.load(Ordering::Acquire) == WRITE_SKIPPED
    }

    fn try_start(&self) -> bool {
        self.0
            .compare_exchange(
                WRITE_PENDING,
                WRITE_STARTED,
                Ordering::AcqRel,
                Ordering::Acquire,
            )
            .is_ok()
    }

    fn try_skip(&self) -> bool {
        self.0
            .compare_exchange(
                WRITE_PENDING,
                WRITE_SKIPPED,
                Ordering::AcqRel,
                Ordering::Acquire,
            )
            .is_ok()
    }
}

/// Sends `cancel` and removes a pending request if its future is dropped mid-flight.
struct CancelGuard {
    id: u64,
    armed: bool,
    pending: Arc<Mutex<PendingMap>>,
    stdin: Arc<tokio::sync::Mutex<Option<ChildStdin>>>,
    alive: Arc<AtomicBool>,
    write_state: Arc<WriteState>,
}

/// Marks a follow-up stream frame write as skipped if its future is dropped
/// before acquiring `stdin`, while letting an already-started write complete
/// its whole frame atomically.
struct StepWriteGuard {
    write_state: Arc<WriteState>,
    armed: bool,
}

impl Drop for StepWriteGuard {
    fn drop(&mut self) {
        if self.armed {
            let _ = self.write_state.try_skip();
        }
    }
}

impl Drop for CancelGuard {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        let _ = self.write_state.try_skip();
        self.pending
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&self.id);
        if self.alive.load(Ordering::Acquire) {
            let stdin = Arc::clone(&self.stdin);
            let id = self.id;
            tokio::spawn(async move {
                let _ = tokio::time::timeout(SHUTDOWN_GRACE, async {
                    let mut guard = stdin.lock().await;
                    if let Some(w) = guard.as_mut() {
                        let _ = write_json_async(w, &RunnerRequest::Cancel { id }).await;
                    }
                })
                .await;
            });
        }
    }
}

struct ProcessInner {
    label: String,
    deadline_base: Duration,
    ready: ReadyOk,
    info: RunnerInfo,
    stdin: Arc<tokio::sync::Mutex<Option<ChildStdin>>>,
    pending: Arc<Mutex<PendingMap>>,
    next_id: AtomicU64,
    alive: Arc<AtomicBool>,
    dead_reason: Arc<Mutex<Option<String>>>,
    stderr_tail: Arc<Mutex<StderrTail>>,
    child: Arc<Mutex<Option<Child>>>,
}

impl Drop for ProcessInner {
    fn drop(&mut self) {
        self.alive.store(false, Ordering::Release);

        // Close stdin without blocking so the runner sees EOF and exits cleanly.
        // If a background write/cancel task momentarily holds the lock, let the
        // background shutdown task close stdin so Drop itself never sleeps.
        let stdin_closed = if let Ok(mut guard) = self.stdin.try_lock() {
            *guard = None;
            true
        } else {
            false
        };

        // Hand waiting/killing off to the background so dropping an entry never
        // stalls the scheduler's `loaded` mutex or callers with keep_alive = 0.
        let Some(mut child) = self.child.lock().unwrap_or_else(|e| e.into_inner()).take() else {
            return;
        };

        let label = self.label.clone();
        let pid = self.info.pid;
        let pending_stdin = (!stdin_closed).then(|| Arc::clone(&self.stdin));

        if let Ok(handle) = tokio::runtime::Handle::try_current() {
            handle.spawn(async move {
                let deadline = tokio::time::Instant::now() + SHUTDOWN_GRACE;
                if let Some(stdin) = pending_stdin
                    && let Ok(mut guard) = tokio::time::timeout_at(deadline, stdin.lock()).await
                {
                    *guard = None;
                }
                if tokio::time::timeout_at(deadline, child.wait())
                    .await
                    .is_err()
                {
                    tracing::warn!(
                        model = %label,
                        pid,
                        "runner did not exit within 2s after stdin EOF; killing"
                    );
                    let _ = child.kill().await;
                }
            });
        } else {
            let _ = std::thread::Builder::new()
                .name("runner-reap".into())
                .spawn(move || {
                    let deadline = Instant::now() + SHUTDOWN_GRACE;
                    if let Some(stdin) = pending_stdin {
                        while Instant::now() < deadline {
                            if let Ok(mut guard) = stdin.try_lock() {
                                *guard = None;
                                break;
                            }
                            std::thread::sleep(Duration::from_millis(5));
                        }
                    }
                    let mut wait_ms = 1u64;
                    let exited = loop {
                        match child.try_wait() {
                            Ok(Some(_)) => break true,
                            Ok(None) if Instant::now() >= deadline => break false,
                            Ok(None) => {
                                std::thread::sleep(Duration::from_millis(wait_ms));
                                wait_ms = (wait_ms * 2).min(10);
                            }
                            Err(_) => break true,
                        }
                    };
                    if !exited {
                        tracing::warn!(
                            model = %label,
                            pid,
                            "runner did not exit within 2s after stdin EOF; killing"
                        );
                        let _ = child.start_kill();
                        let reap_deadline = Instant::now() + FORCED_REAP_TIMEOUT;
                        while Instant::now() < reap_deadline {
                            if matches!(child.try_wait(), Ok(Some(_)) | Err(_)) {
                                break;
                            }
                            std::thread::sleep(Duration::from_millis(5));
                        }
                    }
                });
        }
    }
}

impl ProcessInner {
    fn crash_message(&self) -> String {
        if let Some(reason) = self
            .dead_reason
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
        {
            return reason.clone();
        }
        let tail = self
            .stderr_tail
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .text();
        if tail.is_empty() {
            format!("runner for '{}' exited unexpectedly", self.label)
        } else {
            format!("runner for '{}' exited unexpectedly: {tail}", self.label)
        }
    }

    async fn kill_runner(&self, reason: String) {
        self.alive.store(false, Ordering::Release);
        {
            let mut slot = self.dead_reason.lock().unwrap_or_else(|e| e.into_inner());
            if slot.is_none() {
                *slot = Some(reason.clone());
            }
        }

        // Kill the child first so any task blocked in `write_all` on a full
        // stdin pipe gets EPIPE and releases the stdin lock before we close it.
        let maybe_child = self.child.lock().unwrap_or_else(|e| e.into_inner()).take();
        let mut child_to_reap = maybe_child;
        if let Some(child) = child_to_reap.as_mut() {
            let _ = child.start_kill();
        }

        if let Ok(mut guard) = tokio::time::timeout(SHUTDOWN_GRACE, self.stdin.lock()).await {
            *guard = None;
        }

        let drained: Vec<_> = self
            .pending
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .drain()
            .collect();
        for (_, sender) in drained {
            sender.send_crash(MelstrideError::RunnerCrashed(reason.clone()));
        }
        if let Some(child) = child_to_reap {
            reap_killed_child(child).await;
        }
    }

    fn finish_response(
        &self,
        res: Result<Result<ProcessResponse, MelstrideError>, oneshot::error::RecvError>,
        timeout_msg: Option<String>,
    ) -> Result<ProcessReply, MelstrideError> {
        match res {
            Ok(Ok(ProcessResponse::Ok { payload, .. })) => Ok(ProcessReply::Ok(payload)),
            Ok(Ok(ProcessResponse::Err { error, .. }))
                if error.kind == RunnerErrorKind::Cancelled =>
            {
                if let Some(msg) = timeout_msg {
                    Err(MelstrideError::RunnerTimeout(msg))
                } else {
                    Ok(ProcessReply::Err(error))
                }
            }
            Ok(Ok(ProcessResponse::Err { error, .. })) => Ok(ProcessReply::Err(error)),
            Ok(Err(crash)) => Err(crash),
            Err(_closed) => Err(MelstrideError::RunnerCrashed(self.crash_message())),
        }
    }

    fn timeout_message(&self, deadline: Duration) -> String {
        format!(
            "runner timed out after {:.1}s on '{}'",
            deadline.as_secs_f64(),
            self.label
        )
    }

    fn spawn_deadline_cleanup(
        self: &Arc<Self>,
        id: u64,
        mut rx: oneshot::Receiver<Result<ProcessResponse, MelstrideError>>,
        deadline: Duration,
    ) -> tokio::task::JoinHandle<Result<ProcessReply, MelstrideError>> {
        let inner = Arc::clone(self);
        tokio::spawn(async move {
            let msg = inner.timeout_message(deadline);
            let cancel_sent = tokio::time::timeout(SHUTDOWN_GRACE, async {
                let mut stdin_guard = inner.stdin.lock().await;
                if let Some(w) = stdin_guard.as_mut() {
                    write_json_async(w, &RunnerRequest::Cancel { id })
                        .await
                        .is_ok()
                } else {
                    false
                }
            })
            .await
            .unwrap_or(false);

            let reply = if cancel_sent {
                tokio::time::timeout(SHUTDOWN_GRACE, &mut rx).await.ok()
            } else {
                // Stdin was wedged or closed; check if a reply already arrived
                // without waiting an additional grace window.
                match rx.try_recv() {
                    Ok(r) => Some(Ok(r)),
                    Err(oneshot::error::TryRecvError::Closed) => {
                        return Err(MelstrideError::RunnerCrashed(inner.crash_message()));
                    }
                    Err(oneshot::error::TryRecvError::Empty) => None,
                }
            };

            if let Some(res) = reply {
                return inner.finish_response(res, Some(msg));
            }

            inner
                .pending
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .remove(&id);
            if let Ok(r) = rx.try_recv() {
                return inner.finish_response(Ok(r), Some(msg));
            }

            inner.kill_runner(msg.clone()).await;
            Err(MelstrideError::RunnerTimeout(msg))
        })
    }

    async fn request<F>(
        self: Arc<Self>,
        build_json: F,
        binary: Option<RequestBinary>,
        deadline: Duration,
    ) -> Result<ProcessReply, MelstrideError>
    where
        F: FnOnce(u64) -> Result<Vec<u8>, FrameError>,
    {
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let json = build_json(id)
            .map_err(|e| MelstrideError::InvalidInput(format!("failed to encode request: {e}")))?;
        let (tx, mut rx) = oneshot::channel();
        if !register_pending(&self.pending, &self.alive, id, PendingSender::Unary(tx)) {
            return Err(MelstrideError::RunnerCrashed(self.crash_message()));
        }
        let write_state = Arc::new(WriteState::new());

        let mut guard = CancelGuard {
            id,
            armed: true,
            pending: Arc::clone(&self.pending),
            stdin: Arc::clone(&self.stdin),
            alive: Arc::clone(&self.alive),
            write_state: Arc::clone(&write_state),
        };

        let started = tokio::time::Instant::now();
        let write_deadline = self.deadline_base;
        let stdin = Arc::clone(&self.stdin);

        // Run the lock + write inside a detached task so dropping the request
        // future mid-write cannot leave half a frame on the pipe. Bound waiting
        // on the write by `deadline_base` so a frozen runner whose pipe filled
        // up enters the deadline path instead of hanging forever.
        let task_write_state = Arc::clone(&write_state);
        let write_task = tokio::spawn(async move {
            if task_write_state.is_skipped() {
                return Ok(());
            }
            let mut stdin_guard = stdin.lock().await;
            let Some(w) = stdin_guard.as_mut() else {
                return Err(FrameError::UnexpectedEof);
            };
            // Claim the write while holding stdin: a cancel or write timeout
            // either prevents this request entirely or follows its complete
            // frame, never overtaking it or cancelling an unsent request.
            if !task_write_state.try_start() {
                return Ok(());
            }
            write_request_async(w, &json, binary.as_ref()).await
        });
        let write_result = match tokio::time::timeout(write_deadline, write_task).await {
            Ok(Ok(res)) => res,
            Ok(Err(e)) => Err(FrameError::Io(std::io::Error::other(format!(
                "runner write task failed: {e}"
            )))),
            Err(_elapsed) => {
                guard.armed = false;
                if write_state.try_skip() {
                    let was_pending = self
                        .pending
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .remove(&id)
                        .is_some();
                    if !was_pending && !self.alive.load(Ordering::Acquire) {
                        return match rx.try_recv() {
                            Ok(Err(crash)) => Err(crash),
                            _ => Err(MelstrideError::RunnerCrashed(self.crash_message())),
                        };
                    }
                    return Err(MelstrideError::RunnerTimeout(
                        self.timeout_message(write_deadline),
                    ));
                }
                let handle = self.spawn_deadline_cleanup(id, rx, write_deadline);
                return match handle.await {
                    Ok(res) => res,
                    Err(e) => Err(MelstrideError::RunnerCrashed(format!(
                        "runner timeout task failed: {e}"
                    ))),
                };
            }
        };
        if let Err(e) = write_result {
            guard.armed = false;
            self.pending
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .remove(&id);
            // If stdout reader already saw the exit, wait briefly for exit status + stderr tail.
            if self.alive.load(Ordering::Acquire) {
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
            let detail = self.crash_message();
            return Err(MelstrideError::RunnerCrashed(format!(
                "{detail} (write: {e})"
            )));
        }

        match tokio::time::timeout_at(started + deadline, &mut rx).await {
            Ok(res) => {
                guard.armed = false;
                self.finish_response(res, None)
            }
            Err(_elapsed) => {
                // Deadline exceeded (D6): run cancel, grace wait, and kill in a
                // detached task owning `Arc<ProcessInner>` so dropping the
                // request future mid-grace cannot leave a hung runner alive.
                guard.armed = false;
                let handle = self.spawn_deadline_cleanup(id, rx, deadline);
                match handle.await {
                    Ok(res) => res,
                    Err(e) => Err(MelstrideError::RunnerCrashed(format!(
                        "runner timeout task failed: {e}"
                    ))),
                }
            }
        }
    }

    fn finish_stream_terminal(
        &self,
        frame: Option<Result<ProcessFrame, MelstrideError>>,
        timeout_msg: &str,
    ) -> Result<ProcessStreamEvent, MelstrideError> {
        match frame {
            Some(Ok(ProcessFrame::Done { payload, .. })) => Ok(ProcessStreamEvent::Done(payload)),
            Some(Ok(ProcessFrame::Err { error, .. }))
                if error.kind == RunnerErrorKind::Cancelled =>
            {
                Err(MelstrideError::RunnerTimeout(timeout_msg.to_string()))
            }
            Some(Ok(ProcessFrame::Err { error, .. })) => Ok(ProcessStreamEvent::Err(error)),
            Some(Ok(ProcessFrame::Delta { .. })) => {
                Err(MelstrideError::RunnerTimeout(timeout_msg.to_string()))
            }
            Some(Err(crash)) => Err(crash),
            None => Err(MelstrideError::RunnerCrashed(self.crash_message())),
        }
    }

    fn spawn_stream_deadline_cleanup(
        self: &Arc<Self>,
        id: u64,
        mut rx: mpsc::UnboundedReceiver<Result<ProcessFrame, MelstrideError>>,
        deadline: Duration,
    ) -> tokio::task::JoinHandle<StreamCleanup> {
        let inner = Arc::clone(self);
        tokio::spawn(async move {
            let msg = inner.timeout_message(deadline);
            let cancel_sent = tokio::time::timeout(SHUTDOWN_GRACE, async {
                let mut stdin_guard = inner.stdin.lock().await;
                if let Some(w) = stdin_guard.as_mut() {
                    write_json_async(w, &RunnerRequest::Cancel { id })
                        .await
                        .is_ok()
                } else {
                    false
                }
            })
            .await
            .unwrap_or(false);

            let mut deltas = Vec::new();
            if cancel_sent {
                let grace_deadline = tokio::time::Instant::now() + SHUTDOWN_GRACE;
                while let Ok(item) = tokio::time::timeout_at(grace_deadline, rx.recv()).await {
                    match item {
                        Some(Ok(ProcessFrame::Delta { payload, .. })) => deltas.push(payload),
                        terminal => {
                            let res = inner.finish_stream_terminal(terminal, &msg);
                            if res.is_err() {
                                deltas.clear();
                            }
                            return (deltas, res);
                        }
                    }
                }
            } else {
                loop {
                    match rx.try_recv() {
                        Ok(Ok(ProcessFrame::Delta { payload, .. })) => deltas.push(payload),
                        Ok(terminal) => {
                            let res = inner.finish_stream_terminal(Some(terminal), &msg);
                            if res.is_err() {
                                deltas.clear();
                            }
                            return (deltas, res);
                        }
                        Err(mpsc::error::TryRecvError::Disconnected) => {
                            return (
                                Vec::new(),
                                Err(MelstrideError::RunnerCrashed(inner.crash_message())),
                            );
                        }
                        Err(mpsc::error::TryRecvError::Empty) => break,
                    }
                }
            }

            inner
                .pending
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .remove(&id);
            loop {
                match rx.try_recv() {
                    Ok(Ok(ProcessFrame::Delta { payload, .. })) => deltas.push(payload),
                    Ok(terminal) => {
                        let res = inner.finish_stream_terminal(Some(terminal), &msg);
                        if res.is_err() {
                            deltas.clear();
                        }
                        return (deltas, res);
                    }
                    Err(_) => break,
                }
            }

            inner.kill_runner(msg.clone()).await;
            (Vec::new(), Err(MelstrideError::RunnerTimeout(msg)))
        })
    }

    fn request_stream<F>(
        self: Arc<Self>,
        build_json: F,
        binary: Option<RequestBinary>,
        step_deadline: Duration,
    ) -> mpsc::Receiver<Result<ProcessStreamEvent, MelstrideError>>
    where
        F: FnOnce(u64) -> Result<Vec<u8>, FrameError>,
    {
        let (out_tx, out_rx) = mpsc::channel(32);
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let json = match build_json(id) {
            Ok(bytes) => bytes,
            Err(e) => {
                let _ = out_tx.try_send(Err(MelstrideError::InvalidInput(format!(
                    "failed to encode request: {e}"
                ))));
                return out_rx;
            }
        };

        let (frame_tx, mut frame_rx) = mpsc::unbounded_channel();
        if !register_pending(
            &self.pending,
            &self.alive,
            id,
            PendingSender::Stream(frame_tx),
        ) {
            let _ = out_tx.try_send(Err(MelstrideError::RunnerCrashed(self.crash_message())));
            return out_rx;
        }

        let write_state = Arc::new(WriteState::new());
        let guard = CancelGuard {
            id,
            armed: true,
            pending: Arc::clone(&self.pending),
            stdin: Arc::clone(&self.stdin),
            alive: Arc::clone(&self.alive),
            write_state: Arc::clone(&write_state),
        };

        tokio::spawn(async move {
            let write_deadline = self.deadline_base;
            let mut guard = guard;
            let stdin = Arc::clone(&self.stdin);
            let task_write_state = Arc::clone(&write_state);
            let write_task = tokio::spawn(async move {
                if task_write_state.is_skipped() {
                    return Ok(());
                }
                let mut stdin_guard = stdin.lock().await;
                let Some(w) = stdin_guard.as_mut() else {
                    return Err(FrameError::UnexpectedEof);
                };
                if !task_write_state.try_start() {
                    return Ok(());
                }
                write_request_async(w, &json, binary.as_ref()).await
            });

            let timed_write = tokio::select! {
                biased;
                _ = out_tx.closed() => return,
                res = tokio::time::timeout(write_deadline, write_task) => res,
            };

            let write_result = match timed_write {
                Ok(Ok(res)) => res,
                Ok(Err(e)) => Err(FrameError::Io(std::io::Error::other(format!(
                    "runner write task failed: {e}"
                )))),
                Err(_elapsed) => {
                    guard.armed = false;
                    if write_state.try_skip() {
                        let was_pending = self
                            .pending
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .remove(&id)
                            .is_some();
                        let err = if !was_pending && !self.alive.load(Ordering::Acquire) {
                            match frame_rx.try_recv() {
                                Ok(Err(crash)) => crash,
                                _ => MelstrideError::RunnerCrashed(self.crash_message()),
                            }
                        } else {
                            MelstrideError::RunnerTimeout(self.timeout_message(write_deadline))
                        };
                        let _ = out_tx.send(Err(err)).await;
                        return;
                    }
                    let handle = self.spawn_stream_deadline_cleanup(id, frame_rx, write_deadline);
                    if let Ok((deltas, terminal)) = handle.await {
                        for d in deltas {
                            if out_tx.send(Ok(ProcessStreamEvent::Delta(d))).await.is_err() {
                                return;
                            }
                        }
                        let _ = out_tx.send(terminal).await;
                    } else {
                        let _ = out_tx
                            .send(Err(MelstrideError::RunnerCrashed(
                                "runner timeout task failed".into(),
                            )))
                            .await;
                    }
                    return;
                }
            };

            if let Err(e) = write_result {
                guard.armed = false;
                self.pending
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .remove(&id);
                if self.alive.load(Ordering::Acquire) {
                    tokio::time::sleep(Duration::from_millis(20)).await;
                }
                let detail = self.crash_message();
                let _ = out_tx
                    .send(Err(MelstrideError::RunnerCrashed(format!(
                        "{detail} (write: {e})"
                    ))))
                    .await;
                return;
            }

            loop {
                let next = tokio::select! {
                    biased;
                    _ = out_tx.closed() => return,
                    res = tokio::time::timeout(step_deadline, frame_rx.recv()) => res,
                };

                match next {
                    Ok(Some(Ok(ProcessFrame::Delta { payload, .. }))) => {
                        if out_tx
                            .send(Ok(ProcessStreamEvent::Delta(payload)))
                            .await
                            .is_err()
                        {
                            return;
                        }
                    }
                    Ok(Some(Ok(ProcessFrame::Done { payload, .. }))) => {
                        guard.armed = false;
                        let _ = out_tx.send(Ok(ProcessStreamEvent::Done(payload))).await;
                        return;
                    }
                    Ok(Some(Ok(ProcessFrame::Err { error, .. }))) => {
                        guard.armed = false;
                        let _ = out_tx.send(Ok(ProcessStreamEvent::Err(error))).await;
                        return;
                    }
                    Ok(Some(Err(crash))) => {
                        guard.armed = false;
                        let _ = out_tx.send(Err(crash)).await;
                        return;
                    }
                    Ok(None) => {
                        guard.armed = false;
                        let _ = out_tx
                            .send(Err(MelstrideError::RunnerCrashed(self.crash_message())))
                            .await;
                        return;
                    }
                    Err(_elapsed) => {
                        guard.armed = false;
                        let handle =
                            self.spawn_stream_deadline_cleanup(id, frame_rx, step_deadline);
                        if let Ok((deltas, terminal)) = handle.await {
                            for d in deltas {
                                if out_tx.send(Ok(ProcessStreamEvent::Delta(d))).await.is_err() {
                                    return;
                                }
                            }
                            let _ = out_tx.send(terminal).await;
                        } else {
                            let _ = out_tx
                                .send(Err(MelstrideError::RunnerCrashed(
                                    "runner timeout task failed".into(),
                                )))
                                .await;
                        }
                        return;
                    }
                }
            }
        });

        out_rx
    }

    async fn open_stream<F>(
        self: Arc<Self>,
        build_begin_json: F,
    ) -> Result<RunnerStream, MelstrideError>
    where
        F: FnOnce(u64) -> Result<Vec<u8>, FrameError>,
    {
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let json = build_begin_json(id)
            .map_err(|e| MelstrideError::InvalidInput(format!("failed to encode request: {e}")))?;
        let (frame_tx, mut frame_rx) = mpsc::unbounded_channel();
        if !register_pending(
            &self.pending,
            &self.alive,
            id,
            PendingSender::Stream(frame_tx),
        ) {
            return Err(MelstrideError::RunnerCrashed(self.crash_message()));
        }

        let write_state = Arc::new(WriteState::new());
        let cancelled = Arc::new(AtomicBool::new(false));
        let mut guard = CancelGuard {
            id,
            armed: true,
            pending: Arc::clone(&self.pending),
            stdin: Arc::clone(&self.stdin),
            alive: Arc::clone(&self.alive),
            write_state: Arc::clone(&write_state),
        };

        let write_deadline = self.deadline_base;
        let stdin = Arc::clone(&self.stdin);
        let task_write_state = Arc::clone(&write_state);
        let write_task = tokio::spawn(async move {
            if task_write_state.is_skipped() {
                return Ok(());
            }
            let mut stdin_guard = stdin.lock().await;
            let Some(w) = stdin_guard.as_mut() else {
                return Err(FrameError::UnexpectedEof);
            };
            if !task_write_state.try_start() {
                return Ok(());
            }
            write_request_async(w, &json, None).await
        });

        let write_result = match tokio::time::timeout(write_deadline, write_task).await {
            Ok(Ok(res)) => res,
            Ok(Err(e)) => Err(FrameError::Io(std::io::Error::other(format!(
                "runner write task failed: {e}"
            )))),
            Err(_elapsed) => {
                guard.armed = false;
                if write_state.try_skip() {
                    let was_pending = self
                        .pending
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .remove(&id)
                        .is_some();
                    if !was_pending && !self.alive.load(Ordering::Acquire) {
                        return match frame_rx.try_recv() {
                            Ok(Err(crash)) => Err(crash),
                            _ => Err(MelstrideError::RunnerCrashed(self.crash_message())),
                        };
                    }
                    return Err(MelstrideError::RunnerTimeout(
                        self.timeout_message(write_deadline),
                    ));
                }
                let handle = self.spawn_stream_deadline_cleanup(id, frame_rx, write_deadline);
                return match handle.await {
                    Ok((_, Err(err))) => Err(err),
                    Ok((_, Ok(_))) => Err(MelstrideError::RunnerTimeout(
                        self.timeout_message(write_deadline),
                    )),
                    Err(e) => Err(MelstrideError::RunnerCrashed(format!(
                        "runner timeout task failed: {e}"
                    ))),
                };
            }
        };

        if let Err(e) = write_result {
            guard.armed = false;
            self.pending
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .remove(&id);
            if self.alive.load(Ordering::Acquire) {
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
            let detail = self.crash_message();
            return Err(MelstrideError::RunnerCrashed(format!(
                "{detail} (write: {e})"
            )));
        }

        Ok(RunnerStream {
            inner: self,
            id,
            frame_rx: Some(frame_rx),
            guard,
            cancelled,
        })
    }
}

/// Bidirectional streaming request handle over a [`RunnerProcess`].
///
/// Registers one request `id`, sends an initial JSON frame (e.g.
/// `stream_begin`), allows sending bounded follow-up frames (e.g.
/// `stream_feed` + PCM, `stream_finalize`) under the same `id`, and receives
/// incremental `Delta` frames plus one terminal `Done` or `Err` frame.
///
/// Dropping a `RunnerStream` before its terminal frame sends
/// `RunnerRequest::Cancel { id }` without leaving partial frames on `stdin`.
pub struct RunnerStream {
    inner: Arc<ProcessInner>,
    id: u64,
    frame_rx: Option<mpsc::UnboundedReceiver<Result<ProcessFrame, MelstrideError>>>,
    guard: CancelGuard,
    cancelled: Arc<AtomicBool>,
}

impl Drop for RunnerStream {
    fn drop(&mut self) {
        self.cancelled.store(true, Ordering::Release);
        // `self.guard` drops next and sends `Cancel { id }` if still armed.
    }
}

impl RunnerStream {
    /// Request identifier assigned to this streaming session.
    pub fn id(&self) -> u64 {
        self.id
    }

    /// Configured base deadline for this runner process.
    pub fn deadline_base(&self) -> Duration {
        self.inner.deadline_base
    }

    /// Send one follow-up JSON frame (and optional trailing binary payload)
    /// under this stream's `id`, atomically preserving whole-frame writes.
    pub async fn send_frame<F>(
        &mut self,
        build_json: F,
        binary: Option<RequestBinary>,
    ) -> Result<(), MelstrideError>
    where
        F: FnOnce(u64) -> Result<Vec<u8>, FrameError>,
    {
        if self.frame_rx.is_none() || !self.inner.alive.load(Ordering::Acquire) {
            return Err(MelstrideError::RunnerCrashed(self.inner.crash_message()));
        }
        let json = build_json(self.id)
            .map_err(|e| MelstrideError::InvalidInput(format!("failed to encode request: {e}")))?;
        let step_write_state = Arc::new(WriteState::new());
        let mut step_guard = StepWriteGuard {
            write_state: Arc::clone(&step_write_state),
            armed: true,
        };

        let write_deadline = self.inner.deadline_base;
        let stdin = Arc::clone(&self.inner.stdin);
        let task_write_state = Arc::clone(&step_write_state);
        let task_cancelled = Arc::clone(&self.cancelled);
        let write_task = tokio::spawn(async move {
            if task_cancelled.load(Ordering::Acquire) || task_write_state.is_skipped() {
                return Ok(());
            }
            let mut stdin_guard = stdin.lock().await;
            let Some(w) = stdin_guard.as_mut() else {
                return Err(FrameError::UnexpectedEof);
            };
            if task_cancelled.load(Ordering::Acquire) || !task_write_state.try_start() {
                return Ok(());
            }
            write_request_async(w, &json, binary.as_ref()).await
        });

        let write_result = match tokio::time::timeout(write_deadline, write_task).await {
            Ok(Ok(res)) => res,
            Ok(Err(e)) => Err(FrameError::Io(std::io::Error::other(format!(
                "runner write task failed: {e}"
            )))),
            Err(_elapsed) => {
                step_guard.armed = false;
                let _ = step_write_state.try_skip();
                return match self.timeout_cleanup(write_deadline).await {
                    Err(err) => Err(err),
                    Ok(_) => Err(MelstrideError::RunnerTimeout(
                        self.inner.timeout_message(write_deadline),
                    )),
                };
            }
        };

        step_guard.armed = false;
        if let Err(e) = write_result {
            self.guard.armed = false;
            self.cancelled.store(true, Ordering::Release);
            self.frame_rx = None;
            self.inner
                .pending
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .remove(&self.id);
            if self.inner.alive.load(Ordering::Acquire) {
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
            let detail = self.inner.crash_message();
            return Err(MelstrideError::RunnerCrashed(format!(
                "{detail} (write: {e})"
            )));
        }

        Ok(())
    }

    fn decode_next_frame(
        &mut self,
        item: Option<Result<ProcessFrame, MelstrideError>>,
    ) -> Result<ProcessStreamEvent, MelstrideError> {
        match item {
            Some(Ok(ProcessFrame::Delta { payload, .. })) => Ok(ProcessStreamEvent::Delta(payload)),
            Some(Ok(ProcessFrame::Done { payload, .. })) => {
                self.guard.armed = false;
                self.frame_rx = None;
                Ok(ProcessStreamEvent::Done(payload))
            }
            Some(Ok(ProcessFrame::Err { error, .. })) => {
                self.guard.armed = false;
                self.frame_rx = None;
                Ok(ProcessStreamEvent::Err(error))
            }
            Some(Err(crash)) => {
                self.guard.armed = false;
                self.frame_rx = None;
                Err(crash)
            }
            None => {
                self.guard.armed = false;
                self.frame_rx = None;
                Err(MelstrideError::RunnerCrashed(self.inner.crash_message()))
            }
        }
    }

    /// Non-blocking poll for the next response frame already queued for this stream.
    pub fn try_recv(&mut self) -> Option<Result<ProcessStreamEvent, MelstrideError>> {
        let rx = self.frame_rx.as_mut()?;
        match rx.try_recv() {
            Ok(frame) => Some(self.decode_next_frame(Some(frame))),
            Err(mpsc::error::TryRecvError::Disconnected) => Some(self.decode_next_frame(None)),
            Err(mpsc::error::TryRecvError::Empty) => None,
        }
    }

    /// Await the next incremental or terminal response frame for this stream.
    pub async fn recv(&mut self) -> Result<ProcessStreamEvent, MelstrideError> {
        let item = match self.frame_rx.as_mut() {
            Some(rx) => rx.recv().await,
            None => None,
        };
        self.decode_next_frame(item)
    }

    /// Cancel an active stream after a step deadline expired, waiting up to
    /// `SHUTDOWN_GRACE` for the runner to honor cancel before killing it.
    pub async fn timeout_cleanup(
        &mut self,
        deadline: Duration,
    ) -> Result<ProcessStreamEvent, MelstrideError> {
        self.guard.armed = false;
        self.cancelled.store(true, Ordering::Release);
        let Some(frame_rx) = self.frame_rx.take() else {
            return Err(MelstrideError::RunnerTimeout(
                self.inner.timeout_message(deadline),
            ));
        };
        let handle = self
            .inner
            .spawn_stream_deadline_cleanup(self.id, frame_rx, deadline);
        match handle.await {
            Ok((_, terminal)) => terminal,
            Err(_) => Err(MelstrideError::RunnerCrashed(
                "runner timeout task failed".into(),
            )),
        }
    }

    /// Terminate the runner after an adapter-level protocol decode failure.
    pub async fn fail_protocol(&mut self, reason: String) {
        self.guard.armed = false;
        self.cancelled.store(true, Ordering::Release);
        self.frame_rx = None;
        self.inner.kill_runner(reason).await;
    }
}

/// Supervised handle to one live runner subprocess speaking protocol v1.
#[derive(Clone)]
pub struct RunnerProcess {
    inner: Arc<ProcessInner>,
}

impl RunnerProcess {
    /// Locate `cfg.bin_name`, spawn it with sanitized environment and piped
    /// stdio, and wait for its `ready` handshake.
    pub async fn spawn(cfg: RunnerProcessConfig<'_>) -> Result<Self, MelstrideError> {
        let bin = runner_binary_path(cfg.runner_dir, cfg.bin_name)?;
        let mut cmd = build_command(&bin, &cfg.args, cfg.extra_env_prefixes);
        let mut child = cmd.spawn().map_err(|e| {
            MelstrideError::Model(format!("failed to spawn runner {}: {e}", bin.display()))
        })?;
        let pid = child.id().unwrap_or(0);
        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| MelstrideError::Model("runner stdin pipe unavailable".into()))?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| MelstrideError::Model("runner stdout pipe unavailable".into()))?;
        let stderr = child
            .stderr
            .take()
            .ok_or_else(|| MelstrideError::Model("runner stderr pipe unavailable".into()))?;

        let stderr_tail = Arc::new(Mutex::new(StderrTail::default()));
        let stderr_task =
            spawn_stderr_task(stderr, cfg.label.to_string(), Arc::clone(&stderr_tail));
        let mut stdout_reader = BufReader::new(stdout);

        let ready = match wait_for_ready(
            &mut stdout_reader,
            &mut child,
            &stderr_tail,
            cfg.ready_timeout,
            cfg.label,
            cfg.bin_name,
        )
        .await
        {
            Ok(ok) => ok,
            Err(err) => {
                let _ = child.start_kill();
                reap_killed_child(child).await;
                let _ = tokio::time::timeout(Duration::from_millis(100), stderr_task).await;
                return Err(err);
            }
        };

        let runner_info = ready.runner_info(pid);
        tracing::info!(
            model = %cfg.label,
            pid,
            variant = %ready.variant,
            backend = %ready.backend,
            device = %ready.device,
            threads = ready.threads,
            load_ms = format_args!("{:.1}", ready.load_ms),
            warmup_ms = format_args!("{:.1}", ready.warmup_ms),
            rss_mb = ready.rss_mb,
            vram_mb = ready.vram_mb,
            "runner ready"
        );

        let pending = Arc::new(Mutex::new(HashMap::new()));
        let alive = Arc::new(AtomicBool::new(true));
        let dead_reason = Arc::new(Mutex::new(None));
        let child_slot = Arc::new(Mutex::new(Some(child)));

        spawn_stdout_task(
            stdout_reader,
            stderr_task,
            cfg.label.to_string(),
            Arc::clone(&pending),
            Arc::clone(&alive),
            Arc::clone(&dead_reason),
            Arc::clone(&stderr_tail),
            Arc::clone(&child_slot),
        );

        let inner = Arc::new(ProcessInner {
            label: cfg.label.to_string(),
            deadline_base: cfg.deadline_base,
            ready,
            info: runner_info,
            stdin: Arc::new(tokio::sync::Mutex::new(Some(stdin))),
            pending,
            next_id: AtomicU64::new(1),
            alive,
            dead_reason,
            stderr_tail,
            child: child_slot,
        });

        Ok(Self { inner })
    }

    /// Send one request frame (plus optional trailing binary frame) and await
    /// its correlated response with cancellation and deadline enforcement.
    pub async fn request<F>(
        &self,
        build_json: F,
        binary: Option<RequestBinary>,
        deadline: Duration,
    ) -> Result<ProcessReply, MelstrideError>
    where
        F: FnOnce(u64) -> Result<Vec<u8>, FrameError>,
    {
        Arc::clone(&self.inner)
            .request(build_json, binary, deadline)
            .await
    }

    /// Send one request frame and receive incremental `done: false` frames
    /// followed by one terminal `done: true` or error frame. Dropping the
    /// returned receiver cancels the in-flight request immediately.
    pub fn request_stream<F>(
        &self,
        build_json: F,
        binary: Option<RequestBinary>,
        step_deadline: Duration,
    ) -> mpsc::Receiver<Result<ProcessStreamEvent, MelstrideError>>
    where
        F: FnOnce(u64) -> Result<Vec<u8>, FrameError>,
    {
        Arc::clone(&self.inner).request_stream(build_json, binary, step_deadline)
    }

    /// Open a bidirectional streaming request by sending its initial JSON frame
    /// and returning a [`RunnerStream`] handle for bounded follow-up writes and
    /// incremental response reads.
    pub async fn open_stream<F>(&self, build_begin_json: F) -> Result<RunnerStream, MelstrideError>
    where
        F: FnOnce(u64) -> Result<Vec<u8>, FrameError>,
    {
        Arc::clone(&self.inner).open_stream(build_begin_json).await
    }

    /// Terminate the runner after an adapter-level protocol decode failure.
    pub async fn fail_protocol(&self, reason: String) {
        self.inner.kill_runner(reason).await;
    }

    /// `false` once the runner subprocess has exited or been killed.
    pub fn is_healthy(&self) -> bool {
        self.inner.alive.load(Ordering::Acquire)
    }

    /// Process metadata reported by the runner in its startup handshake.
    pub fn info(&self) -> &RunnerInfo {
        &self.inner.info
    }

    /// Full `ready` handshake payload from this runner.
    pub fn ready_info(&self) -> &ReadyOk {
        &self.inner.ready
    }

    /// Configured base deadline for requests on this process.
    pub fn deadline_base(&self) -> Duration {
        self.inner.deadline_base
    }
}

fn is_missing_vulkan_loader(exit_code: Option<i32>, tail: &str) -> bool {
    // Windows NTSTATUS STATUS_DLL_NOT_FOUND (0xC0000135) / STATUS_ENTRYPOINT_NOT_FOUND (0xC0000139)
    // and POSIX dynamic linker exit code 127 when libvulkan.so.1 is missing.
    const WIN_STATUS_DLL_NOT_FOUND: i32 = 0xC000_0135u32 as i32;
    const WIN_STATUS_ENTRYPOINT_NOT_FOUND: i32 = 0xC000_0139u32 as i32;
    if matches!(
        exit_code,
        Some(WIN_STATUS_DLL_NOT_FOUND | WIN_STATUS_ENTRYPOINT_NOT_FOUND)
    ) {
        return true;
    }
    let lower = tail.to_ascii_lowercase();
    if lower.contains("libvulkan")
        || lower.contains("vulkan-1.dll")
        || lower.contains("vk_icd")
        || lower.contains("cannot open shared object file")
    {
        return true;
    }
    exit_code == Some(127) && tail.is_empty()
}

fn format_early_exit_error(
    label: &str,
    bin_name: &str,
    exit_code: Option<i32>,
    status_str: &str,
    tail: &str,
) -> String {
    let base = if tail.is_empty() {
        format!("runner for '{label}' exited before ready ({status_str})")
    } else {
        format!("runner for '{label}' exited before ready ({status_str}): {tail}")
    };
    if bin_name == crate::runner::TRANSCRIBE_VULKAN_RUNNER_BIN
        && is_missing_vulkan_loader(exit_code, tail)
    {
        return format!(
            "Vulkan runtime/driver unavailable for '{label}' \
             (missing Vulkan loader/driver library such as libvulkan.so.1 or vulkan-1.dll); \
             refusing CPU fallback (install GPU Vulkan drivers or unset MELSTRIDE_VULKAN_DEVICE \
             to use CPU) — {base}"
        );
    }
    base
}

async fn wait_for_ready(
    stdout: &mut BufReader<ChildStdout>,
    child: &mut Child,
    stderr_tail: &Arc<Mutex<StderrTail>>,
    timeout: Duration,
    label: &str,
    bin_name: &str,
) -> Result<ReadyOk, MelstrideError> {
    let frame = match tokio::time::timeout(timeout, read_frame_async(stdout)).await {
        Ok(Ok(Some((FrameKind::Json, payload)))) => payload,
        Ok(Ok(Some((other, _)))) => {
            return Err(MelstrideError::Model(format!(
                "runner for '{label}' sent unexpected frame kind {other:?} before ready"
            )));
        }
        Ok(Ok(None)) => {
            let status = tokio::time::timeout(FORCED_REAP_TIMEOUT, child.wait())
                .await
                .ok()
                .and_then(Result::ok);
            tokio::time::sleep(Duration::from_millis(20)).await;
            let tail = stderr_tail.lock().unwrap_or_else(|e| e.into_inner()).text();
            let exit_code = status.and_then(|s| s.code());
            let status_str = status
                .map(|s| s.to_string())
                .unwrap_or_else(|| "unknown status".into());
            return Err(MelstrideError::Model(format_early_exit_error(
                label,
                bin_name,
                exit_code,
                &status_str,
                &tail,
            )));
        }
        Ok(Err(e)) => {
            return Err(MelstrideError::Model(format!(
                "runner for '{label}' handshake frame error: {e}"
            )));
        }
        Err(_) => {
            let tail = stderr_tail.lock().unwrap_or_else(|e| e.into_inner()).text();
            return Err(MelstrideError::Model(if tail.is_empty() {
                format!(
                    "runner for '{label}' timed out waiting for ready after {}s",
                    timeout.as_secs()
                )
            } else {
                format!(
                    "runner for '{label}' timed out waiting for ready after {}s: {tail}",
                    timeout.as_secs()
                )
            }));
        }
    };

    let msg: ReadyMessage = serde_json::from_slice(&frame).map_err(|e| {
        MelstrideError::Model(format!("runner for '{label}' sent invalid ready JSON: {e}"))
    })?;
    match msg {
        ReadyMessage::Err { error } => Err(MelstrideError::Model(format!(
            "runner for '{label}' failed to start: {error}"
        ))),
        ReadyMessage::Ok(ok) => {
            if ok.protocol != PROTOCOL_VERSION {
                return Err(MelstrideError::Model(format!(
                    "runner protocol mismatch for '{label}': runner reported protocol {}, \
                     melstride expects protocol {PROTOCOL_VERSION} — rebuild {bin_name}",
                    ok.protocol
                )));
            }
            Ok(ok)
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn spawn_stdout_task(
    mut stdout: BufReader<ChildStdout>,
    stderr_task: tokio::task::JoinHandle<()>,
    label: String,
    pending: Arc<Mutex<PendingMap>>,
    alive: Arc<AtomicBool>,
    dead_reason: Arc<Mutex<Option<String>>>,
    stderr_tail: Arc<Mutex<StderrTail>>,
    child_slot: Arc<Mutex<Option<Child>>>,
) {
    tokio::spawn(async move {
        let mut read_err: Option<String> = None;
        loop {
            match read_frame_async(&mut stdout).await {
                Ok(None) => break,
                Ok(Some((FrameKind::Json, payload))) => match decode_response_frame(payload) {
                    Ok(frame) => {
                        let id = frame.id();
                        match frame {
                            ProcessFrame::Delta { payload, .. } => {
                                let mut map = pending.lock().unwrap_or_else(|e| e.into_inner());
                                match map.get(&id) {
                                    Some(PendingSender::Stream(tx)) => {
                                        if tx.send(Ok(ProcessFrame::Delta { id, payload })).is_err()
                                        {
                                            map.remove(&id);
                                        }
                                    }
                                    Some(PendingSender::Unary(_)) => {
                                        read_err = Some(format!(
                                            "unexpected streaming frame for unary request id={id}"
                                        ));
                                        break;
                                    }
                                    None => {}
                                }
                            }
                            ProcessFrame::Done { payload, .. } => {
                                let sender = pending
                                    .lock()
                                    .unwrap_or_else(|e| e.into_inner())
                                    .remove(&id);
                                match sender {
                                    Some(PendingSender::Unary(tx)) => {
                                        let _ = tx.send(Ok(ProcessResponse::Ok { payload }));
                                    }
                                    Some(PendingSender::Stream(tx)) => {
                                        let _ = tx.send(Ok(ProcessFrame::Done { id, payload }));
                                    }
                                    None => {}
                                }
                            }
                            ProcessFrame::Err { error, .. } => {
                                let sender = pending
                                    .lock()
                                    .unwrap_or_else(|e| e.into_inner())
                                    .remove(&id);
                                match sender {
                                    Some(PendingSender::Unary(tx)) => {
                                        let _ = tx.send(Ok(ProcessResponse::Err { error }));
                                    }
                                    Some(PendingSender::Stream(tx)) => {
                                        let _ = tx.send(Ok(ProcessFrame::Err { id, error }));
                                    }
                                    None => {}
                                }
                            }
                        }
                    }
                    Err(e) => {
                        read_err = Some(e);
                        break;
                    }
                },
                Ok(Some((other, _))) => {
                    read_err = Some(format!("unexpected frame kind {other:?}"));
                    break;
                }
                Err(e) => {
                    read_err = Some(e.to_string());
                    break;
                }
            }
        }

        let was_alive = alive.swap(false, Ordering::AcqRel);
        let maybe_child = child_slot.lock().unwrap_or_else(|e| e.into_inner()).take();

        if let Some(err) = read_err {
            // Protocol or frame error while the runner may still be alive:
            // kill it immediately and fail pending requests before awaiting
            // exit so callers never stall on an orphaned process.
            let mut child_to_reap = maybe_child;
            if let Some(child) = child_to_reap.as_mut() {
                let _ = child.start_kill();
            }

            let tail = stderr_tail.lock().unwrap_or_else(|e| e.into_inner()).text();
            let msg = if tail.is_empty() {
                format!("runner protocol error ({err})")
            } else {
                format!("runner protocol error ({err}): {tail}")
            };

            {
                let mut slot = dead_reason.lock().unwrap_or_else(|e| e.into_inner());
                if slot.is_none() {
                    *slot = Some(msg.clone());
                }
            }
            if was_alive {
                tracing::warn!(model = %label, "{msg}");
            }

            let drained: Vec<_> = pending
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .drain()
                .collect();
            for (_, sender) in drained {
                sender.send_crash(MelstrideError::RunnerCrashed(msg.clone()));
            }

            if let Some(child) = child_to_reap {
                reap_killed_child(child).await;
            }
            let _ = tokio::time::timeout(Duration::from_millis(100), stderr_task).await;
            return;
        }

        let status_text = if let Some(mut child) = maybe_child {
            match tokio::time::timeout(FORCED_REAP_TIMEOUT, child.wait()).await {
                Ok(Ok(s)) => s.to_string(),
                Ok(Err(e)) => format!("wait error: {e}"),
                Err(_) => {
                    let _ = child.start_kill();
                    tokio::spawn(reap_killed_child(child));
                    "stdout closed without exit".into()
                }
            }
        } else {
            "terminated".to_string()
        };

        // Allow stderr reader to finish draining the crash message before reading tail.
        let _ = tokio::time::timeout(Duration::from_millis(100), stderr_task).await;
        let tail = stderr_tail.lock().unwrap_or_else(|e| e.into_inner()).text();

        let msg = if tail.is_empty() {
            format!("runner exited ({status_text})")
        } else {
            format!("runner exited ({status_text}): {tail}")
        };

        {
            let mut slot = dead_reason.lock().unwrap_or_else(|e| e.into_inner());
            if slot.is_none() {
                *slot = Some(msg.clone());
            }
        }
        if was_alive {
            tracing::warn!(model = %label, "{msg}");
        }

        let drained: Vec<_> = pending
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .drain()
            .collect();
        for (_, sender) in drained {
            sender.send_crash(MelstrideError::RunnerCrashed(msg.clone()));
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use melstride_core::runner::{RunnerResponse, RunnerTimings, TranscribeOk, bytes_to_pcm};

    #[test]
    fn registration_waiting_on_teardown_cannot_escape_pending_drain() {
        let pending = Arc::new(Mutex::new(HashMap::new()));
        let alive = Arc::new(AtomicBool::new(true));
        let mut locked = pending.lock().unwrap();
        let (started_tx, started_rx) = std::sync::mpsc::channel();
        let thread_pending = pending.clone();
        let thread_alive = alive.clone();
        let (tx, mut rx) = oneshot::channel();
        let registration = std::thread::spawn(move || {
            // Simulate the old optimistic health check before teardown.
            assert!(thread_alive.load(Ordering::Acquire));
            started_tx.send(()).unwrap();
            register_pending(&thread_pending, &thread_alive, 1, PendingSender::Unary(tx))
        });
        started_rx.recv().unwrap();
        alive.store(false, Ordering::Release);
        locked.clear();
        drop(locked);
        assert!(!registration.join().unwrap());
        assert!(pending.lock().unwrap().is_empty());
        assert!(matches!(
            rx.try_recv(),
            Err(oneshot::error::TryRecvError::Closed)
        ));
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn dropped_request_before_stdin_lock_never_writes_transcribe_frame() {
        // A pipe echo process lets us inspect the exact wire, independently of
        // whether the fake engine happens to process a queued cancellation.
        let mut child = Command::new("/bin/cat")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .kill_on_drop(true)
            .spawn()
            .unwrap();
        let stdin = child.stdin.take().unwrap();
        let mut stdout = child.stdout.take().unwrap();
        let ready: ReadyOk = serde_json::from_value(serde_json::json!({"protocol": 1})).unwrap();
        let inner = Arc::new(ProcessInner {
            label: "wire-test".into(),
            deadline_base: Duration::from_secs(5),
            info: ready.runner_info(child.id().unwrap()),
            ready,
            stdin: Arc::new(tokio::sync::Mutex::new(Some(stdin))),
            pending: Arc::new(Mutex::new(HashMap::new())),
            next_id: AtomicU64::new(1),
            alive: Arc::new(AtomicBool::new(true)),
            dead_reason: Arc::new(Mutex::new(None)),
            stderr_tail: Arc::new(Mutex::new(StderrTail::default())),
            child: Arc::new(Mutex::new(None)),
        });
        let locked = inner.stdin.lock().await;
        let mut request = Box::pin(inner.clone().request(
            |id| {
                serde_json::to_vec(&RunnerRequest::Transcribe { id, language: None })
                    .map_err(FrameError::from)
            },
            Some(RequestBinary::Pcm(vec![0.1; 1600])),
            Duration::from_secs(5),
        ));
        std::future::poll_fn(|cx| {
            assert!(std::future::Future::poll(request.as_mut(), cx).is_pending());
            std::task::Poll::Ready(())
        })
        .await;
        drop(request);
        drop(locked);
        let (kind, payload) =
            tokio::time::timeout(Duration::from_secs(2), read_frame_async(&mut stdout))
                .await
                .unwrap()
                .unwrap()
                .unwrap();
        assert_eq!(kind, FrameKind::Json);
        assert_eq!(
            serde_json::from_slice::<RunnerRequest>(&payload).unwrap(),
            RunnerRequest::Cancel { id: 1 }
        );
        assert!(
            tokio::time::timeout(Duration::from_millis(100), read_frame_async(&mut stdout))
                .await
                .is_err(),
            "cancelled request must not write a Transcribe or PCM frame after Cancel"
        );
        assert!(inner.pending.lock().unwrap().is_empty());
        drop(inner);
        child.kill().await.unwrap();
    }

    #[test]
    fn env_allowlist_strips_secrets() {
        let extra = crate::runner::TRANSCRIBE_EXTRA_ENV;
        let cpu_extra = crate::runner::TRANSCRIBE_CPU_EXTRA_ENV;
        assert!(allowed_env_key("PATH", extra));
        assert!(allowed_env_key("HOME", extra));
        assert!(allowed_env_key("LANG", extra));
        assert!(allowed_env_key("XDG_CACHE_HOME", extra));
        assert!(allowed_env_key("TRANSCRIBE_NO_MMAP", extra));
        assert!(allowed_env_key("MELSTRIDE_VULKAN_DEVICE", extra));
        assert!(allowed_env_key("VK_ICD_FILENAMES", extra));
        assert!(allowed_env_key("VK_DRIVER_FILES", extra));
        assert!(!allowed_env_key("TRANSCRIBE_NO_MMAP", &[]));
        assert!(!allowed_env_key("MELSTRIDE_VULKAN_DEVICE", &[]));
        assert!(!allowed_env_key("MELSTRIDE_VULKAN_DEVICE", cpu_extra));
        assert!(!allowed_env_key("VK_ICD_FILENAMES", cpu_extra));
        assert!(!allowed_env_key("VK_DRIVER_FILES", cpu_extra));
        assert!(!allowed_env_key("MELSTRIDE_VULKAN_DEVICE_EXTRA", extra));
        assert!(!allowed_env_key("MELSTRIDE_API_KEY", extra));
        assert!(!allowed_env_key("MELSTRIDE_ASR_API_KEY", extra));
        assert!(!allowed_env_key("VK_SECRET", extra));
        assert!(!allowed_env_key("OPENAI_API_KEY", extra));
        assert!(!allowed_env_key("AWS_SECRET_ACCESS_KEY", extra));

        // Windows platform allowlist: forwards loader/shader-cache system vars & case-insensitive Vulkan vars, strips secrets.
        for key in [
            "Path",
            "SystemRoot",
            "SYSTEMDRIVE",
            "WINDIR",
            "LOCALAPPDATA",
            "APPDATA",
            "USERPROFILE",
            "PROGRAMDATA",
            "melstride_vulkan_device",
            "vk_icd_filenames",
            "vk_driver_files",
            "transcribe_no_mmap",
        ] {
            assert!(
                allowed_env_key_for_platform(key, extra, true),
                "Windows should allow {key}"
            );
        }
        for secret in [
            "melstride_api_key",
            "MELSTRIDE_API_KEY",
            "MELSTRIDE_ASR_API_KEY",
            "OPENAI_API_KEY",
            "AWS_SECRET_ACCESS_KEY",
            "VK_SECRET",
            "MELSTRIDE_VULKAN_DEVICE_EXTRA",
        ] {
            assert!(
                !allowed_env_key_for_platform(secret, extra, true),
                "Windows must strip {secret}"
            );
        }
        assert!(!allowed_env_key_for_platform(
            "melstride_vulkan_device",
            cpu_extra,
            true
        ));
    }

    #[test]
    fn runner_lookup_supports_managed_vulkan_and_windows_exe_and_dll_dirs() {
        let managed = Path::new("/data/runners");
        let exe_dir = Path::new("/host/python");
        let dll_dir = Path::new("/sdk/melstride-dll");
        let custom = Path::new("/custom/runners");

        // Linux: managed dir wins over exe dir; CPU and Vulkan binaries stay strictly separated.
        let vk_linux = managed.join("melstride-runner-transcribe-vulkan");
        let cpu_linux = exe_dir.join("melstride-runner-transcribe");
        let found_vk = resolve_runner_binary_with(
            None,
            Some(managed),
            Some(exe_dir),
            None,
            crate::runner::TRANSCRIBE_VULKAN_RUNNER_BIN,
            "",
            |p| p == vk_linux || p == cpu_linux,
        )
        .unwrap();
        assert_eq!(found_vk, vk_linux);

        // Having only CPU binary never satisfies Vulkan runner lookup.
        let err = resolve_runner_binary_with(
            None,
            Some(managed),
            Some(exe_dir),
            None,
            crate::runner::TRANSCRIBE_VULKAN_RUNNER_BIN,
            "",
            |p| p == cpu_linux,
        )
        .unwrap_err()
        .to_string();
        assert!(
            err.contains("melstride backend install transcribe-vulkan")
                && err.contains("refusing CPU fallback"),
            "{err}"
        );

        // Having only Vulkan binary never satisfies CPU runner lookup.
        assert!(
            resolve_runner_binary_with(
                None,
                Some(managed),
                Some(exe_dir),
                None,
                crate::runner::TRANSCRIBE_RUNNER_BIN,
                "",
                |p| p == vk_linux,
            )
            .is_err()
        );

        // Windows: appends .exe (without doubling) and falls back from host exe dir (e.g. python.exe)
        // to the loaded DLL directory (e.g. melstride_ffi.dll).
        let dll_vk_win = dll_dir.join("melstride-runner-transcribe-vulkan.exe");
        let found_dll = resolve_runner_binary_with(
            None,
            Some(managed),
            Some(exe_dir),
            Some(dll_dir),
            crate::runner::TRANSCRIBE_VULKAN_RUNNER_BIN,
            ".exe",
            |p| p == dll_vk_win,
        )
        .unwrap();
        assert_eq!(found_dll, dll_vk_win);

        // Windows managed install takes precedence over exe/DLL siblings.
        let managed_vk_win = managed.join("melstride-runner-transcribe-vulkan.exe");
        let found_managed = resolve_runner_binary_with(
            None,
            Some(managed),
            Some(exe_dir),
            Some(dll_dir),
            crate::runner::TRANSCRIBE_VULKAN_RUNNER_BIN,
            ".exe",
            |p| p == managed_vk_win || p == dll_vk_win,
        )
        .unwrap();
        assert_eq!(found_managed, managed_vk_win);

        // Explicit runner_dir never falls back to managed, exe, or DLL dirs.
        assert!(
            resolve_runner_binary_with(
                Some(custom),
                Some(managed),
                Some(exe_dir),
                Some(dll_dir),
                crate::runner::TRANSCRIBE_VULKAN_RUNNER_BIN,
                ".exe",
                |p| p == managed_vk_win || p == dll_vk_win,
            )
            .is_err()
        );

        // No double .exe suffix.
        assert_eq!(
            runner_filename("melstride-runner-transcribe-vulkan", ".exe"),
            "melstride-runner-transcribe-vulkan.exe"
        );
        assert_eq!(
            runner_filename("melstride-runner-transcribe-vulkan.EXE", ".exe"),
            "melstride-runner-transcribe-vulkan.EXE"
        );
    }

    #[test]
    fn early_exit_diagnostics_identify_missing_vulkan_driver_on_linux_and_windows() {
        let linux_msg = format_early_exit_error(
            "whisper:tiny",
            crate::runner::TRANSCRIBE_VULKAN_RUNNER_BIN,
            Some(127),
            "exit status: 127",
            "melstride-runner-transcribe-vulkan: error while loading shared libraries: libvulkan.so.1: cannot open shared object file: No such file or directory",
        );
        assert!(
            linux_msg.contains("Vulkan runtime/driver unavailable")
                && linux_msg.contains("refusing CPU fallback")
                && linux_msg.contains("libvulkan.so.1"),
            "{linux_msg}"
        );

        let win_dll_not_found = 0xC000_0135u32 as i32;
        let windows_msg = format_early_exit_error(
            "whisper:tiny",
            crate::runner::TRANSCRIBE_VULKAN_RUNNER_BIN,
            Some(win_dll_not_found),
            "exit code: 0xc0000135",
            "",
        );
        assert!(
            windows_msg.contains("Vulkan runtime/driver unavailable")
                && windows_msg.contains("vulkan-1.dll")
                && windows_msg.contains("refusing CPU fallback"),
            "{windows_msg}"
        );

        // CPU runner keeps standard message without misleading Vulkan text.
        let cpu_msg = format_early_exit_error(
            "whisper:tiny",
            crate::runner::TRANSCRIBE_RUNNER_BIN,
            Some(1),
            "exit status: 1",
            "model file corrupt",
        );
        assert!(!cpu_msg.contains("Vulkan"), "{cpu_msg}");
    }

    #[test]
    fn stderr_tail_keeps_last_4kb() {
        let mut tail = StderrTail::default();
        tail.push(&vec![b'a'; 3000]);
        tail.push(&vec![b'b'; 2000]);
        let s = tail.text();
        assert_eq!(s.len(), STDERR_TAIL_MAX);
        assert!(s.ends_with(&"b".repeat(2000)));
        assert!(s.starts_with(&"a".repeat(STDERR_TAIL_MAX - 2000)));
    }

    #[test]
    fn missing_runner_names_path_and_build_command() {
        let dir = std::env::temp_dir().join(format!("melstride-no-runner-{}", std::process::id()));
        let err = runner_binary_path(Some(&dir), "melstride-runner-transcribe").unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains(&dir.display().to_string()), "{msg}");
        assert!(msg.contains("cargo build"), "{msg}");
    }

    #[test]
    fn decode_response_frame_validates_ok_streaming_and_error_envelopes() {
        let ok_bytes = serde_json::to_vec(&serde_json::json!({
            "id": 7,
            "ok": true,
            "text": "hi"
        }))
        .unwrap();
        match decode_response_frame(ok_bytes.clone()).unwrap() {
            ProcessFrame::Done { id, payload } => {
                assert_eq!(id, 7);
                assert_eq!(payload, ok_bytes);
            }
            _ => panic!("expected Done"),
        }

        let delta_bytes = serde_json::to_vec(&serde_json::json!({
            "id": 7,
            "ok": true,
            "done": false,
            "delta": "hel"
        }))
        .unwrap();
        match decode_response_frame(delta_bytes.clone()).unwrap() {
            ProcessFrame::Delta { id, payload } => {
                assert_eq!(id, 7);
                assert_eq!(payload, delta_bytes);
            }
            _ => panic!("expected Delta"),
        }

        let err_bytes = serde_json::to_vec(&serde_json::json!({
            "id": 8,
            "ok": false,
            "error": { "kind": "invalid_input", "message": "bad" }
        }))
        .unwrap();
        match decode_response_frame(err_bytes).unwrap() {
            ProcessFrame::Err { id, error } => {
                assert_eq!(id, 8);
                assert_eq!(error.kind, RunnerErrorKind::InvalidInput);
                assert_eq!(error.message, "bad");
            }
            _ => panic!("expected Err"),
        }

        let missing_err = serde_json::to_vec(&serde_json::json!({
            "id": 9,
            "ok": false
        }))
        .unwrap();
        assert!(decode_response_frame(missing_err).is_err());
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn dropped_stream_request_before_stdin_lock_never_writes_chat_frame() {
        use melstride_core::capability::{ChatMessage, ChatRole};

        let mut child = Command::new("/bin/cat")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .kill_on_drop(true)
            .spawn()
            .unwrap();
        let stdin = child.stdin.take().unwrap();
        let mut stdout = child.stdout.take().unwrap();
        let ready: ReadyOk = serde_json::from_value(serde_json::json!({"protocol": 1})).unwrap();
        let inner = Arc::new(ProcessInner {
            label: "stream-wire-test".into(),
            deadline_base: Duration::from_secs(5),
            info: ready.runner_info(child.id().unwrap()),
            ready,
            stdin: Arc::new(tokio::sync::Mutex::new(Some(stdin))),
            pending: Arc::new(Mutex::new(HashMap::new())),
            next_id: AtomicU64::new(1),
            alive: Arc::new(AtomicBool::new(true)),
            dead_reason: Arc::new(Mutex::new(None)),
            stderr_tail: Arc::new(Mutex::new(StderrTail::default())),
            child: Arc::new(Mutex::new(None)),
        });
        let locked = inner.stdin.lock().await;
        let rx = inner.clone().request_stream(
            |id| {
                serde_json::to_vec(&RunnerRequest::Chat {
                    id,
                    messages: vec![ChatMessage {
                        role: ChatRole::User,
                        content: "hello".into(),
                    }],
                    max_tokens: None,
                    temperature: None,
                })
                .map_err(FrameError::from)
            },
            None,
            Duration::from_secs(5),
        );
        // Let the spawned driver task start and park on the stdin mutex before dropping rx.
        tokio::task::yield_now().await;
        drop(rx);
        tokio::task::yield_now().await;
        drop(locked);

        let (kind, payload) =
            tokio::time::timeout(Duration::from_secs(2), read_frame_async(&mut stdout))
                .await
                .unwrap()
                .unwrap()
                .unwrap();
        assert_eq!(kind, FrameKind::Json);
        assert_eq!(
            serde_json::from_slice::<RunnerRequest>(&payload).unwrap(),
            RunnerRequest::Cancel { id: 1 }
        );
        assert!(
            tokio::time::timeout(Duration::from_millis(100), read_frame_async(&mut stdout))
                .await
                .is_err(),
            "cancelled stream request must not write a Chat frame after Cancel"
        );
        assert!(inner.pending.lock().unwrap().is_empty());
        drop(inner);
        child.kill().await.unwrap();
    }

    #[test]
    fn write_state_transitions_are_mutually_exclusive() {
        let skipped = WriteState::new();
        assert!(!skipped.is_skipped());
        assert!(skipped.try_skip());
        assert!(skipped.is_skipped());
        assert!(!skipped.try_start());
        assert!(!skipped.try_skip());

        let started = WriteState::new();
        assert!(started.try_start());
        assert!(!started.is_skipped());
        assert!(!started.try_skip());
        assert!(!started.try_start());
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn unary_write_timeout_before_stdin_lock_keeps_runner_alive() {
        let mut child = Command::new("/bin/cat")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .kill_on_drop(true)
            .spawn()
            .unwrap();
        let stdin = child.stdin.take().unwrap();
        let mut stdout = child.stdout.take().unwrap();
        let ready: ReadyOk = serde_json::from_value(serde_json::json!({"protocol": 1})).unwrap();
        let inner = Arc::new(ProcessInner {
            label: "unary-write-timeout-test".into(),
            deadline_base: Duration::from_millis(50),
            info: ready.runner_info(child.id().unwrap()),
            ready,
            stdin: Arc::new(tokio::sync::Mutex::new(Some(stdin))),
            pending: Arc::new(Mutex::new(HashMap::new())),
            next_id: AtomicU64::new(1),
            alive: Arc::new(AtomicBool::new(true)),
            dead_reason: Arc::new(Mutex::new(None)),
            stderr_tail: Arc::new(Mutex::new(StderrTail::default())),
            child: Arc::new(Mutex::new(Some(child))),
        });

        let locked = inner.stdin.lock().await;
        let started = Instant::now();
        let err = inner
            .clone()
            .request(
                |id| {
                    serde_json::to_vec(&RunnerRequest::Transcribe { id, language: None })
                        .map_err(FrameError::from)
                },
                Some(RequestBinary::Pcm(vec![0.1; 1600])),
                Duration::from_secs(5),
            )
            .await
            .unwrap_err();

        assert!(
            matches!(err, MelstrideError::RunnerTimeout(_)),
            "expected RunnerTimeout, got {err:?}"
        );
        assert!(
            started.elapsed() < SHUTDOWN_GRACE,
            "write timeout stalled for {:?}",
            started.elapsed()
        );
        assert!(inner.pending.lock().unwrap().is_empty());

        drop(locked);

        assert!(
            tokio::time::timeout(Duration::from_millis(100), read_frame_async(&mut stdout))
                .await
                .is_err(),
            "skipped write-timeout request must not write request or Cancel frames"
        );
        assert!(inner.alive.load(Ordering::Acquire));
        assert!(inner.dead_reason.lock().unwrap().is_none());
        assert!(inner.stdin.lock().await.is_some());
        {
            let mut child_guard = inner.child.lock().unwrap();
            let child = child_guard
                .as_mut()
                .expect("runner child must not be taken");
            assert!(
                child.try_wait().unwrap().is_none(),
                "healthy runner child must still be running"
            );
        }

        let mut child = inner.child.lock().unwrap().take().unwrap();
        drop(inner);
        child.kill().await.unwrap();
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn stream_write_timeout_before_stdin_lock_keeps_runner_alive() {
        use melstride_core::capability::{ChatMessage, ChatRole};

        let mut child = Command::new("/bin/cat")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .kill_on_drop(true)
            .spawn()
            .unwrap();
        let stdin = child.stdin.take().unwrap();
        let mut stdout = child.stdout.take().unwrap();
        let ready: ReadyOk = serde_json::from_value(serde_json::json!({"protocol": 1})).unwrap();
        let inner = Arc::new(ProcessInner {
            label: "stream-write-timeout-test".into(),
            deadline_base: Duration::from_millis(50),
            info: ready.runner_info(child.id().unwrap()),
            ready,
            stdin: Arc::new(tokio::sync::Mutex::new(Some(stdin))),
            pending: Arc::new(Mutex::new(HashMap::new())),
            next_id: AtomicU64::new(1),
            alive: Arc::new(AtomicBool::new(true)),
            dead_reason: Arc::new(Mutex::new(None)),
            stderr_tail: Arc::new(Mutex::new(StderrTail::default())),
            child: Arc::new(Mutex::new(Some(child))),
        });

        let locked = inner.stdin.lock().await;
        let started = Instant::now();
        let mut rx = inner.clone().request_stream(
            |id| {
                serde_json::to_vec(&RunnerRequest::Chat {
                    id,
                    messages: vec![ChatMessage {
                        role: ChatRole::User,
                        content: "hello".into(),
                    }],
                    max_tokens: None,
                    temperature: None,
                })
                .map_err(FrameError::from)
            },
            None,
            Duration::from_secs(5),
        );

        let err = rx
            .recv()
            .await
            .expect("stream must emit timeout error")
            .unwrap_err();
        assert!(
            matches!(err, MelstrideError::RunnerTimeout(_)),
            "expected RunnerTimeout, got {err:?}"
        );
        assert!(
            started.elapsed() < SHUTDOWN_GRACE,
            "stream write timeout stalled for {:?}",
            started.elapsed()
        );
        assert!(rx.recv().await.is_none());
        assert!(inner.pending.lock().unwrap().is_empty());

        drop(locked);

        assert!(
            tokio::time::timeout(Duration::from_millis(100), read_frame_async(&mut stdout))
                .await
                .is_err(),
            "skipped stream write-timeout request must not write request or Cancel frames"
        );
        assert!(inner.alive.load(Ordering::Acquire));
        assert!(inner.dead_reason.lock().unwrap().is_none());
        assert!(inner.stdin.lock().await.is_some());
        {
            let mut child_guard = inner.child.lock().unwrap();
            let child = child_guard
                .as_mut()
                .expect("runner child must not be taken");
            assert!(
                child.try_wait().unwrap().is_none(),
                "healthy runner child must still be running"
            );
        }

        let mut child = inner.child.lock().unwrap().take().unwrap();
        drop(inner);
        child.kill().await.unwrap();
    }

    #[tokio::test]
    async fn async_codec_roundtrip() {
        let mut wire = Vec::new();
        let req = RunnerRequest::Transcribe {
            id: 5,
            language: Some("en".into()),
        };
        let req_bytes = serde_json::to_vec(&req).unwrap();
        let samples = vec![-0.5f32, 0.0, 0.25, 1.0];
        let binary = RequestBinary::Pcm(samples.clone());
        write_request_async(&mut wire, &req_bytes, Some(&binary))
            .await
            .unwrap();
        let resp = RunnerResponse::Ok {
            id: 5,
            output: TranscribeOk {
                text: "ok".into(),
                language: "en".into(),
                duration_s: 0.25,
                segments: vec![],
                timings: RunnerTimings {
                    mel_ms: 1.0,
                    encode_ms: 2.0,
                    decode_ms: 3.0,
                    run_ms: Some(6.0),
                },
            },
        };
        write_json_async(&mut wire, &resp).await.unwrap();

        let mut cursor = std::io::Cursor::new(wire);
        let (k1, p1) = read_frame_async(&mut cursor).await.unwrap().unwrap();
        assert_eq!(k1, FrameKind::Json);
        assert_eq!(serde_json::from_slice::<RunnerRequest>(&p1).unwrap(), req);

        let (k2, p2) = read_frame_async(&mut cursor).await.unwrap().unwrap();
        assert_eq!(k2, FrameKind::Pcm);
        assert_eq!(bytes_to_pcm(&p2).unwrap(), samples);

        let (k3, p3) = read_frame_async(&mut cursor).await.unwrap().unwrap();
        assert_eq!(k3, FrameKind::Json);
        assert_eq!(serde_json::from_slice::<RunnerResponse>(&p3).unwrap(), resp);

        assert!(read_frame_async(&mut cursor).await.unwrap().is_none());
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn dropped_open_stream_before_stdin_lock_never_writes_stream_begin_frame() {
        let mut child = Command::new("/bin/cat")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .kill_on_drop(true)
            .spawn()
            .unwrap();
        let stdin = child.stdin.take().unwrap();
        let mut stdout = child.stdout.take().unwrap();
        let ready: ReadyOk =
            serde_json::from_value(serde_json::json!({"protocol": 1, "supports_streaming": true}))
                .unwrap();
        let inner = Arc::new(ProcessInner {
            label: "open-stream-wire-test".into(),
            deadline_base: Duration::from_secs(5),
            info: ready.runner_info(child.id().unwrap()),
            ready,
            stdin: Arc::new(tokio::sync::Mutex::new(Some(stdin))),
            pending: Arc::new(Mutex::new(HashMap::new())),
            next_id: AtomicU64::new(1),
            alive: Arc::new(AtomicBool::new(true)),
            dead_reason: Arc::new(Mutex::new(None)),
            stderr_tail: Arc::new(Mutex::new(StderrTail::default())),
            child: Arc::new(Mutex::new(None)),
        });
        let locked = inner.stdin.lock().await;
        let mut open = Box::pin(inner.clone().open_stream(|id| {
            serde_json::to_vec(&RunnerRequest::StreamBegin { id, language: None })
                .map_err(FrameError::from)
        }));
        std::future::poll_fn(|cx| {
            assert!(std::future::Future::poll(open.as_mut(), cx).is_pending());
            std::task::Poll::Ready(())
        })
        .await;
        drop(open);
        drop(locked);

        let (kind, payload) =
            tokio::time::timeout(Duration::from_secs(2), read_frame_async(&mut stdout))
                .await
                .unwrap()
                .unwrap()
                .unwrap();
        assert_eq!(kind, FrameKind::Json);
        assert_eq!(
            serde_json::from_slice::<RunnerRequest>(&payload).unwrap(),
            RunnerRequest::Cancel { id: 1 }
        );
        assert!(
            tokio::time::timeout(Duration::from_millis(100), read_frame_async(&mut stdout))
                .await
                .is_err(),
            "cancelled open_stream must not write StreamBegin after Cancel"
        );
        assert!(inner.pending.lock().unwrap().is_empty());
        drop(inner);
        child.kill().await.unwrap();
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn open_stream_write_timeout_before_stdin_lock_keeps_runner_alive() {
        let mut child = Command::new("/bin/cat")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .kill_on_drop(true)
            .spawn()
            .unwrap();
        let stdin = child.stdin.take().unwrap();
        let mut stdout = child.stdout.take().unwrap();
        let ready: ReadyOk =
            serde_json::from_value(serde_json::json!({"protocol": 1, "supports_streaming": true}))
                .unwrap();
        let inner = Arc::new(ProcessInner {
            label: "open-stream-timeout-test".into(),
            deadline_base: Duration::from_millis(50),
            info: ready.runner_info(child.id().unwrap()),
            ready,
            stdin: Arc::new(tokio::sync::Mutex::new(Some(stdin))),
            pending: Arc::new(Mutex::new(HashMap::new())),
            next_id: AtomicU64::new(1),
            alive: Arc::new(AtomicBool::new(true)),
            dead_reason: Arc::new(Mutex::new(None)),
            stderr_tail: Arc::new(Mutex::new(StderrTail::default())),
            child: Arc::new(Mutex::new(Some(child))),
        });

        let locked = inner.stdin.lock().await;
        let started = Instant::now();
        let err = inner
            .clone()
            .open_stream(|id| {
                serde_json::to_vec(&RunnerRequest::StreamBegin { id, language: None })
                    .map_err(FrameError::from)
            })
            .await
            .err()
            .expect("open_stream must time out while stdin is locked");
        assert!(
            matches!(err, MelstrideError::RunnerTimeout(_)),
            "expected RunnerTimeout, got {err:?}"
        );
        assert!(started.elapsed() < SHUTDOWN_GRACE);
        assert!(inner.pending.lock().unwrap().is_empty());

        drop(locked);
        assert!(
            tokio::time::timeout(Duration::from_millis(100), read_frame_async(&mut stdout))
                .await
                .is_err(),
            "skipped open_stream write timeout must not write StreamBegin or Cancel"
        );
        assert!(inner.alive.load(Ordering::Acquire));
        assert!(inner.dead_reason.lock().unwrap().is_none());

        let mut child = inner.child.lock().unwrap().take().unwrap();
        drop(inner);
        child.kill().await.unwrap();
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn dropped_runner_stream_sends_cancel_and_skips_unstarted_followup_write() {
        let mut child = Command::new("/bin/cat")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .kill_on_drop(true)
            .spawn()
            .unwrap();
        let stdin = child.stdin.take().unwrap();
        let mut stdout = child.stdout.take().unwrap();
        let ready: ReadyOk =
            serde_json::from_value(serde_json::json!({"protocol": 1, "supports_streaming": true}))
                .unwrap();
        let inner = Arc::new(ProcessInner {
            label: "runner-stream-followup-wire-test".into(),
            deadline_base: Duration::from_secs(5),
            info: ready.runner_info(child.id().unwrap()),
            ready,
            stdin: Arc::new(tokio::sync::Mutex::new(Some(stdin))),
            pending: Arc::new(Mutex::new(HashMap::new())),
            next_id: AtomicU64::new(1),
            alive: Arc::new(AtomicBool::new(true)),
            dead_reason: Arc::new(Mutex::new(None)),
            stderr_tail: Arc::new(Mutex::new(StderrTail::default())),
            child: Arc::new(Mutex::new(None)),
        });

        let mut stream = inner
            .clone()
            .open_stream(|id| {
                serde_json::to_vec(&RunnerRequest::StreamBegin { id, language: None })
                    .map_err(FrameError::from)
            })
            .await
            .unwrap();

        // First frame on wire is StreamBegin.
        let (k1, p1) = tokio::time::timeout(Duration::from_secs(2), read_frame_async(&mut stdout))
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        assert_eq!(k1, FrameKind::Json);
        assert_eq!(
            serde_json::from_slice::<RunnerRequest>(&p1).unwrap(),
            RunnerRequest::StreamBegin {
                id: 1,
                language: None,
            }
        );

        // Hold stdin lock while polling a follow-up StreamFeed, then drop both
        // the send future and the stream: only Cancel may appear, never StreamFeed.
        let locked = inner.stdin.lock().await;
        {
            let mut feed = Box::pin(stream.send_frame(
                |id| {
                    serde_json::to_vec(&RunnerRequest::StreamFeed { id }).map_err(FrameError::from)
                },
                Some(RequestBinary::Pcm(vec![0.1; 160])),
            ));
            std::future::poll_fn(|cx| {
                assert!(std::future::Future::poll(feed.as_mut(), cx).is_pending());
                std::task::Poll::Ready(())
            })
            .await;
            drop(feed);
        }
        drop(stream);
        drop(locked);

        let (k2, p2) = tokio::time::timeout(Duration::from_secs(2), read_frame_async(&mut stdout))
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        assert_eq!(k2, FrameKind::Json);
        assert_eq!(
            serde_json::from_slice::<RunnerRequest>(&p2).unwrap(),
            RunnerRequest::Cancel { id: 1 }
        );
        assert!(
            tokio::time::timeout(Duration::from_millis(100), read_frame_async(&mut stdout))
                .await
                .is_err(),
            "dropped stream must not write StreamFeed or PCM after Cancel"
        );
        assert!(inner.pending.lock().unwrap().is_empty());
        drop(inner);
        child.kill().await.unwrap();
    }
}
