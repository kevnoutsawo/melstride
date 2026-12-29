//! Subprocess runner wire protocol: length-prefixed framing and JSON messages.
//!
//! Transport (D3): stdin/stdout pipes carrying frames of
//! `[u32 LE length][u8 kind][payload]`, where kind `1` is UTF-8 JSON and
//! kind `2` is raw 16 kHz mono `f32` LE PCM belonging to the preceding JSON
//! request. Blocking `Read`/`Write` helpers live here; `melstride` reuses
//! [`encode_header`] / [`decode_header`] and the message types over Tokio pipes.

use std::io::{ErrorKind, Read, Write};

use serde::{Deserialize, Deserializer, Serialize, Serializer};
use thiserror::Error;

use crate::TranscriptionSegment;
use crate::capability::ChatMessage;

/// Wire protocol version. `melstride` rejects a runner reporting any other value.
pub const PROTOCOL_VERSION: u32 = 1;

/// Maximum payload bytes per PCM frame (512 MiB — an hour of 16 kHz f32 PCM is ~230 MB).
pub const MAX_FRAME_LEN: usize = 512 * 1024 * 1024;

/// Maximum payload bytes per streaming `stream_feed` PCM frame (256 KiB = 65,536 samples ≈ 4.1 s at 16 kHz).
pub const MAX_STREAM_PCM_FRAME_LEN: usize = 256 * 1024;

/// Maximum `f32` samples per streaming `stream_feed` PCM frame.
pub const MAX_STREAM_PCM_SAMPLES: usize = MAX_STREAM_PCM_FRAME_LEN / 4;

/// Maximum payload bytes per JSON frame (1 MiB) so corrupt headers cannot trigger huge allocations.
pub const MAX_JSON_FRAME_LEN: usize = 1024 * 1024;

/// Maximum payload length permitted for `kind`.
pub const fn max_frame_len(kind: FrameKind) -> usize {
    match kind {
        FrameKind::Json => MAX_JSON_FRAME_LEN,
        FrameKind::Pcm => MAX_FRAME_LEN,
    }
}

/// Size of the fixed frame prefix (`u32` LE length + `u8` kind).
pub const FRAME_HEADER_LEN: usize = 5;

/// Frame payload discriminator.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FrameKind {
    Json = 1,
    Pcm = 2,
}

impl TryFrom<u8> for FrameKind {
    type Error = FrameError;

    fn try_from(value: u8) -> Result<Self, Self::Error> {
        match value {
            1 => Ok(Self::Json),
            2 => Ok(Self::Pcm),
            other => Err(FrameError::UnknownKind(other)),
        }
    }
}

/// Errors produced by frame encoding, decoding, or wire validation.
#[derive(Debug, Error)]
pub enum FrameError {
    #[error("frame payload too large ({len} bytes, max {max})")]
    Oversize { len: usize, max: usize },

    #[error("unknown frame kind {0}")]
    UnknownKind(u8),

    #[error("unexpected end of stream while reading frame")]
    UnexpectedEof,

    #[error("PCM frame length {0} is not a multiple of 4 bytes")]
    InvalidPcmLength(usize),

    #[error("invalid JSON frame: {0}")]
    Json(#[from] serde_json::Error),

    #[error("frame I/O error: {0}")]
    Io(#[from] std::io::Error),
}

/// Encode the 5-byte frame prefix, rejecting payloads larger than the per-kind limit.
pub fn encode_header(kind: FrameKind, len: usize) -> Result<[u8; FRAME_HEADER_LEN], FrameError> {
    let max = max_frame_len(kind);
    if len > max {
        return Err(FrameError::Oversize { len, max });
    }
    let mut header = [0u8; FRAME_HEADER_LEN];
    header[..4].copy_from_slice(&(len as u32).to_le_bytes());
    header[4] = kind as u8;
    Ok(header)
}

/// Decode and validate a 5-byte frame prefix before allocating a payload buffer.
pub fn decode_header(header: [u8; FRAME_HEADER_LEN]) -> Result<(FrameKind, usize), FrameError> {
    let kind = FrameKind::try_from(header[4])?;
    let len = u32::from_le_bytes([header[0], header[1], header[2], header[3]]) as usize;
    let max = max_frame_len(kind);
    if len > max {
        return Err(FrameError::Oversize { len, max });
    }
    Ok((kind, len))
}

/// Write one length-prefixed frame and flush the stream.
pub fn write_frame(w: &mut impl Write, kind: FrameKind, payload: &[u8]) -> Result<(), FrameError> {
    let header = encode_header(kind, payload.len())?;
    w.write_all(&header)?;
    w.write_all(payload)?;
    w.flush()?;
    Ok(())
}

/// Serialize `msg` as a JSON frame and flush.
pub fn write_json<T: Serialize>(w: &mut impl Write, msg: &T) -> Result<(), FrameError> {
    let bytes = serde_json::to_vec(msg)?;
    write_frame(w, FrameKind::Json, &bytes)
}

/// Write 16 kHz mono `f32` samples as a PCM frame without an intermediate full-buffer copy.
pub fn write_pcm(w: &mut impl Write, samples: &[f32]) -> Result<(), FrameError> {
    let byte_len = samples.len().checked_mul(4).ok_or(FrameError::Oversize {
        len: usize::MAX,
        max: MAX_FRAME_LEN,
    })?;
    let header = encode_header(FrameKind::Pcm, byte_len)?;
    w.write_all(&header)?;
    // 64 KiB matches Linux's default pipe buffer, minimizing write syscalls
    // while avoiding a heap allocation for the byte representation.
    let mut buf = [0u8; 64 * 1024];
    for chunk in samples.chunks(buf.len() / 4) {
        let out = &mut buf[..chunk.len() * 4];
        for (dst, &sample) in out.as_chunks_mut::<4>().0.iter_mut().zip(chunk) {
            *dst = sample.to_le_bytes();
        }
        w.write_all(out)?;
    }
    w.flush()?;
    Ok(())
}

/// Convert `f32` samples into little-endian raw bytes for a PCM frame payload.
pub fn pcm_to_bytes(samples: &[f32]) -> Result<Vec<u8>, FrameError> {
    let byte_len = samples
        .len()
        .checked_mul(4)
        .filter(|&n| n <= MAX_FRAME_LEN)
        .ok_or(FrameError::Oversize {
            len: samples.len().saturating_mul(4),
            max: MAX_FRAME_LEN,
        })?;
    let mut out = Vec::with_capacity(byte_len);
    for &sample in samples {
        out.extend_from_slice(&sample.to_le_bytes());
    }
    Ok(out)
}

/// Decode a raw little-endian PCM frame payload into `f32` samples.
pub fn bytes_to_pcm(bytes: &[u8]) -> Result<Vec<f32>, FrameError> {
    if !bytes.len().is_multiple_of(4) {
        return Err(FrameError::InvalidPcmLength(bytes.len()));
    }
    let mut samples = Vec::with_capacity(bytes.len() / 4);
    for &chunk in bytes.as_chunks::<4>().0 {
        samples.push(f32::from_le_bytes(chunk));
    }
    Ok(samples)
}

/// Read and validate the next frame prefix from `r`, leaving the payload unread.
/// Returns `Ok(None)` on a clean EOF at a frame boundary, and
/// `Err(FrameError::UnexpectedEof)` on a truncated prefix.
///
/// The caller must consume exactly the returned number of payload bytes before
/// reading another frame.
pub fn read_frame_header(r: &mut impl Read) -> Result<Option<(FrameKind, usize)>, FrameError> {
    let mut header = [0u8; FRAME_HEADER_LEN];
    let mut got = 0;
    while got < header.len() {
        match r.read(&mut header[got..]) {
            Ok(0) => {
                return if got == 0 {
                    Ok(None)
                } else {
                    Err(FrameError::UnexpectedEof)
                };
            }
            Ok(n) => got += n,
            Err(e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(e) => return Err(FrameError::Io(e)),
        }
    }
    decode_header(header).map(Some)
}

/// Read the next frame from `r`. Returns `Ok(None)` on a clean EOF at a frame
/// boundary, and `Err(FrameError::UnexpectedEof)` on a truncated frame.
pub fn read_frame(r: &mut impl Read) -> Result<Option<(FrameKind, Vec<u8>)>, FrameError> {
    let Some((kind, len)) = read_frame_header(r)? else {
        return Ok(None);
    };
    let mut payload = vec![0u8; len];
    if let Err(e) = r.read_exact(&mut payload) {
        return Err(if e.kind() == ErrorKind::UnexpectedEof {
            FrameError::UnexpectedEof
        } else {
            FrameError::Io(e)
        });
    }
    Ok(Some((kind, payload)))
}

// ── Stdout frame-pipe isolation ──────────────────────────────────────

/// Private handle to the parent-connected stdout pipe carrying protocol frames.
///
/// Returned by [`claim_frame_pipe`], which duplicates the process's original
/// stdout handle and redirects standard output (both OS/Rust and C runtime) to
/// stderr so stray prints from native inference libraries never corrupt binary
/// length-prefixed framing.
#[cfg(any(unix, windows))]
pub type FramePipe = std::fs::File;

/// Fallback frame pipe type on platforms without explicit stdout isolation.
#[cfg(not(any(unix, windows)))]
pub type FramePipe = std::io::Stdout;

/// Claim the process's original stdout pipe for exclusive length-prefixed
/// protocol framing and redirect stray Rust and C/C++ stdout writes to stderr.
///
/// Call once at runner startup before initializing native engines or parsing
/// arguments. The returned [`FramePipe`] owns a private, non-inheritable
/// handle to the original parent stdout pipe, while process stdout (fd 1 on
/// Unix; both CRT fd 1 and Win32 `STD_OUTPUT_HANDLE` on Windows) is redirected
/// to stderr.
pub fn claim_frame_pipe() -> std::io::Result<FramePipe> {
    platform_stdio::claim_frame_pipe()
}

#[cfg(unix)]
mod platform_stdio {
    use std::ffi::c_int;
    use std::fs::File;
    use std::io::{self, ErrorKind};
    use std::os::fd::AsFd;

    unsafe extern "C" {
        fn dup2(oldfd: c_int, newfd: c_int) -> c_int;
    }

    pub(super) fn claim_frame_pipe() -> io::Result<File> {
        let owned = io::stdout().as_fd().try_clone_to_owned()?;
        loop {
            // SAFETY: fd 1 (stdout) and fd 2 (stderr) are standard descriptors;
            // `dup2(2, 1)` atomically redirects fd 1 to stderr while `owned`
            // keeps pointing at the original parent-connected stdout pipe.
            if unsafe { dup2(2, 1) } >= 0 {
                break;
            }
            let err = io::Error::last_os_error();
            if err.kind() != ErrorKind::Interrupted {
                return Err(err);
            }
        }
        Ok(File::from(owned))
    }
}

#[cfg(windows)]
mod platform_stdio {
    use std::fs::File;
    use std::io;
    use std::os::windows::io::{AsHandle, RawHandle};

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn SetStdHandle(which: u32, handle: RawHandle) -> i32;
    }
    unsafe extern "C" {
        fn _dup2(source: i32, dest: i32) -> i32;
        fn _get_osfhandle(fd: i32) -> isize;
    }

    pub(super) fn claim_frame_pipe() -> io::Result<File> {
        // The supervisor always opens both pipes. Preserve stdout before
        // redirecting the CRT descriptor and the Win32 handle used by Rust.
        let pipe = io::stdout().as_handle().try_clone_to_owned()?;
        // SAFETY: runs at startup before threads, with stderr on CRT fd 2.
        if unsafe { _dup2(2, 1) } != 0 {
            return Err(io::Error::other("cannot redirect native runner stdout"));
        }
        // SAFETY: fd 1 now owns a valid duplicate of stderr. The CRT keeps
        // it open for the rest of the process. SetStdHandle borrows it.
        let handle = unsafe { _get_osfhandle(1) };
        if matches!(handle, -2..=0) {
            return Err(io::Error::other("invalid redirected stdout handle"));
        }
        const STD_OUTPUT_HANDLE: u32 = (-11i32) as u32;
        if unsafe { SetStdHandle(STD_OUTPUT_HANDLE, handle as RawHandle) } == 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(File::from(pipe))
    }
}

#[cfg(not(any(unix, windows)))]
mod platform_stdio {
    use std::io;

    pub(super) fn claim_frame_pipe() -> io::Result<io::Stdout> {
        Ok(io::stdout())
    }
}

// ── Messages (D4, D7) ────────────────────────────────────────────────

/// Metadata from a live runner subprocess, exposed by `Provider::runner_info`
/// and `/api/ps`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RunnerInfo {
    pub pid: u32,
    pub backend: String,
    pub device: String,
    pub threads: u32,
    pub rss_mb: u64,
    pub vram_mb: u64,
}

/// Payload of a successful startup handshake (`ready: true`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReadyOk {
    pub protocol: u32,
    #[serde(default)]
    pub variant: String,
    #[serde(default)]
    pub backend: String,
    #[serde(default)]
    pub device: String,
    #[serde(default)]
    pub threads: u32,
    #[serde(default)]
    pub languages: Vec<String>,
    #[serde(default)]
    pub can_force_language: bool,
    /// Whether the loaded model supports native streaming transcription
    /// (`stream_begin` / `stream_feed` / `stream_finalize`). Old runners omit
    /// this field, which defaults to `false`.
    #[serde(default)]
    pub supports_streaming: bool,
    #[serde(default)]
    pub load_ms: f64,
    #[serde(default)]
    pub warmup_ms: f64,
    #[serde(default)]
    pub rss_mb: u64,
    #[serde(default)]
    pub vram_mb: u64,
}

impl ReadyOk {
    /// Convert handshake fields + child PID into [`RunnerInfo`].
    pub fn runner_info(&self, pid: u32) -> RunnerInfo {
        RunnerInfo {
            pid,
            backend: self.backend.clone(),
            device: self.device.clone(),
            threads: self.threads,
            rss_mb: self.rss_mb,
            vram_mb: self.vram_mb,
        }
    }
}

/// First message sent by a runner after loading and warming up (or on failure).
#[derive(Debug, Clone, PartialEq)]
pub enum ReadyMessage {
    Ok(ReadyOk),
    Err { error: String },
}

#[derive(Serialize)]
struct ReadyOkWire<'a> {
    ready: bool,
    #[serde(flatten)]
    info: &'a ReadyOk,
}

#[derive(Serialize)]
struct ReadyErrWire<'a> {
    ready: bool,
    error: &'a str,
}

impl Serialize for ReadyMessage {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self {
            ReadyMessage::Ok(info) => ReadyOkWire { ready: true, info }.serialize(serializer),
            ReadyMessage::Err { error } => ReadyErrWire {
                ready: false,
                error,
            }
            .serialize(serializer),
        }
    }
}

impl<'de> Deserialize<'de> for ReadyMessage {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let value = serde_json::Value::deserialize(deserializer)?;
        let ready = value
            .get("ready")
            .and_then(serde_json::Value::as_bool)
            .ok_or_else(|| serde::de::Error::missing_field("ready"))?;
        if ready {
            let info: ReadyOk = serde_json::from_value(value).map_err(serde::de::Error::custom)?;
            Ok(ReadyMessage::Ok(info))
        } else {
            let error = value
                .get("error")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("runner failed to start")
                .to_string();
            Ok(ReadyMessage::Err { error })
        }
    }
}

/// Request sent from `melstride` to a subprocess runner.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum RunnerRequest {
    /// Followed immediately by one [`FrameKind::Pcm`] frame.
    Transcribe {
        id: u64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        language: Option<String>,
    },
    /// Open a native streaming transcription session on a streaming-capable runner.
    StreamBegin {
        id: u64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        language: Option<String>,
    },
    /// Feed a bounded chunk of 16 kHz mono f32 PCM into an open streaming session.
    /// Followed immediately by one [`FrameKind::Pcm`] frame of at most
    /// [`MAX_STREAM_PCM_FRAME_LEN`] bytes.
    StreamFeed { id: u64 },
    /// Signal end of audio for an open streaming session and emit the final transcript.
    StreamFinalize { id: u64 },
    /// Generate a streamed chat reply from `messages`.
    Chat {
        id: u64,
        messages: Vec<ChatMessage>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        max_tokens: Option<u32>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        temperature: Option<f32>,
    },
    /// Cancel a running or queued request.
    Cancel { id: u64 },
}

/// Per-stage compute timings reported by the runner (milliseconds).
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct RunnerTimings {
    pub mel_ms: f64,
    pub encode_ms: f64,
    pub decode_ms: f64,
    /// Total wall time spent inside the engine's `session.run()` call.
    /// In `transcribe.cpp` 0.6.0, Parakeet builds/allocates the encoder graph
    /// and computes positional embeddings between `mel_ms` and `encode_ms`, so
    /// `run_ms` exceeds `mel_ms + encode_ms + decode_ms`; tracking it keeps
    /// engine prep separate from pipe IPC.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub run_ms: Option<f64>,
}

impl RunnerTimings {
    /// Sum of the three model compute stages reported by `transcribe.cpp` (ms).
    pub fn compute_ms(&self) -> f64 {
        self.mel_ms + self.encode_ms + self.decode_ms
    }

    /// Total wall time inside `session.run()` (ms), floored at [`Self::compute_ms`].
    pub fn total_compute_ms(&self) -> f64 {
        self.run_ms
            .map_or_else(|| self.compute_ms(), |r| r.max(self.compute_ms()))
    }

    /// Time inside `session.run()` outside `mel + encode + decode` (e.g. per-run
    /// ggml graph build/alloc and positional embeddings in `transcribe.cpp`).
    pub fn prep_ms(&self) -> f64 {
        (self.total_compute_ms() - self.compute_ms()).max(0.0)
    }
}

/// Successful transcription payload returned by the runner.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TranscribeOk {
    pub text: String,
    pub language: String,
    pub duration_s: f32,
    #[serde(default)]
    pub segments: Vec<TranscriptionSegment>,
    #[serde(default)]
    pub timings: RunnerTimings,
}

/// Structured error kind returned by a runner for a single request.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RunnerErrorKind {
    Cancelled,
    InvalidInput,
    Inference,
}

/// Error body inside an `ok: false` response.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RunnerError {
    pub kind: RunnerErrorKind,
    pub message: String,
}

/// Per-request response sent from the runner back to `melstride`.
#[derive(Debug, Clone, PartialEq)]
pub enum RunnerResponse {
    Ok { id: u64, output: TranscribeOk },
    Err { id: u64, error: RunnerError },
}

impl RunnerResponse {
    pub fn id(&self) -> u64 {
        match self {
            RunnerResponse::Ok { id, .. } | RunnerResponse::Err { id, .. } => *id,
        }
    }
}

#[derive(Serialize)]
struct ResponseOkWire<'a> {
    id: u64,
    ok: bool,
    #[serde(flatten)]
    output: &'a TranscribeOk,
}

#[derive(Serialize)]
struct ResponseErrWire<'a> {
    id: u64,
    ok: bool,
    error: &'a RunnerError,
}

impl Serialize for RunnerResponse {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self {
            RunnerResponse::Ok { id, output } => ResponseOkWire {
                id: *id,
                ok: true,
                output,
            }
            .serialize(serializer),
            RunnerResponse::Err { id, error } => ResponseErrWire {
                id: *id,
                ok: false,
                error,
            }
            .serialize(serializer),
        }
    }
}

impl<'de> Deserialize<'de> for RunnerResponse {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let value = serde_json::Value::deserialize(deserializer)?;
        let id = value
            .get("id")
            .and_then(serde_json::Value::as_u64)
            .ok_or_else(|| serde::de::Error::missing_field("id"))?;
        let ok = value
            .get("ok")
            .and_then(serde_json::Value::as_bool)
            .ok_or_else(|| serde::de::Error::missing_field("ok"))?;
        if ok {
            let output: TranscribeOk =
                serde_json::from_value(value).map_err(serde::de::Error::custom)?;
            Ok(RunnerResponse::Ok { id, output })
        } else {
            let err_val = value
                .get("error")
                .cloned()
                .ok_or_else(|| serde::de::Error::missing_field("error"))?;
            let error: RunnerError =
                serde_json::from_value(err_val).map_err(serde::de::Error::custom)?;
            Ok(RunnerResponse::Err { id, error })
        }
    }
}

/// Per-request compute timings reported by `melstride-runner-llama` (milliseconds).
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct ChatRunnerTimings {
    pub prompt_ms: f64,
    pub decode_ms: f64,
}

/// Final completion summary returned in the terminal (`done: true`) chat frame.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct ChatDone {
    #[serde(default)]
    pub prompt_tokens: u32,
    #[serde(default)]
    pub completion_tokens: u32,
    #[serde(default)]
    pub timings: ChatRunnerTimings,
}

/// Streaming delta Payload (`done: false`) emitted by `melstride-runner-llama`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChatDelta {
    pub delta: String,
}

/// Frame sent from `melstride-runner-llama` back to `melstride` for a chat request.
///
/// Zero or more [`ChatRunnerResponse::Delta`] frames (`ok: true, done: false`) are
/// followed by exactly one terminal [`ChatRunnerResponse::Done`] (`ok: true, done: true`)
/// or [`ChatRunnerResponse::Err`] (`ok: false`).
#[derive(Debug, Clone, PartialEq)]
pub enum ChatRunnerResponse {
    Delta { id: u64, delta: String },
    Done { id: u64, summary: ChatDone },
    Err { id: u64, error: RunnerError },
}

impl ChatRunnerResponse {
    pub fn id(&self) -> u64 {
        match self {
            ChatRunnerResponse::Delta { id, .. }
            | ChatRunnerResponse::Done { id, .. }
            | ChatRunnerResponse::Err { id, .. } => *id,
        }
    }
}

#[derive(Serialize)]
struct ChatDeltaWire<'a> {
    id: u64,
    ok: bool,
    done: bool,
    delta: &'a str,
}

#[derive(Serialize)]
struct ChatDoneWire<'a> {
    id: u64,
    ok: bool,
    done: bool,
    #[serde(flatten)]
    summary: &'a ChatDone,
}

impl Serialize for ChatRunnerResponse {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self {
            ChatRunnerResponse::Delta { id, delta } => ChatDeltaWire {
                id: *id,
                ok: true,
                done: false,
                delta,
            }
            .serialize(serializer),
            ChatRunnerResponse::Done { id, summary } => ChatDoneWire {
                id: *id,
                ok: true,
                done: true,
                summary,
            }
            .serialize(serializer),
            ChatRunnerResponse::Err { id, error } => ResponseErrWire {
                id: *id,
                ok: false,
                error,
            }
            .serialize(serializer),
        }
    }
}

impl<'de> Deserialize<'de> for ChatRunnerResponse {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let value = serde_json::Value::deserialize(deserializer)?;
        let id = value
            .get("id")
            .and_then(serde_json::Value::as_u64)
            .ok_or_else(|| serde::de::Error::missing_field("id"))?;
        let ok = value
            .get("ok")
            .and_then(serde_json::Value::as_bool)
            .ok_or_else(|| serde::de::Error::missing_field("ok"))?;
        if ok {
            let done = value
                .get("done")
                .and_then(serde_json::Value::as_bool)
                .unwrap_or(true);
            if done {
                let summary: ChatDone =
                    serde_json::from_value(value).map_err(serde::de::Error::custom)?;
                Ok(ChatRunnerResponse::Done { id, summary })
            } else {
                let delta = value
                    .get("delta")
                    .and_then(serde_json::Value::as_str)
                    .ok_or_else(|| serde::de::Error::missing_field("delta"))?
                    .to_string();
                Ok(ChatRunnerResponse::Delta { id, delta })
            }
        } else {
            let err_val = value
                .get("error")
                .cloned()
                .ok_or_else(|| serde::de::Error::missing_field("error"))?;
            let error: RunnerError =
                serde_json::from_value(err_val).map_err(serde::de::Error::custom)?;
            Ok(ChatRunnerResponse::Err { id, error })
        }
    }
}

/// Incremental update payload emitted once per processed `stream_feed` chunk
/// (`ok: true, done: false, event: "update"`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TranscribeStreamUpdate {
    /// Monotonic snapshot revision counter from `transcribe.cpp`.
    #[serde(default)]
    pub revision: i32,
    /// Whether any observable snapshot property changed on this `stream_feed`.
    #[serde(default)]
    pub result_changed: bool,
    /// Whether `committed` grew on this `stream_feed`.
    #[serde(default)]
    pub committed_changed: bool,
    /// Whether `tentative` changed on this `stream_feed`.
    #[serde(default)]
    pub tentative_changed: bool,
    /// Authoritative raw current hypothesis (`StreamText::full`).
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub text: String,
    /// Append-only UI-stable display prefix (`StreamText::committed`).
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub committed: String,
    /// Volatile suffix after `committed` (`StreamText::tentative`).
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub tentative: String,
    /// Total audio received since `stream_begin` (ms).
    #[serde(default)]
    pub input_received_ms: i64,
    /// Family-reported audio progress hint (ms).
    #[serde(default)]
    pub audio_committed_ms: i64,
    /// Audio still buffered inside the streaming state (ms).
    #[serde(default)]
    pub buffered_ms: i64,
}

impl TranscribeStreamUpdate {
    /// Flicker-free display text (`committed + tentative`, falling back to raw
    /// `text` when both are empty).
    pub fn display_text(&self) -> String {
        if !self.committed.is_empty() || !self.tentative.is_empty() {
            format!("{}{}", self.committed, self.tentative)
        } else {
            self.text.clone()
        }
    }
}

/// Non-terminal streaming transcription event payload (`ok: true, done: false`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "event", rename_all = "snake_case")]
pub enum TranscribeStreamDelta {
    /// Native stream opened on the runner; ready to consume `stream_feed`.
    Started,
    /// One `stream_feed` chunk completed on the runner.
    Update(TranscribeStreamUpdate),
}

/// Frame sent from `melstride-runner-transcribe` back to `melstride` for a
/// native streaming transcription session (`stream_begin` / `stream_feed` /
/// `stream_finalize`).
///
/// One [`TranscribeStreamResponse::Started`] (`ok: true, done: false`),
/// zero or more [`TranscribeStreamResponse::Update`] (`ok: true, done: false`,
/// one per processed `stream_feed` chunk), followed by exactly one terminal
/// [`TranscribeStreamResponse::Done`] (`ok: true, done: true`) or
/// [`TranscribeStreamResponse::Err`] (`ok: false`).
#[derive(Debug, Clone, PartialEq)]
pub enum TranscribeStreamResponse {
    Started {
        id: u64,
    },
    Update {
        id: u64,
        update: TranscribeStreamUpdate,
    },
    Done {
        id: u64,
        output: TranscribeOk,
    },
    Err {
        id: u64,
        error: RunnerError,
    },
}

impl TranscribeStreamResponse {
    pub fn id(&self) -> u64 {
        match self {
            TranscribeStreamResponse::Started { id }
            | TranscribeStreamResponse::Update { id, .. }
            | TranscribeStreamResponse::Done { id, .. }
            | TranscribeStreamResponse::Err { id, .. } => *id,
        }
    }
}

#[derive(Serialize)]
struct StreamStartedWire {
    id: u64,
    ok: bool,
    done: bool,
    event: &'static str,
}

#[derive(Serialize)]
struct StreamUpdateWire<'a> {
    id: u64,
    ok: bool,
    done: bool,
    event: &'static str,
    #[serde(flatten)]
    update: &'a TranscribeStreamUpdate,
}

#[derive(Serialize)]
struct StreamDoneWire<'a> {
    id: u64,
    ok: bool,
    done: bool,
    #[serde(flatten)]
    output: &'a TranscribeOk,
}

impl Serialize for TranscribeStreamResponse {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self {
            TranscribeStreamResponse::Started { id } => StreamStartedWire {
                id: *id,
                ok: true,
                done: false,
                event: "started",
            }
            .serialize(serializer),
            TranscribeStreamResponse::Update { id, update } => StreamUpdateWire {
                id: *id,
                ok: true,
                done: false,
                event: "update",
                update,
            }
            .serialize(serializer),
            TranscribeStreamResponse::Done { id, output } => StreamDoneWire {
                id: *id,
                ok: true,
                done: true,
                output,
            }
            .serialize(serializer),
            TranscribeStreamResponse::Err { id, error } => ResponseErrWire {
                id: *id,
                ok: false,
                error,
            }
            .serialize(serializer),
        }
    }
}

impl<'de> Deserialize<'de> for TranscribeStreamResponse {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let value = serde_json::Value::deserialize(deserializer)?;
        let id = value
            .get("id")
            .and_then(serde_json::Value::as_u64)
            .ok_or_else(|| serde::de::Error::missing_field("id"))?;
        let ok = value
            .get("ok")
            .and_then(serde_json::Value::as_bool)
            .ok_or_else(|| serde::de::Error::missing_field("ok"))?;
        if ok {
            let done = value
                .get("done")
                .and_then(serde_json::Value::as_bool)
                .unwrap_or(true);
            if done {
                let output: TranscribeOk =
                    serde_json::from_value(value).map_err(serde::de::Error::custom)?;
                Ok(TranscribeStreamResponse::Done { id, output })
            } else {
                let delta: TranscribeStreamDelta =
                    serde_json::from_value(value).map_err(serde::de::Error::custom)?;
                match delta {
                    TranscribeStreamDelta::Started => Ok(TranscribeStreamResponse::Started { id }),
                    TranscribeStreamDelta::Update(update) => {
                        Ok(TranscribeStreamResponse::Update { id, update })
                    }
                }
            }
        } else {
            let err_val = value
                .get("error")
                .cloned()
                .ok_or_else(|| serde::de::Error::missing_field("error"))?;
            let error: RunnerError =
                serde_json::from_value(err_val).map_err(serde::de::Error::custom)?;
            Ok(TranscribeStreamResponse::Err { id, error })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    /// Wraps a reader and returns at most `max_chunk` bytes per `read` call.
    struct ShortReader<'a> {
        data: &'a [u8],
        pos: usize,
        max_chunk: usize,
    }

    impl Read for ShortReader<'_> {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            let rem = self.data.len().saturating_sub(self.pos);
            if rem == 0 {
                return Ok(0);
            }
            let n = rem.min(buf.len()).min(self.max_chunk);
            buf[..n].copy_from_slice(&self.data[self.pos..self.pos + n]);
            self.pos += n;
            Ok(n)
        }
    }

    #[test]
    fn json_and_pcm_frames_roundtrip() {
        let mut wire = Vec::new();
        let req = RunnerRequest::Transcribe {
            id: 7,
            language: Some("fr".into()),
        };
        write_json(&mut wire, &req).unwrap();
        let samples: Vec<f32> = vec![-1.0, -0.25, 0.0, 0.5, 1.0, 0.123_456_79];
        write_pcm(&mut wire, &samples).unwrap();

        let ready = ReadyMessage::Ok(ReadyOk {
            protocol: PROTOCOL_VERSION,
            variant: "parakeet-tdt-0.6b-v3".into(),
            backend: "cpu".into(),
            device: "test-cpu".into(),
            threads: 8,
            languages: vec!["en".into(), "fr".into()],
            can_force_language: false,
            supports_streaming: false,
            load_ms: 912.4,
            warmup_ms: 140.2,
            rss_mb: 820,
            vram_mb: 0,
        });
        write_json(&mut wire, &ready).unwrap();

        let ready_err = ReadyMessage::Err {
            error: "missing model".into(),
        };
        write_json(&mut wire, &ready_err).unwrap();

        let ok_resp = RunnerResponse::Ok {
            id: 7,
            output: TranscribeOk {
                text: "bonjour".into(),
                language: "fr".into(),
                duration_s: 1.5,
                segments: vec![TranscriptionSegment {
                    start: 0.0,
                    end: 1.5,
                    text: "bonjour".into(),
                }],
                timings: RunnerTimings {
                    mel_ms: 2.1,
                    encode_ms: 40.3,
                    decode_ms: 7.0,
                    run_ms: Some(54.4),
                },
            },
        };
        write_json(&mut wire, &ok_resp).unwrap();

        let err_resp = RunnerResponse::Err {
            id: 8,
            error: RunnerError {
                kind: RunnerErrorKind::Cancelled,
                message: "cancelled".into(),
            },
        };
        write_json(&mut wire, &err_resp).unwrap();

        let mut cur = Cursor::new(wire);
        let (k, p) = read_frame(&mut cur).unwrap().unwrap();
        assert_eq!(k, FrameKind::Json);
        assert_eq!(serde_json::from_slice::<RunnerRequest>(&p).unwrap(), req);

        let (k, p) = read_frame(&mut cur).unwrap().unwrap();
        assert_eq!(k, FrameKind::Pcm);
        assert_eq!(bytes_to_pcm(&p).unwrap(), samples);

        let (k, p) = read_frame(&mut cur).unwrap().unwrap();
        assert_eq!(k, FrameKind::Json);
        assert_eq!(serde_json::from_slice::<ReadyMessage>(&p).unwrap(), ready);

        let (k, p) = read_frame(&mut cur).unwrap().unwrap();
        assert_eq!(k, FrameKind::Json);
        assert_eq!(
            serde_json::from_slice::<ReadyMessage>(&p).unwrap(),
            ready_err
        );

        let (k, p) = read_frame(&mut cur).unwrap().unwrap();
        assert_eq!(k, FrameKind::Json);
        assert_eq!(
            serde_json::from_slice::<RunnerResponse>(&p).unwrap(),
            ok_resp
        );

        let (k, p) = read_frame(&mut cur).unwrap().unwrap();
        assert_eq!(k, FrameKind::Json);
        assert_eq!(
            serde_json::from_slice::<RunnerResponse>(&p).unwrap(),
            err_resp
        );

        // Clean EOF after the last frame.
        assert!(read_frame(&mut cur).unwrap().is_none());
    }

    #[test]
    fn frame_split_across_short_reads() {
        let mut wire = Vec::new();
        let req = RunnerRequest::Cancel { id: 42 };
        write_json(&mut wire, &req).unwrap();
        let pcm = vec![0.25f32; 128];
        write_pcm(&mut wire, &pcm).unwrap();

        // 1 byte per read splits the 5-byte header and payload across every byte.
        for chunk in [1usize, 2, 3, 7] {
            let mut reader = ShortReader {
                data: &wire,
                pos: 0,
                max_chunk: chunk,
            };
            let (k1, p1) = read_frame(&mut reader).unwrap().unwrap();
            assert_eq!(k1, FrameKind::Json);
            assert_eq!(serde_json::from_slice::<RunnerRequest>(&p1).unwrap(), req);

            let (k2, p2) = read_frame(&mut reader).unwrap().unwrap();
            assert_eq!(k2, FrameKind::Pcm);
            assert_eq!(bytes_to_pcm(&p2).unwrap(), pcm);

            assert!(read_frame(&mut reader).unwrap().is_none());
        }
    }

    #[test]
    fn oversize_length_rejected_without_allocation() {
        let mut header = [0u8; FRAME_HEADER_LEN];
        header[..4].copy_from_slice(&((MAX_FRAME_LEN as u32) + 1).to_le_bytes());
        header[4] = FrameKind::Json as u8;
        let err = read_frame(&mut Cursor::new(header)).unwrap_err();
        assert!(matches!(err, FrameError::Oversize { .. }), "{err}");

        // Also rejected on encode.
        assert!(matches!(
            encode_header(FrameKind::Pcm, MAX_FRAME_LEN + 1),
            Err(FrameError::Oversize { .. })
        ));
    }

    #[test]
    fn oversize_json_header_rejected_while_pcm_keeps_512_mib_limit() {
        let mut header = [0u8; FRAME_HEADER_LEN];
        header[..4].copy_from_slice(&((MAX_JSON_FRAME_LEN as u32) + 1).to_le_bytes());
        header[4] = FrameKind::Json as u8;
        let err = decode_header(header).unwrap_err();
        assert!(
            matches!(
                err,
                FrameError::Oversize { len, max }
                    if len == MAX_JSON_FRAME_LEN + 1 && max == MAX_JSON_FRAME_LEN
            ),
            "{err}"
        );
        assert!(matches!(
            encode_header(FrameKind::Json, MAX_JSON_FRAME_LEN + 1),
            Err(FrameError::Oversize { max, .. }) if max == MAX_JSON_FRAME_LEN
        ));

        let ok_json = encode_header(FrameKind::Json, MAX_JSON_FRAME_LEN).unwrap();
        assert_eq!(
            decode_header(ok_json).unwrap(),
            (FrameKind::Json, MAX_JSON_FRAME_LEN)
        );
        let ok_pcm = encode_header(FrameKind::Pcm, MAX_JSON_FRAME_LEN + 1).unwrap();
        assert_eq!(
            decode_header(ok_pcm).unwrap(),
            (FrameKind::Pcm, MAX_JSON_FRAME_LEN + 1)
        );
    }

    #[test]
    fn unknown_kind_rejected() {
        for bad_kind in [0u8, 3, 255] {
            let mut wire = vec![0u8; FRAME_HEADER_LEN + 2];
            wire[..4].copy_from_slice(&2u32.to_le_bytes());
            wire[4] = bad_kind;
            let err = read_frame(&mut Cursor::new(wire)).unwrap_err();
            assert!(
                matches!(err, FrameError::UnknownKind(k) if k == bad_kind),
                "{err}"
            );
        }
    }

    #[test]
    fn truncated_frames_and_bad_pcm_rejected() {
        // Truncated header.
        let err = read_frame(&mut Cursor::new([1u8, 0, 0])).unwrap_err();
        assert!(matches!(err, FrameError::UnexpectedEof));

        // Truncated payload.
        let mut wire = encode_header(FrameKind::Json, 10).unwrap().to_vec();
        wire.extend_from_slice(b"short");
        let err = read_frame(&mut Cursor::new(wire)).unwrap_err();
        assert!(matches!(err, FrameError::UnexpectedEof));

        // Non-multiple-of-4 PCM length.
        assert!(matches!(
            bytes_to_pcm(&[0u8; 6]),
            Err(FrameError::InvalidPcmLength(6))
        ));
    }

    #[test]
    fn wire_json_matches_spec_shape() {
        let req = serde_json::to_value(RunnerRequest::Transcribe {
            id: 7,
            language: None,
        })
        .unwrap();
        assert_eq!(req, serde_json::json!({"op": "transcribe", "id": 7}));

        let cancel = serde_json::to_value(RunnerRequest::Cancel { id: 7 }).unwrap();
        assert_eq!(cancel, serde_json::json!({"op": "cancel", "id": 7}));

        let err = serde_json::to_value(ReadyMessage::Err {
            error: "boom".into(),
        })
        .unwrap();
        assert_eq!(err, serde_json::json!({"ready": false, "error": "boom"}));

        // Future protocol version still parses cleanly so melstride can report the mismatch.
        let future: ReadyMessage =
            serde_json::from_str(r#"{"ready": true, "protocol": 99}"#).unwrap();
        assert!(matches!(future, ReadyMessage::Ok(ok) if ok.protocol == 99));

        let chat_req = RunnerRequest::Chat {
            id: 11,
            messages: vec![ChatMessage {
                role: crate::capability::ChatRole::User,
                content: "hello".into(),
            }],
            max_tokens: Some(32),
            temperature: None,
        };
        let chat_val = serde_json::to_value(&chat_req).unwrap();
        assert_eq!(
            chat_val,
            serde_json::json!({
                "op": "chat",
                "id": 11,
                "messages": [{"role": "user", "content": "hello"}],
                "max_tokens": 32,
            })
        );
        assert_eq!(
            serde_json::from_value::<RunnerRequest>(chat_val).unwrap(),
            chat_req
        );

        let delta = ChatRunnerResponse::Delta {
            id: 11,
            delta: "Hi".into(),
        };
        let delta_val = serde_json::to_value(&delta).unwrap();
        assert_eq!(
            delta_val,
            serde_json::json!({"id": 11, "ok": true, "done": false, "delta": "Hi"})
        );
        assert_eq!(
            serde_json::from_value::<ChatRunnerResponse>(delta_val).unwrap(),
            delta
        );

        let done = ChatRunnerResponse::Done {
            id: 11,
            summary: ChatDone {
                prompt_tokens: 9,
                completion_tokens: 3,
                timings: ChatRunnerTimings {
                    prompt_ms: 12.5,
                    decode_ms: 30.0,
                },
            },
        };
        let done_val = serde_json::to_value(&done).unwrap();
        assert_eq!(
            done_val,
            serde_json::json!({
                "id": 11,
                "ok": true,
                "done": true,
                "prompt_tokens": 9,
                "completion_tokens": 3,
                "timings": {"prompt_ms": 12.5, "decode_ms": 30.0},
            })
        );
        assert_eq!(
            serde_json::from_value::<ChatRunnerResponse>(done_val).unwrap(),
            done
        );

        let chat_err = ChatRunnerResponse::Err {
            id: 11,
            error: RunnerError {
                kind: RunnerErrorKind::InvalidInput,
                message: "prompt too long".into(),
            },
        };
        let err_val = serde_json::to_value(&chat_err).unwrap();
        assert_eq!(
            serde_json::from_value::<ChatRunnerResponse>(err_val).unwrap(),
            chat_err
        );
    }

    #[test]
    fn streaming_asr_messages_roundtrip_and_legacy_ready_defaults_false() {
        // Legacy runners omit `supports_streaming`; it must default to false.
        let legacy: ReadyMessage = serde_json::from_str(
            r#"{"ready":true,"protocol":1,"variant":"whisper-tiny","backend":"cpu","device":"cpu","threads":4,"languages":["en"],"can_force_language":true}"#,
        )
        .unwrap();
        match legacy {
            ReadyMessage::Ok(ok) => {
                assert_eq!(ok.protocol, PROTOCOL_VERSION);
                assert!(!ok.supports_streaming);
                assert!(ok.can_force_language);
            }
            other => panic!("expected ReadyMessage::Ok, got {other:?}"),
        }

        let begin = RunnerRequest::StreamBegin {
            id: 21,
            language: Some("en".into()),
        };
        let begin_val = serde_json::to_value(&begin).unwrap();
        assert_eq!(
            begin_val,
            serde_json::json!({"op": "stream_begin", "id": 21, "language": "en"})
        );
        assert_eq!(
            serde_json::from_value::<RunnerRequest>(begin_val).unwrap(),
            begin
        );

        let begin_default = RunnerRequest::StreamBegin {
            id: 22,
            language: None,
        };
        assert_eq!(
            serde_json::to_value(&begin_default).unwrap(),
            serde_json::json!({"op": "stream_begin", "id": 22})
        );

        let feed = RunnerRequest::StreamFeed { id: 21 };
        let feed_val = serde_json::to_value(&feed).unwrap();
        assert_eq!(feed_val, serde_json::json!({"op": "stream_feed", "id": 21}));
        assert_eq!(
            serde_json::from_value::<RunnerRequest>(feed_val).unwrap(),
            feed
        );

        let fin = RunnerRequest::StreamFinalize { id: 21 };
        let fin_val = serde_json::to_value(&fin).unwrap();
        assert_eq!(
            fin_val,
            serde_json::json!({"op": "stream_finalize", "id": 21})
        );
        assert_eq!(
            serde_json::from_value::<RunnerRequest>(fin_val).unwrap(),
            fin
        );

        let started = TranscribeStreamResponse::Started { id: 21 };
        let started_val = serde_json::to_value(&started).unwrap();
        assert_eq!(
            started_val,
            serde_json::json!({"id": 21, "ok": true, "done": false, "event": "started"})
        );
        assert_eq!(
            serde_json::from_value::<TranscribeStreamResponse>(started_val.clone()).unwrap(),
            started
        );
        assert_eq!(
            serde_json::from_value::<TranscribeStreamDelta>(started_val).unwrap(),
            TranscribeStreamDelta::Started
        );

        let update = TranscribeStreamUpdate {
            revision: 3,
            result_changed: true,
            committed_changed: true,
            tentative_changed: true,
            text: "hello world".into(),
            committed: "hello".into(),
            tentative: " world".into(),
            input_received_ms: 960,
            audio_committed_ms: 480,
            buffered_ms: 160,
        };
        assert_eq!(update.display_text(), "hello world");
        let full_only = TranscribeStreamUpdate {
            text: "fallback".into(),
            ..Default::default()
        };
        assert_eq!(full_only.display_text(), "fallback");

        let upd_resp = TranscribeStreamResponse::Update {
            id: 21,
            update: update.clone(),
        };
        let upd_val = serde_json::to_value(&upd_resp).unwrap();
        assert_eq!(upd_val["id"], 21);
        assert_eq!(upd_val["ok"], true);
        assert_eq!(upd_val["done"], false);
        assert_eq!(upd_val["event"], "update");
        assert_eq!(
            serde_json::from_value::<TranscribeStreamResponse>(upd_val.clone()).unwrap(),
            upd_resp
        );
        assert_eq!(
            serde_json::from_value::<TranscribeStreamDelta>(upd_val).unwrap(),
            TranscribeStreamDelta::Update(update)
        );

        let done_resp = TranscribeStreamResponse::Done {
            id: 21,
            output: TranscribeOk {
                text: "hello world.".into(),
                language: "en".into(),
                duration_s: 1.2,
                segments: vec![TranscriptionSegment {
                    start: 0.0,
                    end: 1.2,
                    text: "hello world.".into(),
                }],
                timings: RunnerTimings {
                    mel_ms: 1.5,
                    encode_ms: 20.0,
                    decode_ms: 5.0,
                    run_ms: Some(28.0),
                },
            },
        };
        let done_val = serde_json::to_value(&done_resp).unwrap();
        assert_eq!(done_val["done"], true);
        assert_eq!(
            serde_json::from_value::<TranscribeStreamResponse>(done_val).unwrap(),
            done_resp
        );

        let err_resp = TranscribeStreamResponse::Err {
            id: 21,
            error: RunnerError {
                kind: RunnerErrorKind::Cancelled,
                message: "cancelled".into(),
            },
        };
        let err_val = serde_json::to_value(&err_resp).unwrap();
        assert_eq!(
            serde_json::from_value::<TranscribeStreamResponse>(err_val).unwrap(),
            err_resp
        );
    }
}
