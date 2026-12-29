//! C ABI bindings (`melstride_ffi`) for Melstride's [`melstride::LocalTranscriber`].
//!
//! # ABI Contract
//!
//! See `bindings/c/include/melstride.h` for the public C header.
//!
//! - **ABI version:** [`melstride_abi_version`] returns `1`.
//! - **Strings:** All C string inputs (`model`, `path`) and outputs (`*text`,
//!   `*error`) are NUL-terminated UTF-8 with no embedded NUL bytes.
//! - **Status codes:** Fallible functions return `0` ([`MELSTRIDE_OK`]) on
//!   success and a non-zero error code on failure.
//! - **Ownership:**
//!   - Every non-NULL `*text` or `*error` written by this library is owned by
//!     the caller and must be freed exactly once with [`melstride_string_free`].
//!   - Every non-NULL `*out` written by [`melstride_open`] is owned by the
//!     caller and must be released exactly once with [`melstride_close`].
//!   - Output slots (`*out`, `*text`, `*error`) are initialized to `NULL` on
//!     entry (when non-NULL and non-aliasing) so failure paths never leave
//!     uninitialized pointers behind.
//! - **Thread safety:**
//!   - No concurrent use or close per [`MelstrideSession`]. Concurrent calls to
//!     [`melstride_close`] with any operation on the same session are undefined
//!     behavior. Concurrent calls to [`melstride_transcribe_wav`] on the same
//!     session violate the contract and are additionally rejected defensively
//!     with [`MELSTRIDE_ERR_INVALID_ARGUMENT`].
//!   - Distinct [`MelstrideSession`] handles may be used concurrently from
//!     different threads.
//!   - A session may be moved across threads when externally synchronized.
//! - **Runtime reuse:** Active sessions share a reusable multi-threaded Tokio
//!   runtime (`Arc<Runtime>` cached via a `Weak` reference) that shuts down
//!   cleanly once the last open session closes.
//! - **Panic containment:** Every `extern "C"` entry point catches unwinding
//!   panics with [`std::panic::catch_unwind`] so panics never unwind across the
//!   FFI boundary.

#![deny(unsafe_op_in_unsafe_fn)]

use std::any::Any;
use std::ffi::{CStr, CString, c_char};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::ptr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, Weak};

use melstride::{LocalTranscriber, MelstrideError};
use tokio::runtime::{Builder, Runtime};

/// Runtime C ABI version returned by [`melstride_abi_version`].
pub const MELSTRIDE_ABI_VERSION: u32 = 1;

/// Operation succeeded.
pub const MELSTRIDE_OK: i32 = 0;
/// Null required pointer, aliased output pointers, invalid UTF-8, empty input,
/// invalid input rejected by Melstride, or concurrent use of one session.
pub const MELSTRIDE_ERR_INVALID_ARGUMENT: i32 = 1;
/// Model lookup, installation check, or runner startup error.
pub const MELSTRIDE_ERR_MODEL: i32 = 2;
/// Invalid Melstride configuration error.
pub const MELSTRIDE_ERR_CONFIG: i32 = 3;
/// WAV file reading or audio decoding error.
pub const MELSTRIDE_ERR_AUDIO: i32 = 4;
/// Transcription/inference error returned by the runner.
pub const MELSTRIDE_ERR_TRANSCRIBE: i32 = 5;
/// Runner subprocess exited or crashed unexpectedly.
pub const MELSTRIDE_ERR_RUNNER_CRASHED: i32 = 6;
/// Runner subprocess timed out.
pub const MELSTRIDE_ERR_RUNNER_TIMEOUT: i32 = 7;
/// I/O failure.
pub const MELSTRIDE_ERR_IO: i32 = 8;
/// Internal FFI error (such as runtime initialization or interior NUL output).
pub const MELSTRIDE_ERR_INTERNAL: i32 = 9;
/// A Rust panic was caught at the FFI boundary.
pub const MELSTRIDE_ERR_PANIC: i32 = 10;

/// Shared reusable Tokio runtime for active sessions.
///
/// Storing a [`Weak`] reference ensures:
/// - A single runtime is reused across `melstride_open`, all subsequent
///   `melstride_transcribe_wav` calls, and multiple concurrently open sessions.
/// - Once the final session closes, the strong count reaches zero and the
///   runtime shuts down cleanly without leaking background threads on idle or
///   library unload.
static SHARED_RUNTIME: Mutex<Weak<Runtime>> = Mutex::new(Weak::new());

/// Opaque session handle exposed to C callers as `MelstrideSession`.
///
/// Reuse one session across clips to keep the loaded model runner alive and
/// avoid repeated startup costs.
pub struct MelstrideSession {
    // Field drop order is significant: `transcriber` MUST drop before
    // `runtime` and outside `runtime.enter()`, so `RunnerProcess`'s Drop
    // closes runner stdin synchronously and hands child reaping to its
    // standalone reaper thread before the shared runtime can shut down.
    transcriber: LocalTranscriber,
    runtime: Arc<Runtime>,
    // Defense-in-depth guard detecting accidental concurrent
    // `melstride_transcribe_wav` calls on the same session handle.
    busy: AtomicBool,
}

struct BusyGuard<'a>(&'a AtomicBool);

impl<'a> BusyGuard<'a> {
    fn try_acquire(flag: &'a AtomicBool) -> Option<Self> {
        flag.compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
            .ok()
            .map(|_| Self(flag))
    }
}

impl Drop for BusyGuard<'_> {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

#[derive(Debug)]
struct FfiError {
    code: i32,
    message: String,
}

impl FfiError {
    fn new(code: i32, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
        }
    }
}

fn build_runtime() -> std::io::Result<Runtime> {
    Builder::new_multi_thread()
        .worker_threads(1)
        .thread_name("melstride-ffi")
        .enable_all()
        .build()
}

fn acquire_runtime() -> Result<Arc<Runtime>, FfiError> {
    let mut slot = SHARED_RUNTIME.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(rt) = slot.upgrade() {
        return Ok(rt);
    }
    let rt =
        Arc::new(build_runtime().map_err(|e| {
            FfiError::new(MELSTRIDE_ERR_INTERNAL, format!("runtime init failed: {e}"))
        })?);
    *slot = Arc::downgrade(&rt);
    Ok(rt)
}

fn map_melstride_error(err: MelstrideError) -> FfiError {
    let code = match &err {
        MelstrideError::InvalidInput(_) => MELSTRIDE_ERR_INVALID_ARGUMENT,
        MelstrideError::Model(_) => MELSTRIDE_ERR_MODEL,
        MelstrideError::Config(_) => MELSTRIDE_ERR_CONFIG,
        MelstrideError::Audio(_) => MELSTRIDE_ERR_AUDIO,
        MelstrideError::Asr(_) | MelstrideError::Polish(_) | MelstrideError::Inject(_) => {
            MELSTRIDE_ERR_TRANSCRIBE
        }
        MelstrideError::RunnerCrashed(_) => MELSTRIDE_ERR_RUNNER_CRASHED,
        MelstrideError::RunnerTimeout(_) => MELSTRIDE_ERR_RUNNER_TIMEOUT,
        MelstrideError::Io(_) => MELSTRIDE_ERR_IO,
    };
    FfiError::new(code, err.to_string())
}

/// Convert an error string into a heap-allocated NUL-terminated UTF-8 C string.
///
/// Any interior NUL byte in the diagnostic message is escaped as `\0` so error
/// reporting never fails to construct a valid C string.
fn error_to_c_string(message: &str) -> *mut c_char {
    let cstr = match CString::new(message) {
        Ok(s) => s,
        Err(_) => {
            let sanitized = message.replace('\0', "\\0");
            CString::new(sanitized).expect("sanitized string contains no NUL bytes")
        }
    };
    cstr.into_raw()
}

/// Convert a transcription result string into a heap-allocated NUL-terminated
/// UTF-8 C string, rejecting interior NUL bytes rather than silently truncating.
fn output_to_c_string(text: String) -> Result<*mut c_char, FfiError> {
    CString::new(text).map(CString::into_raw).map_err(|_| {
        FfiError::new(
            MELSTRIDE_ERR_INTERNAL,
            "transcription output contains an interior NUL byte",
        )
    })
}

/// Validated optional `*mut *mut c_char` output slot for FFI error messages.
///
/// Constructing `ErrorSlot` via [`ErrorSlot::new`] asserts the caller's safety
/// contract for `error` once, keeping the panic-containment boundary itself a
/// safe function with narrow, explicit `unsafe` blocks inside its closure.
struct ErrorSlot(*mut *mut c_char);

impl ErrorSlot {
    /// Wrap a raw `char **error` output pointer.
    ///
    /// # Safety
    ///
    /// If `ptr` is non-NULL, it must be valid, properly aligned, writable for
    /// the duration of the enclosing FFI call, and not aliased by any other
    /// pointer written during that call.
    unsafe fn new(ptr: *mut *mut c_char) -> Self {
        Self(ptr)
    }

    fn write_message(&self, message: &str) {
        if !self.0.is_null() {
            let msg_ptr = error_to_c_string(message);
            // SAFETY: Guaranteed by `ErrorSlot::new` construction contract.
            unsafe {
                self.0.write(msg_ptr);
            }
        }
    }
}

/// Read a required, non-NULL, NUL-terminated UTF-8 input string.
///
/// # Safety
///
/// If `ptr` is non-NULL, it must point to a valid NUL-terminated C string that
/// remains immutable for the duration of this call.
unsafe fn read_utf8_cstr<'a>(ptr: *const c_char, field: &str) -> Result<&'a str, FfiError> {
    if ptr.is_null() {
        return Err(FfiError::new(
            MELSTRIDE_ERR_INVALID_ARGUMENT,
            format!("{field} must not be NULL"),
        ));
    }
    // SAFETY: Caller guarantees `ptr` points to a valid NUL-terminated C string
    // for the lifetime of this FFI call.
    let cstr = unsafe { CStr::from_ptr(ptr) };
    cstr.to_str().map_err(|e| {
        FfiError::new(
            MELSTRIDE_ERR_INVALID_ARGUMENT,
            format!("{field} must be valid UTF-8: {e}"),
        )
    })
}

fn panic_payload_message(payload: &(dyn Any + Send)) -> String {
    if let Some(s) = payload.downcast_ref::<&str>() {
        format!("internal panic: {s}")
    } else if let Some(s) = payload.downcast_ref::<String>() {
        format!("internal panic: {s}")
    } else {
        "internal panic".to_string()
    }
}

/// Execute a fallible FFI body, catching any Rust panic before it can cross the
/// C ABI boundary and writing a diagnostic to `error` when non-NULL.
fn catch_ffi_status<F>(error: ErrorSlot, f: F) -> i32
where
    F: FnOnce() -> Result<(), FfiError>,
{
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(())) => MELSTRIDE_OK,
        Ok(Err(err)) => {
            error.write_message(&err.message);
            err.code
        }
        Err(payload) => {
            let msg = panic_payload_message(&*payload);
            // Drop the payload inside a nested catch_unwind in case a custom
            // panic payload panics in Drop.
            let _ = catch_unwind(AssertUnwindSafe(move || drop(payload)));
            let _ = catch_unwind(AssertUnwindSafe(|| {
                error.write_message(&msg);
            }));
            MELSTRIDE_ERR_PANIC
        }
    }
}

/// Execute a void FFI cleanup body, containing any unwinding panic.
fn catch_ffi_void<F>(f: F)
where
    F: FnOnce(),
{
    if let Err(payload) = catch_unwind(AssertUnwindSafe(f)) {
        let _ = catch_unwind(AssertUnwindSafe(move || drop(payload)));
    }
}

/// Return the C ABI version implemented by this library.
///
/// Always returns `1` ([`MELSTRIDE_ABI_VERSION`]).
#[unsafe(no_mangle)]
pub extern "C" fn melstride_abi_version() -> u32 {
    MELSTRIDE_ABI_VERSION
}

/// Open a local transcription session for an installed Melstride model.
///
/// Returns `0` ([`MELSTRIDE_OK`]) on success and a non-zero error code on
/// failure. On success, `*out` is set to a heap-allocated [`MelstrideSession`]
/// that the caller must release with [`melstride_close`], and `*error` (when
/// non-NULL) is set to `NULL`. On failure, `*out` (when non-NULL) is set to
/// `NULL` and `*error` (when non-NULL) is set to a newly allocated UTF-8 error
/// string that the caller must free with [`melstride_string_free`].
///
/// # Safety
///
/// - If `model` is non-NULL, it must point to a valid, NUL-terminated C string
///   that remains readable and immutable for the duration of this call.
/// - If `out` is non-NULL, it must be valid, properly aligned, and writable.
/// - If `error` is non-NULL, it must be valid, properly aligned, and writable.
/// - `out` and `error` must not alias each other.
/// - Must not be called from inside a Tokio async runtime thread.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn melstride_open(
    model: *const c_char,
    out: *mut *mut MelstrideSession,
    error: *mut *mut c_char,
) -> i32 {
    if !out.is_null() && !error.is_null() && ptr::eq(out.cast::<()>(), error.cast::<()>()) {
        // SAFETY: `out` is non-NULL and caller guarantees it is aligned and writable.
        unsafe {
            out.write(ptr::null_mut());
        }
        return MELSTRIDE_ERR_INVALID_ARGUMENT;
    }

    if !error.is_null() {
        // SAFETY: Caller guarantees `error` is valid, aligned, writable, and non-aliasing.
        unsafe {
            error.write(ptr::null_mut());
        }
    }

    if !out.is_null() {
        // SAFETY: Caller guarantees `out` is valid, aligned, writable, and non-aliasing.
        unsafe {
            out.write(ptr::null_mut());
        }
    }

    // SAFETY: `error` is either NULL or a valid, aligned, writable, non-aliasing pointer.
    let error_slot = unsafe { ErrorSlot::new(error) };

    catch_ffi_status(error_slot, || {
        if out.is_null() {
            return Err(FfiError::new(
                MELSTRIDE_ERR_INVALID_ARGUMENT,
                "out must not be NULL",
            ));
        }

        // SAFETY: Caller guarantees `model` (if non-NULL) is a valid NUL-terminated C string.
        let model_str = unsafe { read_utf8_cstr(model, "model") }?;
        if model_str.trim().is_empty() {
            return Err(FfiError::new(
                MELSTRIDE_ERR_INVALID_ARGUMENT,
                "model must not be empty",
            ));
        }

        let runtime = acquire_runtime()?;
        let transcriber = runtime
            .block_on(LocalTranscriber::load(model_str))
            .map_err(map_melstride_error)?;

        let session = Box::new(MelstrideSession {
            transcriber,
            runtime,
            busy: AtomicBool::new(false),
        });

        // SAFETY: `out` was checked non-NULL and caller guarantees it is valid and writable.
        unsafe {
            out.write(Box::into_raw(session));
        }
        Ok(())
    })
}

/// Transcribe a WAV file using an open [`MelstrideSession`].
///
/// Returns `0` ([`MELSTRIDE_OK`]) on success and a non-zero error code on
/// failure. On success, `*text` is set to a newly allocated NUL-terminated
/// UTF-8 transcript string that the caller must free with
/// [`melstride_string_free`], and `*error` (when non-NULL) is set to `NULL`.
/// On failure, `*text` (when non-NULL) is set to `NULL` and `*error` (when
/// non-NULL) is set to a newly allocated UTF-8 error string that the caller
/// must free with [`melstride_string_free`].
///
/// # Safety
///
/// - If `session` is non-NULL, it must be a live handle returned by
///   [`melstride_open`] that has not been passed to [`melstride_close`].
/// - `session` must NOT be used or closed concurrently from another thread.
/// - If `path` is non-NULL, it must point to a valid, NUL-terminated C string
///   that remains readable and immutable for the duration of this call.
/// - If `text` is non-NULL, it must be valid, properly aligned, and writable.
/// - If `error` is non-NULL, it must be valid, properly aligned, and writable.
/// - `text` and `error` must not alias each other.
/// - Must not be called from inside a Tokio async runtime thread.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn melstride_transcribe_wav(
    session: *mut MelstrideSession,
    path: *const c_char,
    text: *mut *mut c_char,
    error: *mut *mut c_char,
) -> i32 {
    if !text.is_null() && !error.is_null() && ptr::eq(text, error) {
        // SAFETY: `text` is non-NULL and caller guarantees it is aligned and writable.
        unsafe {
            text.write(ptr::null_mut());
        }
        return MELSTRIDE_ERR_INVALID_ARGUMENT;
    }

    if !error.is_null() {
        // SAFETY: Caller guarantees `error` is valid, aligned, writable, and non-aliasing.
        unsafe {
            error.write(ptr::null_mut());
        }
    }

    if !text.is_null() {
        // SAFETY: Caller guarantees `text` is valid, aligned, writable, and non-aliasing.
        unsafe {
            text.write(ptr::null_mut());
        }
    }

    // SAFETY: `error` is either NULL or a valid, aligned, writable, non-aliasing pointer.
    let error_slot = unsafe { ErrorSlot::new(error) };

    catch_ffi_status(error_slot, || {
        if text.is_null() {
            return Err(FfiError::new(
                MELSTRIDE_ERR_INVALID_ARGUMENT,
                "text must not be NULL",
            ));
        }
        if session.is_null() {
            return Err(FfiError::new(
                MELSTRIDE_ERR_INVALID_ARGUMENT,
                "session must not be NULL",
            ));
        }

        // SAFETY: Caller guarantees `path` (if non-NULL) is a valid NUL-terminated C string.
        let path_str = unsafe { read_utf8_cstr(path, "path") }?;
        if path_str.is_empty() {
            return Err(FfiError::new(
                MELSTRIDE_ERR_INVALID_ARGUMENT,
                "path must not be empty",
            ));
        }

        // SAFETY: `session` was checked non-NULL and caller guarantees it is
        // a live handle returned by `melstride_open` and not concurrently closed.
        // We take only a shared reference (`&MelstrideSession`), so even an
        // accidental concurrent call cannot create aliased `&mut` references;
        // `BusyGuard` rejects concurrent use deterministically.
        let session_ref = unsafe { &*session };
        let _busy_guard = BusyGuard::try_acquire(&session_ref.busy).ok_or_else(|| {
            FfiError::new(
                MELSTRIDE_ERR_INVALID_ARGUMENT,
                "session is already in use; concurrent use of a MelstrideSession is not allowed",
            )
        })?;

        let transcription = session_ref
            .runtime
            .block_on(session_ref.transcriber.transcribe_wav(path_str))
            .map_err(map_melstride_error)?;

        let text_ptr = output_to_c_string(transcription.text)?;

        // SAFETY: `text` was checked non-NULL and caller guarantees it is valid and writable.
        unsafe {
            text.write(text_ptr);
        }
        Ok(())
    })
}

/// Close a [`MelstrideSession`] and release its resources.
///
/// Passing `NULL` is a safe no-op.
///
/// # Safety
///
/// - `session` must be `NULL` or a live handle returned by [`melstride_open`]
///   that has not already been closed.
/// - Must NOT be called concurrently with [`melstride_transcribe_wav`] or
///   another [`melstride_close`] on the same session.
/// - After this call returns, `session` is invalid and must not be used again.
/// - Must not be called from inside a Tokio async runtime thread.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn melstride_close(session: *mut MelstrideSession) {
    if session.is_null() {
        return;
    }
    catch_ffi_void(|| {
        // SAFETY: `session` is non-NULL, was created via `Box::into_raw` in
        // `melstride_open`, has not been previously closed, and has no
        // concurrent borrowers per caller contract.
        let owned = unsafe { Box::from_raw(session) };
        drop(owned);
    });
}

/// Free a UTF-8 C string allocated by this library (`*text` or `*error`).
///
/// Passing `NULL` is a safe no-op.
///
/// # Safety
///
/// - `s` must be `NULL` or a pointer previously written to `*text` or `*error`
///   by [`melstride_open`] or [`melstride_transcribe_wav`] that has not already
///   been freed.
/// - The caller must not have modified the string's NUL-terminated length.
/// - Never pass pointers allocated by libc `malloc` or static string literals.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn melstride_string_free(s: *mut c_char) {
    if s.is_null() {
        return;
    }
    catch_ffi_void(|| {
        // SAFETY: `s` is non-NULL, was created via `CString::into_raw` by this
        // library, has not been previously freed, and retains its original
        // NUL-terminated length per caller contract.
        let owned = unsafe { CString::from_raw(s) };
        drop(owned);
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Serializes tests that touch the process-global `SHARED_RUNTIME` cache
    /// (`open` acquires it; the reuse test asserts an exact strong count).
    static RUNTIME_LOCK: Mutex<()> = Mutex::new(());

    unsafe fn take_c_string(ptr: *mut c_char) -> String {
        assert!(!ptr.is_null(), "expected non-NULL C string");
        // SAFETY: Caller passes a valid pointer allocated by this library.
        let s = unsafe { CStr::from_ptr(ptr) }
            .to_str()
            .expect("FFI string must be valid UTF-8")
            .to_owned();
        // SAFETY: Pointer was allocated by this library and is freed once here.
        unsafe {
            melstride_string_free(ptr);
        }
        s
    }

    #[test]
    fn abi_version_is_one() {
        assert_eq!(melstride_abi_version(), 1);
        assert_eq!(melstride_abi_version(), MELSTRIDE_ABI_VERSION);
    }

    #[test]
    fn close_and_string_free_accept_null() {
        // SAFETY: NULL is explicitly defined as a safe no-op.
        unsafe {
            melstride_close(ptr::null_mut());
            melstride_string_free(ptr::null_mut());
        }
    }

    #[test]
    fn open_validates_arguments_and_nulls_outputs() {
        let model = CString::new("whisper:tiny").unwrap();

        // out == NULL with error != NULL
        let mut err: *mut c_char = ptr::dangling_mut();
        // SAFETY: Valid C string and writable error slot.
        let rc = unsafe { melstride_open(model.as_ptr(), ptr::null_mut(), &mut err) };
        assert_eq!(rc, MELSTRIDE_ERR_INVALID_ARGUMENT);
        let msg = unsafe { take_c_string(err) };
        assert!(msg.contains("out"), "unexpected error: {msg}");

        // out == NULL with error == NULL
        // SAFETY: Valid C string; NULL out and error are handled safely.
        let rc = unsafe { melstride_open(model.as_ptr(), ptr::null_mut(), ptr::null_mut()) };
        assert_eq!(rc, MELSTRIDE_ERR_INVALID_ARGUMENT);

        // model == NULL resets *out to NULL even when pre-populated
        let mut out: *mut MelstrideSession = ptr::dangling_mut();
        let mut err: *mut c_char = ptr::dangling_mut();
        // SAFETY: Valid writable out and error slots.
        let rc = unsafe { melstride_open(ptr::null(), &mut out, &mut err) };
        assert_eq!(rc, MELSTRIDE_ERR_INVALID_ARGUMENT);
        assert!(out.is_null(), "*out must be reset to NULL on failure");
        let msg = unsafe { take_c_string(err) };
        assert!(msg.contains("model"), "unexpected error: {msg}");

        // Empty and whitespace-only model names are rejected
        for blank in ["", "   \t\n"] {
            let blank_c = CString::new(blank).unwrap();
            let mut out: *mut MelstrideSession = ptr::dangling_mut();
            let mut err: *mut c_char = ptr::null_mut();
            // SAFETY: Valid C string and writable output slots.
            let rc = unsafe { melstride_open(blank_c.as_ptr(), &mut out, &mut err) };
            assert_eq!(rc, MELSTRIDE_ERR_INVALID_ARGUMENT);
            assert!(out.is_null());
            let msg = unsafe { take_c_string(err) };
            assert!(msg.contains("empty"), "unexpected error: {msg}");
        }

        // Invalid UTF-8 model string is rejected
        let bad_utf8: [u8; 3] = [0xff, 0xfe, 0x00];
        let mut out: *mut MelstrideSession = ptr::dangling_mut();
        let mut err: *mut c_char = ptr::null_mut();
        // SAFETY: `bad_utf8` is NUL-terminated; output slots are valid.
        let rc = unsafe { melstride_open(bad_utf8.as_ptr().cast(), &mut out, &mut err) };
        assert_eq!(rc, MELSTRIDE_ERR_INVALID_ARGUMENT);
        assert!(out.is_null());
        let msg = unsafe { take_c_string(err) };
        assert!(msg.contains("UTF-8"), "unexpected error: {msg}");

        // Aliased out and error pointers are rejected without UB
        let mut aliased: *mut c_char = ptr::dangling_mut();
        let out_alias = (&mut aliased as *mut *mut c_char).cast::<*mut MelstrideSession>();
        let err_alias = &mut aliased as *mut *mut c_char;
        // SAFETY: Slot is valid and aligned for pointer writes; aliasing is rejected early.
        let rc = unsafe { melstride_open(model.as_ptr(), out_alias, err_alias) };
        assert_eq!(rc, MELSTRIDE_ERR_INVALID_ARGUMENT);
        assert!(aliased.is_null());
    }

    #[test]
    fn open_rejects_unknown_and_non_speech_models() {
        let _lock = RUNTIME_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let unknown = CString::new("missing:unknown").unwrap();
        let mut out: *mut MelstrideSession = ptr::dangling_mut();
        let mut err: *mut c_char = ptr::null_mut();
        // SAFETY: Valid C string and writable output slots.
        let rc = unsafe { melstride_open(unknown.as_ptr(), &mut out, &mut err) };
        assert_eq!(rc, MELSTRIDE_ERR_MODEL);
        assert!(out.is_null());
        let msg = unsafe { take_c_string(err) };
        assert!(!msg.is_empty());

        let non_speech = CString::new("qwen2.5:0.5b").unwrap();
        let mut out: *mut MelstrideSession = ptr::dangling_mut();
        let mut err: *mut c_char = ptr::null_mut();
        // SAFETY: Valid C string and writable output slots.
        let rc = unsafe { melstride_open(non_speech.as_ptr(), &mut out, &mut err) };
        assert_eq!(rc, MELSTRIDE_ERR_INVALID_ARGUMENT);
        assert!(out.is_null());
        let msg = unsafe { take_c_string(err) };
        assert!(
            msg.contains("not a local transcription model"),
            "got: {msg}"
        );
    }

    #[test]
    fn transcribe_validates_arguments_and_nulls_outputs() {
        let path = CString::new("speech.wav").unwrap();

        // text == NULL with error != NULL
        let mut err: *mut c_char = ptr::dangling_mut();
        // SAFETY: Valid C string and writable error slot.
        let rc = unsafe {
            melstride_transcribe_wav(ptr::null_mut(), path.as_ptr(), ptr::null_mut(), &mut err)
        };
        assert_eq!(rc, MELSTRIDE_ERR_INVALID_ARGUMENT);
        let msg = unsafe { take_c_string(err) };
        assert!(msg.contains("text"), "unexpected error: {msg}");

        // session == NULL resets *text to NULL
        let mut text: *mut c_char = ptr::dangling_mut();
        let mut err: *mut c_char = ptr::dangling_mut();
        // SAFETY: Valid C string and writable output slots.
        let rc = unsafe {
            melstride_transcribe_wav(ptr::null_mut(), path.as_ptr(), &mut text, &mut err)
        };
        assert_eq!(rc, MELSTRIDE_ERR_INVALID_ARGUMENT);
        assert!(text.is_null(), "*text must be reset to NULL on failure");
        let msg = unsafe { take_c_string(err) };
        assert!(msg.contains("session"), "unexpected error: {msg}");

        // Aliased text and error pointers are rejected without UB
        let mut aliased: *mut c_char = ptr::dangling_mut();
        let ptr_alias = &mut aliased as *mut *mut c_char;
        // SAFETY: Valid slot; aliasing is detected before writing both.
        let rc = unsafe {
            melstride_transcribe_wav(ptr::null_mut(), path.as_ptr(), ptr_alias, ptr_alias)
        };
        assert_eq!(rc, MELSTRIDE_ERR_INVALID_ARGUMENT);
        assert!(aliased.is_null());
    }

    #[test]
    fn panic_containment_catches_all_payload_types() {
        // &str panic payload
        let mut err: *mut c_char = ptr::null_mut();
        // SAFETY: `err` is valid and writable.
        let rc = catch_ffi_status(unsafe { ErrorSlot::new(&mut err) }, || {
            panic!("boom str");
        });
        assert_eq!(rc, MELSTRIDE_ERR_PANIC);
        let msg = unsafe { take_c_string(err) };
        assert_eq!(msg, "internal panic: boom str");

        // String panic payload
        let mut err: *mut c_char = ptr::null_mut();
        // SAFETY: `err` is valid and writable.
        let rc = catch_ffi_status(unsafe { ErrorSlot::new(&mut err) }, || {
            panic!("boom {}", 42);
        });
        assert_eq!(rc, MELSTRIDE_ERR_PANIC);
        let msg = unsafe { take_c_string(err) };
        assert_eq!(msg, "internal panic: boom 42");

        // Non-string panic payload
        let mut err: *mut c_char = ptr::null_mut();
        // SAFETY: `err` is valid and writable.
        let rc = catch_ffi_status(unsafe { ErrorSlot::new(&mut err) }, || {
            std::panic::panic_any(12345_u64);
        });
        assert_eq!(rc, MELSTRIDE_ERR_PANIC);
        let msg = unsafe { take_c_string(err) };
        assert_eq!(msg, "internal panic");

        // NULL error slot still contains panics
        // SAFETY: NULL error slot is allowed.
        let rc = catch_ffi_status(unsafe { ErrorSlot::new(ptr::null_mut()) }, || {
            panic!("null error slot");
        });
        assert_eq!(rc, MELSTRIDE_ERR_PANIC);

        // Void boundary contains panics without unwinding
        catch_ffi_void(|| {
            panic!("void cleanup panic");
        });
    }

    #[test]
    fn string_helpers_handle_nul_and_utf8() {
        // Interior NUL in diagnostic error is escaped safely
        let err_ptr = error_to_c_string("bad\0message");
        let err_str = unsafe { take_c_string(err_ptr) };
        assert_eq!(err_str, "bad\\0message");

        // Interior NUL in transcript output is rejected rather than silently truncated
        let res = output_to_c_string("hello\0world".to_string());
        let err = res.expect_err("interior NUL in transcript must error");
        assert_eq!(err.code, MELSTRIDE_ERR_INTERNAL);
        assert!(err.message.contains("NUL"), "got: {}", err.message);

        // Empty transcript produces a valid allocated C string
        let empty_ptr = output_to_c_string(String::new()).unwrap();
        let empty_str = unsafe { take_c_string(empty_ptr) };
        assert_eq!(empty_str, "");

        // Multi-byte UTF-8 round-trips verbatim
        let utf8_ptr = output_to_c_string("héllo — café 日本語".to_string()).unwrap();
        let utf8_str = unsafe { take_c_string(utf8_ptr) };
        assert_eq!(utf8_str, "héllo — café 日本語");
    }

    #[test]
    fn melstride_error_mapping_covers_all_variants() {
        assert_eq!(
            map_melstride_error(MelstrideError::InvalidInput("x".into())).code,
            MELSTRIDE_ERR_INVALID_ARGUMENT
        );
        assert_eq!(
            map_melstride_error(MelstrideError::Model("x".into())).code,
            MELSTRIDE_ERR_MODEL
        );
        assert_eq!(
            map_melstride_error(MelstrideError::Config("x".into())).code,
            MELSTRIDE_ERR_CONFIG
        );
        assert_eq!(
            map_melstride_error(MelstrideError::Audio("x".into())).code,
            MELSTRIDE_ERR_AUDIO
        );
        assert_eq!(
            map_melstride_error(MelstrideError::Asr("x".into())).code,
            MELSTRIDE_ERR_TRANSCRIBE
        );
        assert_eq!(
            map_melstride_error(MelstrideError::Polish("x".into())).code,
            MELSTRIDE_ERR_TRANSCRIBE
        );
        assert_eq!(
            map_melstride_error(MelstrideError::Inject("x".into())).code,
            MELSTRIDE_ERR_TRANSCRIBE
        );
        assert_eq!(
            map_melstride_error(MelstrideError::RunnerCrashed("x".into())).code,
            MELSTRIDE_ERR_RUNNER_CRASHED
        );
        assert_eq!(
            map_melstride_error(MelstrideError::RunnerTimeout("x".into())).code,
            MELSTRIDE_ERR_RUNNER_TIMEOUT
        );
        assert_eq!(
            map_melstride_error(MelstrideError::Io(std::io::Error::other("x"))).code,
            MELSTRIDE_ERR_IO
        );
    }

    #[test]
    fn runtime_is_reused_while_active_and_released_when_idle() {
        let _lock = RUNTIME_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let rt1 = acquire_runtime().expect("build runtime");
        let rt2 = acquire_runtime().expect("reuse runtime");
        assert!(
            Arc::ptr_eq(&rt1, &rt2),
            "active callers must share the same Tokio runtime"
        );
        drop(rt1);
        drop(rt2);
        // Once no sessions hold strong references, the Weak cache expires and
        // a subsequent acquisition creates a fresh runtime cleanly.
        let rt3 = acquire_runtime().expect("recreate runtime after idle");
        assert_eq!(Arc::strong_count(&rt3), 1);
    }

    /// Fake-runner lifecycle test, Linux only: the `dirs` crate honors
    /// `XDG_DATA_HOME`/`XDG_CONFIG_HOME` only there (macOS and Windows use
    /// fixed OS locations). The process environment is never mutated in this
    /// test binary: the parent test builds the fixture on disk and re-runs this
    /// binary as a child with the XDG variables set via `Command::env`, so
    /// parallel tests never observe them and no `set_var` (unsafe) is needed.
    #[cfg(target_os = "linux")]
    mod fake_xdg {
        use super::take_c_string;
        use crate::*;
        use std::os::unix::fs::PermissionsExt;
        use std::path::{Path, PathBuf};
        use std::process::Command;
        use std::sync::atomic::AtomicU64;

        /// Child test id, passed to the test harness with `--exact`.
        const CHILD_TEST: &str = "tests::fake_xdg::lifecycle_child";
        /// Set (to the fixture root) only by the parent; the child is a no-op without it.
        const ROOT_ENV: &str = "MELSTRIDE_FFI_E2E_ROOT";
        /// Printed by the child once its body has fully run.
        const CHILD_DONE: &str = "melstride-ffi-e2e-child-done";

        static UNIQUE_ID: AtomicU64 = AtomicU64::new(1);

        fn make_temp_dir(label: &str) -> PathBuf {
            let id = UNIQUE_ID.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!(
                "melstride-ffi-test-{label}-{}-{id}",
                std::process::id()
            ));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            dir
        }

        fn write_test_wav(path: &Path, sample_rate: u32, samples: &[i16]) {
            let data_bytes = (samples.len() * 2) as u32;
            let mut buf = Vec::with_capacity(44 + data_bytes as usize);
            buf.extend_from_slice(b"RIFF");
            buf.extend_from_slice(&(36u32 + data_bytes).to_le_bytes());
            buf.extend_from_slice(b"WAVE");
            buf.extend_from_slice(b"fmt ");
            buf.extend_from_slice(&16u32.to_le_bytes());
            buf.extend_from_slice(&1u16.to_le_bytes()); // PCM
            buf.extend_from_slice(&1u16.to_le_bytes()); // mono
            buf.extend_from_slice(&sample_rate.to_le_bytes());
            buf.extend_from_slice(&(sample_rate * 2).to_le_bytes()); // byte rate
            buf.extend_from_slice(&2u16.to_le_bytes()); // block align
            buf.extend_from_slice(&16u16.to_le_bytes()); // bits per sample
            buf.extend_from_slice(b"data");
            buf.extend_from_slice(&data_bytes.to_le_bytes());
            for &s in samples {
                buf.extend_from_slice(&s.to_le_bytes());
            }
            std::fs::write(path, buf).unwrap();
        }

        /// Parent: build the fixture, run the child with the XDG env, check it.
        #[test]
        fn end_to_end_session_lifecycle_with_fake_runner() {
            let root = prepare_fixture();
            let output = Command::new(std::env::current_exe().expect("test binary path"))
                .args(["--exact", CHILD_TEST, "--nocapture", "--test-threads=1"])
                .env(ROOT_ENV, &root)
                .env("XDG_DATA_HOME", root.join("data"))
                .env("XDG_CONFIG_HOME", root.join("config"))
                .output()
                .expect("spawn child test process");
            let _ = std::fs::remove_dir_all(&root);

            let stdout = String::from_utf8_lossy(&output.stdout);
            let stderr = String::from_utf8_lossy(&output.stderr);
            assert!(
                output.status.success(),
                "child failed ({}):\n--- stdout ---\n{stdout}\n--- stderr ---\n{stderr}",
                output.status
            );
            // Guards against a renamed child silently matching zero tests.
            assert!(
                stdout.contains(CHILD_DONE),
                "child test body did not run (is CHILD_TEST still correct?):\n{stdout}"
            );
        }

        /// Protocol-v1 fake runner. A raw string keeps the Python indentation
        /// intact (a `\`-newline continuation in a normal string would strip it).
        const FAKE_RUNNER: &str = r#"#!@PYTHON@
import json, struct, sys

def write_json(obj):
    data = json.dumps(obj).encode('utf-8')
    sys.stdout.buffer.write(struct.pack('<IB', len(data), 1) + data)
    sys.stdout.buffer.flush()

def read_exact(n):
    buf = bytearray()
    while len(buf) < n:
        chunk = sys.stdin.buffer.read(n - len(buf))
        if not chunk:
            return None
        buf.extend(chunk)
    return bytes(buf)

def read_frame():
    hdr = read_exact(5)
    if hdr is None:
        return None
    length, kind = struct.unpack('<IB', hdr)
    payload = read_exact(length)
    if payload is None:
        return None
    return kind, payload

write_json({
    'ready': True,
    'protocol': 1,
    'variant': 'whisper',
    'backend': 'cpu',
    'device': 'fake',
    'threads': 1,
    'languages': ['en'],
    'can_force_language': True,
})

count = 0
while True:
    frame = read_frame()
    if frame is None:
        break
    kind, payload = frame
    if kind != 1:
        break
    req = json.loads(payload.decode('utf-8'))
    if req.get('op') != 'transcribe':
        continue
    pcm_frame = read_frame()
    if pcm_frame is None:
        break
    _, pcm = pcm_frame
    samples = len(pcm) // 4
    count += 1
    text = 'bad\x00nul' if samples == 160 else f'héllo clip #{count} ({samples} samples)'
    write_json({
        'id': req['id'],
        'ok': True,
        'text': text,
        'language': 'en',
        'duration_s': samples / 16000.0,
        'segments': [],
        'timings': {'mel_ms': 0.1, 'encode_ms': 0.2, 'decode_ms': 0.3},
    })
"#;

        fn prepare_fixture() -> PathBuf {
            let python = ["/usr/bin/python3", "/usr/local/bin/python3"]
                .into_iter()
                .find(|p| Path::new(p).is_file())
                .expect("python3 required for fake runner end-to-end test");

            let root = make_temp_dir("e2e");
            let data_home = root.join("data");
            let config_home = root.join("config");
            let runner_dir = root.join("runners");
            std::fs::create_dir_all(&runner_dir).unwrap();

            // Install a sparse placeholder matching whisper:tiny's manifest path and size.
            let model_file = data_home
                .join("melstride")
                .join("models")
                .join("whisper-tiny")
                .join("ggml-tiny.bin");
            std::fs::create_dir_all(model_file.parent().unwrap()).unwrap();
            std::fs::File::create(&model_file)
                .unwrap()
                .set_len(77_691_713)
                .unwrap();

            // Install a protocol-v1 fake runner script.
            let runner_path = runner_dir.join("melstride-runner-transcribe");
            let script = FAKE_RUNNER.replace("@PYTHON@", python);
            std::fs::write(&runner_path, script).unwrap();
            std::fs::set_permissions(&runner_path, std::fs::Permissions::from_mode(0o755)).unwrap();

            // Point Melstride config at our fake runner directory.
            let cfg_dir = config_home.join("melstride");
            std::fs::create_dir_all(&cfg_dir).unwrap();
            std::fs::write(
                cfg_dir.join("config.toml"),
                format!("[daemon]\nrunner_dir = \"{}\"\n", runner_dir.display()),
            )
            .unwrap();

            // Create valid WAV clips (plus one special length triggering interior NUL output).
            write_test_wav(&root.join("clip1.wav"), 16_000, &vec![1000i16; 1600]);
            write_test_wav(&root.join("clip2.wav"), 16_000, &vec![-500i16; 3200]);
            write_test_wav(&root.join("nul_output.wav"), 16_000, &vec![250i16; 160]);
            std::fs::write(root.join("corrupt.wav"), b"not a wav file").unwrap();
            root
        }

        /// Child: runs only when spawned by the parent, which sets the XDG
        /// variables for this process alone. A plain `cargo test` run no-ops.
        #[test]
        fn lifecycle_child() {
            let Some(root) = std::env::var_os(ROOT_ENV).map(PathBuf::from) else {
                return;
            };
            let wav1 = root.join("clip1.wav");
            let wav2 = root.join("clip2.wav");
            let wav_nul = root.join("nul_output.wav");
            let wav_bad = root.join("corrupt.wav");

            let model = CString::new("whisper:tiny").unwrap();
            let mut session: *mut MelstrideSession = ptr::null_mut();
            let mut err: *mut c_char = ptr::dangling_mut();

            // SAFETY: Valid C string and writable output slots.
            let rc = unsafe { melstride_open(model.as_ptr(), &mut session, &mut err) };
            if rc != MELSTRIDE_OK {
                let msg = if err.is_null() {
                    "<null>".to_string()
                } else {
                    unsafe { take_c_string(err) }
                };
                panic!("open failed unexpectedly (rc={rc}): {msg}");
            }
            assert!(!session.is_null());
            assert!(err.is_null(), "*error must be reset to NULL on success");

            // Transcribe two clips in sequence on the SAME session (reusing runner + runtime).
            for (wav, expected) in [
                (&wav1, "héllo clip #1 (1600 samples)"),
                (&wav2, "héllo clip #2 (3200 samples)"),
            ] {
                let wav_c = CString::new(wav.to_str().unwrap()).unwrap();
                let mut text: *mut c_char = ptr::null_mut();
                let mut err: *mut c_char = ptr::dangling_mut();
                // SAFETY: Live session, valid C path, writable output slots.
                let rc = unsafe {
                    melstride_transcribe_wav(session, wav_c.as_ptr(), &mut text, &mut err)
                };
                assert_eq!(rc, MELSTRIDE_OK);
                assert!(err.is_null());
                let got = unsafe { take_c_string(text) };
                assert_eq!(got, expected);
            }

            // Null path, empty path, invalid UTF-8 path, missing WAV, and corrupt WAV all fail cleanly.
            {
                let mut text: *mut c_char = ptr::dangling_mut();
                let mut err: *mut c_char = ptr::null_mut();
                // SAFETY: Live session and writable output slots.
                let rc =
                    unsafe { melstride_transcribe_wav(session, ptr::null(), &mut text, &mut err) };
                assert_eq!(rc, MELSTRIDE_ERR_INVALID_ARGUMENT);
                assert!(text.is_null());
                let msg = unsafe { take_c_string(err) };
                assert!(msg.contains("path"));
            }
            {
                let empty = CString::new("").unwrap();
                let mut text: *mut c_char = ptr::dangling_mut();
                let mut err: *mut c_char = ptr::null_mut();
                // SAFETY: Live session, valid C string, writable output slots.
                let rc = unsafe {
                    melstride_transcribe_wav(session, empty.as_ptr(), &mut text, &mut err)
                };
                assert_eq!(rc, MELSTRIDE_ERR_INVALID_ARGUMENT);
                assert!(text.is_null());
                let msg = unsafe { take_c_string(err) };
                assert!(msg.contains("empty"));
            }
            {
                let bad_utf8: [u8; 3] = [0x80, 0xff, 0x00];
                let mut text: *mut c_char = ptr::dangling_mut();
                let mut err: *mut c_char = ptr::null_mut();
                // SAFETY: Live session, NUL-terminated buffer, writable output slots.
                let rc = unsafe {
                    melstride_transcribe_wav(session, bad_utf8.as_ptr().cast(), &mut text, &mut err)
                };
                assert_eq!(rc, MELSTRIDE_ERR_INVALID_ARGUMENT);
                assert!(text.is_null());
                let msg = unsafe { take_c_string(err) };
                assert!(msg.contains("UTF-8"));
            }
            {
                let missing =
                    CString::new(root.join("does-not-exist.wav").to_str().unwrap()).unwrap();
                let mut text: *mut c_char = ptr::dangling_mut();
                let mut err: *mut c_char = ptr::null_mut();
                // SAFETY: Live session, valid C path, writable output slots.
                let rc = unsafe {
                    melstride_transcribe_wav(session, missing.as_ptr(), &mut text, &mut err)
                };
                assert_eq!(rc, MELSTRIDE_ERR_AUDIO);
                assert!(text.is_null());
                let msg = unsafe { take_c_string(err) };
                assert!(!msg.is_empty());
            }
            {
                let corrupt = CString::new(wav_bad.to_str().unwrap()).unwrap();
                let mut text: *mut c_char = ptr::dangling_mut();
                let mut err: *mut c_char = ptr::null_mut();
                // SAFETY: Live session, valid C path, writable output slots.
                let rc = unsafe {
                    melstride_transcribe_wav(session, corrupt.as_ptr(), &mut text, &mut err)
                };
                assert_eq!(rc, MELSTRIDE_ERR_AUDIO);
                assert!(text.is_null());
                let msg = unsafe { take_c_string(err) };
                assert!(!msg.is_empty());
            }

            // Interior NUL in runner output fails safely instead of truncating.
            {
                let nul_c = CString::new(wav_nul.to_str().unwrap()).unwrap();
                let mut text: *mut c_char = ptr::dangling_mut();
                let mut err: *mut c_char = ptr::null_mut();
                // SAFETY: Live session, valid C path, writable output slots.
                let rc = unsafe {
                    melstride_transcribe_wav(session, nul_c.as_ptr(), &mut text, &mut err)
                };
                assert_eq!(rc, MELSTRIDE_ERR_INTERNAL);
                assert!(text.is_null());
                let msg = unsafe { take_c_string(err) };
                assert!(msg.contains("NUL"));
            }

            // Defense-in-depth busy guard rejects accidental concurrent transcribe on one session.
            {
                // SAFETY: `session` is live and not concurrently closed.
                let sref = unsafe { &*session };
                let _held = BusyGuard::try_acquire(&sref.busy).expect("session should be idle");
                let wav_c = CString::new(wav1.to_str().unwrap()).unwrap();
                let mut text: *mut c_char = ptr::dangling_mut();
                let mut err: *mut c_char = ptr::null_mut();
                // SAFETY: Live session, valid C path, writable output slots.
                let rc = unsafe {
                    melstride_transcribe_wav(session, wav_c.as_ptr(), &mut text, &mut err)
                };
                assert_eq!(rc, MELSTRIDE_ERR_INVALID_ARGUMENT);
                assert!(text.is_null());
                let msg = unsafe { take_c_string(err) };
                assert!(msg.contains("already in use"));
            }

            // Open a second session while the first is live and confirm they share one runtime.
            let mut session2: *mut MelstrideSession = ptr::null_mut();
            let mut err2: *mut c_char = ptr::null_mut();
            // SAFETY: Valid C string and writable output slots.
            let rc2 = unsafe { melstride_open(model.as_ptr(), &mut session2, &mut err2) };
            assert_eq!(rc2, MELSTRIDE_OK);
            assert!(!session2.is_null());
            assert!(err2.is_null());
            // SAFETY: Both sessions are live and not concurrently closed.
            unsafe {
                assert!(
                    Arc::ptr_eq(&(*session).runtime, &(*session2).runtime),
                    "concurrent sessions should share the reusable runtime"
                );
            }

            // Cleanly close both sessions.
            // SAFETY: Both handles were created by `melstride_open` and are closed once here.
            unsafe {
                melstride_close(session2);
                melstride_close(session);
            }

            println!("{CHILD_DONE}");
        }
    }
}
