/*
 * Melstride C ABI header (library: melstride_ffi).
 *
 * Licensed under the Apache License, Version 2.0.
 *
 * Contract summary:
 * - All string inputs and outputs are NUL-terminated UTF-8 strings with no
 *   embedded NUL bytes.
 * - Functions returning int32_t return 0 (MELSTRIDE_OK) on success and a
 *   non-zero error code on failure.
 * - Output strings written to *text and *error are allocated by melstride_ffi
 *   and MUST be freed by the caller with melstride_string_free(). Never pass
 *   them to libc free(), and never modify their length or NUL termination.
 * - Output pointer parameters (out, text, error) must point to valid, aligned,
 *   writable storage when non-NULL and must not alias each other.
 * - Session handles returned by melstride_open() MUST be closed exactly once
 *   with melstride_close().
 * - Thread safety:
 *     * No concurrent use or close per MelstrideSession. Calling
 *       melstride_transcribe_wav() concurrently on the same session, or
 *       calling melstride_close() concurrently with any operation on the same
 *       session, violates the ABI contract (concurrent close is undefined
 *       behavior).
 *     * A session may be transferred between threads with external
 *       synchronization establishing a happens-before relationship.
 *     * Distinct MelstrideSession handles may be used concurrently on
 *       different threads.
 *     * melstride_abi_version() and melstride_string_free() (on distinct
 *       pointers) are thread-safe.
 * - Panic containment: Rust panics are caught at the FFI boundary and
 *   reported as MELSTRIDE_ERR_PANIC rather than unwinding into C.
 */

#ifndef MELSTRIDE_H
#define MELSTRIDE_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/** Compile-time C ABI version expected by this header. */
#define MELSTRIDE_ABI_VERSION 1u

/** Status codes returned by fallible Melstride C API functions. */
#define MELSTRIDE_OK 0
#define MELSTRIDE_ERR_INVALID_ARGUMENT 1
#define MELSTRIDE_ERR_MODEL 2
#define MELSTRIDE_ERR_CONFIG 3
#define MELSTRIDE_ERR_AUDIO 4
#define MELSTRIDE_ERR_TRANSCRIBE 5
#define MELSTRIDE_ERR_RUNNER_CRASHED 6
#define MELSTRIDE_ERR_RUNNER_TIMEOUT 7
#define MELSTRIDE_ERR_IO 8
#define MELSTRIDE_ERR_INTERNAL 9
#define MELSTRIDE_ERR_PANIC 10

/**
 * Opaque handle to a loaded local transcription session.
 *
 * Reuse one session across multiple WAV files to keep the model loaded and
 * amortize runner startup cost.
 */
typedef struct MelstrideSession MelstrideSession;

/**
 * Return the runtime C ABI version of the loaded melstride_ffi library.
 *
 * Always returns 1 (MELSTRIDE_ABI_VERSION) for this ABI contract.
 * Callers should verify melstride_abi_version() == MELSTRIDE_ABI_VERSION
 * before invoking other functions.
 */
uint32_t melstride_abi_version(void);

/**
 * Open a local transcription session for an already-installed model.
 *
 * Models are not downloaded automatically; install them first with
 * `melstride pull <model>`.
 *
 * Parameters:
 * - model: Required, non-NULL, non-empty, NUL-terminated UTF-8 model id or
 *          name:tag (for example, "whisper:tiny" or "parakeet:0.6b-v3").
 *          Must not contain embedded NUL bytes.
 * - out:   Required, non-NULL pointer receiving the new MelstrideSession* on
 *          success. Always set to NULL on failure. Must not alias `error`.
 * - error: Optional pointer (may be NULL). When non-NULL, initialized to NULL
 *          on entry; on failure, set to a newly allocated NUL-terminated UTF-8
 *          error description that the caller MUST free with
 *          melstride_string_free(). Any previous pointer stored at *error is
 *          overwritten without freeing it.
 *
 * Returns:
 * - 0 (MELSTRIDE_OK) on success, with *out set to a valid session handle and
 *   *error (if non-NULL) set to NULL.
 * - Non-zero error code on failure, with *out (if non-NULL) set to NULL and
 *   *error (if non-NULL) set to an error message.
 *
 * Ownership:
 * - Caller owns *out on success and must call melstride_close(*out) once.
 * - Caller owns *error on failure and must call melstride_string_free(*error).
 */
int32_t melstride_open(
    const char *model,
    MelstrideSession **out,
    char **error
);

/**
 * Transcribe a local WAV file using an open session.
 *
 * Parameters:
 * - session: Required, non-NULL, live session returned by melstride_open().
 *            Must NOT be used or closed concurrently on another thread.
 * - path:    Required, non-NULL, non-empty, NUL-terminated UTF-8 filesystem
 *            path to a WAV file. Must not contain embedded NUL bytes.
 * - text:    Required, non-NULL pointer receiving a newly allocated
 *            NUL-terminated UTF-8 transcript string on success (which may be
 *            empty ""). Always set to NULL on failure. Must not alias `error`.
 *            Any previous pointer stored at *text is overwritten without
 *            freeing it.
 * - error:   Optional pointer (may be NULL). When non-NULL, initialized to
 *            NULL on entry; on failure, set to a newly allocated
 *            NUL-terminated UTF-8 error description.
 *
 * Returns:
 * - 0 (MELSTRIDE_OK) on success, with *text set to a valid UTF-8 C string and
 *   *error (if non-NULL) set to NULL.
 * - Non-zero error code on failure, with *text (if non-NULL) set to NULL and
 *   *error (if non-NULL) set to an error message.
 *
 * Ownership:
 * - Caller owns *text on success and must call melstride_string_free(*text).
 * - Caller owns *error on failure and must call melstride_string_free(*error).
 */
int32_t melstride_transcribe_wav(
    MelstrideSession *session,
    const char *path,
    char **text,
    char **error
);

/**
 * Close a session and release its underlying model runner and runtime handle.
 *
 * Passing NULL is a safe no-op.
 *
 * Safety:
 * - `session` must be NULL or a live pointer returned by melstride_open() that
 *   has not already been closed.
 * - Must NOT be called concurrently with melstride_transcribe_wav() or another
 *   melstride_close() on the same session.
 * - After melstride_close() returns, `session` is invalid and must not be
 *   dereferenced or closed again.
 */
void melstride_close(MelstrideSession *session);

/**
 * Free a UTF-8 string allocated by melstride_ffi (*text or *error).
 *
 * Passing NULL is a safe no-op.
 *
 * Safety:
 * - `s` must be NULL or a pointer previously returned via `*text` or `*error`
 *   by melstride_open() or melstride_transcribe_wav() that has not already
 *   been freed.
 * - The string's NUL-terminated length must not have been modified by the
 *   caller.
 * - Never pass pointers allocated by malloc() or static string literals.
 */
void melstride_string_free(char *s);

#ifdef __cplusplus
}
#endif

#endif /* MELSTRIDE_H */
