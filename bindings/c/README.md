# Melstride C Bindings (`melstride_ffi`)

C ABI bindings for Melstride's local transcription session (`LocalTranscriber`),
packaged as an independent Cargo workspace under `bindings/c`.

## C ABI Summary

Header: [`include/melstride.h`](include/melstride.h)

Shared library: `melstride_ffi` (`libmelstride_ffi.so`, `libmelstride_ffi.dylib`, `melstride_ffi.dll`)

```c
uint32_t melstride_abi_version(void);
int32_t  melstride_open(const char *model, MelstrideSession **out, char **error);
int32_t  melstride_transcribe_wav(MelstrideSession *session, const char *path, char **text, char **error);
void     melstride_close(MelstrideSession *session);
void     melstride_string_free(char *s);
```

Contract highlights:

- `melstride_abi_version()` returns `1` (`MELSTRIDE_ABI_VERSION`).
- All string inputs and outputs are NUL-terminated UTF-8 with no embedded NUL
  bytes.
- `0` (`MELSTRIDE_OK`) indicates success; non-zero indicates failure.
- Caller owns all returned `*text` and `*error` strings and must free them with
  `melstride_string_free()` (never libc `free()`).
- Caller owns `*out` on success and must close it once with `melstride_close()`.
  Passing `NULL` to `melstride_close()` or `melstride_string_free()` is a safe
  no-op.
- **No concurrent use or close per session.** Distinct sessions may be used
  concurrently on separate threads; moving a session across threads requires
  external synchronization.
- Rust panics are caught at the FFI boundary and returned as
  `MELSTRIDE_ERR_PANIC`.

## Build

From `bindings/c`:

```sh
cargo build --release
```

Locate the Cargo target directory (respecting `CARGO_TARGET_DIR` / shared target
configuration):

```sh
TARGET_DIR="$(cargo metadata --no-deps --format-version 1 |
  python3 -c 'import json,sys; print(json.load(sys.stdin)["target_directory"])')"
LIB_DIR="$TARGET_DIR/release"
```

## Compile and Run the C Example

```sh
cc -std=c99 -Wall -Wextra -Wpedantic -Werror \
  -Iinclude examples/transcribe.c \
  -L"$LIB_DIR" -Wl,-rpath,"$LIB_DIR" -lmelstride_ffi \
  -o /tmp/melstride-transcribe-c
```

Ensure the model is pulled (`melstride pull whisper:tiny`) and the transcription
runner (`melstride-runner-transcribe`) is available via `[daemon] runner_dir` in
`config.toml`, managed runners, or beside your executable:

```sh
/tmp/melstride-transcribe-c whisper:tiny speech.wav
```

## Tests

Run the Rust FFI unit and end-to-end lifecycle tests:

```sh
cargo test
```

Compile and run the C ABI test against the built `libmelstride_ffi`:

```sh
cargo build
LIB_DIR="$TARGET_DIR/debug"
cc -std=c99 -Wall -Wextra -Wpedantic -Werror \
  -Iinclude tests/abi_test.c \
  -L"$LIB_DIR" -Wl,-rpath,"$LIB_DIR" -lmelstride_ffi \
  -o /tmp/melstride-abi-test
/tmp/melstride-abi-test
```
