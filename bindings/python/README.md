# Melstride Python Bindings

Python standard-library `ctypes` bindings for the Melstride C ABI (`melstride_ffi`, ABI v1).
No third-party dependencies, no automatic network requests, and no package publication step.

## Requirements

- Python 3.10+
- A built `melstride_ffi` shared library (`libmelstride_ffi.so`, `libmelstride_ffi.dylib`, or `melstride_ffi.dll`)

## Library Location

Set `MELSTRIDE_FFI_LIBRARY` to the **absolute path** of the `melstride_ffi` shared library:

```sh
export MELSTRIDE_FFI_LIBRARY=/absolute/path/to/libmelstride_ffi.so
```

Relative paths are rejected. You can also pass `library_path="/absolute/path/to/libmelstride_ffi.so"` directly to `Session(...)`. If `MELSTRIDE_FFI_LIBRARY` is unset, the binding falls back to the system dynamic linker lookup for `melstride_ffi`.

## Usage

```python
from melstride import Session

with Session("whisper:tiny") as session:
    print(session.transcribe_wav("clip1.wav"))
    print(session.transcribe_wav("clip2.wav"))
```

- **Reusable**: a single `Session` can transcribe multiple WAV files.
- **Context-managed**: `with Session(...) as session:` closes the native session on exit. `session.close()` is idempotent.
- **Thread-safe**: per-session locking serializes `transcribe_wav()` and `close()`, satisfying the C ABI rule against concurrent use or close per session.
- **Leak-free**: all returned transcript and error strings are freed with `melstride_string_free`.
- **UTF-8 / NUL safety**: `model` and `path` must be valid UTF-8 strings without embedded NUL bytes.

## Runnable Example

```sh
MELSTRIDE_FFI_LIBRARY=/absolute/path/to/libmelstride_ffi.so \
  python3 bindings/python/examples/transcribe_wav.py whisper:tiny speech.wav
```

## Unit Tests

Run the stdlib `unittest` suite (compiles a local C test double against the C ABI contract to verify ABI checking, error handling, leak freedom, and thread safety):

```sh
python3 -m unittest discover -s bindings/python/tests -v
```
