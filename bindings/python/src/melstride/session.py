"""Context-managed, thread-safe Melstride transcription session."""

from __future__ import annotations

import ctypes
import os
import threading
from types import TracebackType

from ._ffi import MelstrideError, _FFIBinding, load_library


def _encode_c_string(value: str, name: str) -> bytes:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be str, got {type(value).__name__}")
    if "\x00" in value:
        raise ValueError(f"{name} must not contain NUL bytes")
    try:
        return value.encode("utf-8", errors="strict")
    except UnicodeEncodeError as exc:
        raise ValueError(f"{name} must be valid UTF-8") from exc


class Session:
    """Reusable, thread-safe transcription session backed by MelstrideSession."""

    def __init__(
        self,
        model: str,
        *,
        library_path: str | os.PathLike[str] | None = None,
    ) -> None:
        self._lock = threading.Lock()
        self._ffi: _FFIBinding | None = None
        self._handle: int | None = None

        model_bytes = _encode_c_string(model, "model")
        ffi = load_library(library_path)

        out_session = ctypes.c_void_p()
        out_error = ctypes.c_void_p()
        rc = ffi.open(model_bytes, ctypes.byref(out_session), ctypes.byref(out_error))
        try:
            err_msg = ffi.take_string(out_error, strict=False)
        finally:
            if out_error.value:
                ffi.string_free(out_error)
                out_error.value = None

        if rc != 0:
            if out_session.value:
                ffi.close(out_session)
            raise MelstrideError(
                err_msg or f"melstride_open failed with code {rc}",
                code=rc,
            )

        if not out_session.value:
            raise MelstrideError(
                "melstride_open succeeded but returned a null session",
                code=0,
            )

        self._ffi = ffi
        self._handle = out_session.value

    @property
    def closed(self) -> bool:
        """Whether this session has been closed."""
        with self._lock:
            return self._handle is None

    def transcribe_wav(self, path: str | os.PathLike[str]) -> str:
        """Transcribe a local WAV file and return the UTF-8 transcript."""
        raw_path = os.fspath(path)
        if not isinstance(raw_path, str):
            raise TypeError(
                f"path must be str or PathLike[str], got {type(raw_path).__name__}"
            )
        path_bytes = _encode_c_string(raw_path, "path")

        with self._lock:
            handle = self._handle
            ffi = self._ffi
            if handle is None or ffi is None:
                raise MelstrideError("Session is closed")

            out_text = ctypes.c_void_p()
            out_error = ctypes.c_void_p()
            rc = ffi.transcribe_wav(
                ctypes.c_void_p(handle),
                path_bytes,
                ctypes.byref(out_text),
                ctypes.byref(out_error),
            )
            try:
                err_msg = ffi.take_string(out_error, strict=False)
                if rc != 0:
                    raise MelstrideError(
                        err_msg or f"melstride_transcribe_wav failed with code {rc}",
                        code=rc,
                    )
                text = ffi.take_string(out_text, strict=True)
            finally:
                if out_error.value:
                    ffi.string_free(out_error)
                    out_error.value = None
                if out_text.value:
                    ffi.string_free(out_text)
                    out_text.value = None

            if text is None:
                raise MelstrideError(
                    "melstride_transcribe_wav succeeded but returned null text",
                    code=0,
                )
            return text

    def close(self) -> None:
        """Close the underlying native session. Safe to call multiple times."""
        with self._lock:
            handle = self._handle
            ffi = self._ffi
            if handle is None or ffi is None:
                return
            self._handle = None
            self._ffi = None
            ffi.close(ctypes.c_void_p(handle))

    def __enter__(self) -> Session:
        with self._lock:
            if self._handle is None:
                raise MelstrideError("Session is closed")
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
