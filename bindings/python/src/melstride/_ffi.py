"""Low-level ctypes bindings for the Melstride C ABI (melstride_ffi)."""

from __future__ import annotations

import ctypes
import ctypes.util
import os
import sys
import threading

ABI_VERSION = 1
ENV_LIBRARY_PATH = "MELSTRIDE_FFI_LIBRARY"


class MelstrideError(RuntimeError):
    """Error raised by the Melstride Python binding or underlying C library."""

    def __init__(self, message: str, *, code: int | None = None) -> None:
        super().__init__(message)
        self.code = code


class _FFIBinding:
    """Validated ctypes wrapper around a loaded melstride_ffi shared library."""

    def __init__(self, path: str, lib: ctypes.CDLL) -> None:
        self.path = path
        self._lib = lib

        try:
            self.abi_version = lib.melstride_abi_version
            self.abi_version.argtypes = []
            self.abi_version.restype = ctypes.c_uint32

            self.open = lib.melstride_open
            self.open.argtypes = [
                ctypes.c_char_p,
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.POINTER(ctypes.c_void_p),
            ]
            self.open.restype = ctypes.c_int32

            self.transcribe_wav = lib.melstride_transcribe_wav
            self.transcribe_wav.argtypes = [
                ctypes.c_void_p,
                ctypes.c_char_p,
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.POINTER(ctypes.c_void_p),
            ]
            self.transcribe_wav.restype = ctypes.c_int32

            self.close = lib.melstride_close
            self.close.argtypes = [ctypes.c_void_p]
            self.close.restype = None

            self.string_free = lib.melstride_string_free
            self.string_free.argtypes = [ctypes.c_void_p]
            self.string_free.restype = None
        except AttributeError as exc:
            raise MelstrideError(
                f"Library {path!r} is missing a required melstride_ffi symbol: {exc}"
            ) from exc

        version = int(self.abi_version())
        if version != ABI_VERSION:
            raise MelstrideError(
                f"Unsupported melstride_ffi ABI version {version} in {path!r}; "
                f"expected {ABI_VERSION}"
            )

    def take_string(self, ptr: ctypes.c_void_p, *, strict: bool = True) -> str | None:
        """Decode a heap-allocated UTF-8 C string and free it via melstride_string_free."""
        addr = ptr.value
        if not addr:
            return None
        ptr.value = None
        try:
            raw = ctypes.string_at(addr)
            return raw.decode("utf-8", errors="strict" if strict else "replace")
        finally:
            self.string_free(ctypes.c_void_p(addr))


_CACHE_LOCK = threading.Lock()
_BINDING_CACHE: dict[str, _FFIBinding] = {}


def _default_library_name() -> str:
    if sys.platform == "darwin":
        return "libmelstride_ffi.dylib"
    if sys.platform == "win32":
        return "melstride_ffi.dll"
    return "libmelstride_ffi.so"


def _resolve_library_path(library_path: str | os.PathLike[str] | None) -> str:
    if library_path is not None:
        raw_path = os.fspath(library_path)
        if not isinstance(raw_path, str):
            raise TypeError(
                f"library_path must be str or PathLike[str], got {type(raw_path).__name__}"
            )
        if "\x00" in raw_path:
            raise ValueError("library_path must not contain NUL bytes")
        if not os.path.isabs(raw_path):
            raise ValueError(f"library_path must be an absolute path, got {raw_path!r}")
        return raw_path

    env_path = os.environ.get(ENV_LIBRARY_PATH)
    if env_path is not None:
        if "\x00" in env_path:
            raise ValueError(f"{ENV_LIBRARY_PATH} must not contain NUL bytes")
        if not os.path.isabs(env_path):
            raise ValueError(
                f"{ENV_LIBRARY_PATH} must be an absolute path, got {env_path!r}"
            )
        return env_path

    found = ctypes.util.find_library("melstride_ffi")
    if found:
        return found
    return _default_library_name()


def load_library(library_path: str | os.PathLike[str] | None = None) -> _FFIBinding:
    """Load and validate melstride_ffi, caching bindings by resolved library path."""
    resolved = _resolve_library_path(library_path)
    with _CACHE_LOCK:
        cached = _BINDING_CACHE.get(resolved)
        if cached is not None:
            return cached

        try:
            lib = ctypes.CDLL(resolved)
        except OSError as exc:
            raise MelstrideError(
                f"Failed to load melstride_ffi library {resolved!r} "
                f"(set {ENV_LIBRARY_PATH} to its absolute path): {exc}"
            ) from exc

        binding = _FFIBinding(resolved, lib)
        _BINDING_CACHE[resolved] = binding
        return binding
