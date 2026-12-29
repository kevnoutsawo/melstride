"""Unit tests for the Melstride Python ctypes binding."""

from __future__ import annotations

import ctypes
import gc
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest import mock

_SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from melstride import ABI_VERSION, ENV_LIBRARY_PATH, MelstrideError, Session  # noqa: E402
from melstride import _ffi  # noqa: E402


_FAKE_C_SOURCE = r"""
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

typedef struct MelstrideSession {
    char *model;
    atomic_int in_use;
    atomic_int closed;
} MelstrideSession;

static atomic_int g_active_sessions = 0;
static atomic_int g_active_strings = 0;
static atomic_int g_close_calls = 0;
static atomic_int g_concurrent_violations = 0;

static char *alloc_str(const char *s) {
    size_t len = strlen(s);
    char *copy = (char *)malloc(len + 1);
    if (!copy) return NULL;
    memcpy(copy, s, len + 1);
    atomic_fetch_add(&g_active_strings, 1);
    return copy;
}

static char *alloc_raw(const unsigned char *buf, size_t len) {
    char *copy = (char *)malloc(len + 1);
    if (!copy) return NULL;
    memcpy(copy, buf, len);
    copy[len] = '\0';
    atomic_fetch_add(&g_active_strings, 1);
    return copy;
}

uint32_t melstride_abi_version(void) {
    return (uint32_t)TEST_ABI_VERSION;
}

int32_t melstride_open(const char *model, MelstrideSession **out, char **error) {
    if (out) *out = NULL;
    if (error) *error = NULL;
    if (!model || !out || !error) {
        if (error) *error = alloc_str("null argument");
        return 1;
    }
    if (strcmp(model, "bad-model") == 0) {
        *error = alloc_str("unknown model: bad-model");
        return 2;
    }
    if (strcmp(model, "null-session-bug") == 0) {
        return 0;
    }
    MelstrideSession *s = (MelstrideSession *)calloc(1, sizeof(MelstrideSession));
    if (!s) {
        *error = alloc_str("out of memory");
        return 3;
    }
    size_t mlen = strlen(model);
    s->model = (char *)malloc(mlen + 1);
    if (!s->model) {
        free(s);
        *error = alloc_str("out of memory");
        return 3;
    }
    memcpy(s->model, model, mlen + 1);
    atomic_init(&s->in_use, 0);
    atomic_init(&s->closed, 0);
    atomic_fetch_add(&g_active_sessions, 1);
    *out = s;
    return 0;
}

int32_t melstride_transcribe_wav(
    MelstrideSession *session,
    const char *path,
    char **text,
    char **error
) {
    if (text) *text = NULL;
    if (error) *error = NULL;
    if (!session || !path || !text || !error) {
        if (error) *error = alloc_str("null argument");
        return 1;
    }
    if (atomic_load(&session->closed) != 0) {
        atomic_fetch_add(&g_concurrent_violations, 1);
        *error = alloc_str("use after close");
        return 9;
    }
    if (atomic_fetch_add(&session->in_use, 1) != 0) {
        atomic_fetch_add(&g_concurrent_violations, 1);
    }

    int32_t rc = 0;
    if (strcmp(path, "slow.wav") == 0) {
        usleep(5000);
        *text = alloc_str("slow ok");
    } else if (strcmp(path, "fail.wav") == 0) {
        *error = alloc_str("failed to decode wav");
        rc = 4;
    } else if (strcmp(path, "utf8.wav") == 0) {
        *text = alloc_str("h\xc3\xa9llo \xe4\xb8\x96\xe7\x95\x8c");
    } else if (strcmp(path, "invalid-utf8.wav") == 0) {
        const unsigned char bad[] = {0xff, 0xfe};
        *text = alloc_raw(bad, sizeof(bad));
    } else {
        char buf[512];
        snprintf(buf, sizeof(buf), "[%s] %s", session->model, path);
        *text = alloc_str(buf);
    }

    atomic_fetch_sub(&session->in_use, 1);
    return rc;
}

void melstride_close(MelstrideSession *session) {
    if (!session) return;
    if (atomic_exchange(&session->closed, 1) != 0) {
        atomic_fetch_add(&g_concurrent_violations, 1);
        return;
    }
    if (atomic_load(&session->in_use) != 0) {
        atomic_fetch_add(&g_concurrent_violations, 1);
    }
    atomic_fetch_add(&g_close_calls, 1);
    atomic_fetch_sub(&g_active_sessions, 1);
    free(session->model);
    free(session);
}

void melstride_string_free(char *s) {
    if (!s) return;
    atomic_fetch_sub(&g_active_strings, 1);
    free(s);
}

/* Test-only inspection helpers */
int32_t test_active_sessions(void) { return atomic_load(&g_active_sessions); }
int32_t test_active_strings(void) { return atomic_load(&g_active_strings); }
int32_t test_close_calls(void) { return atomic_load(&g_close_calls); }
int32_t test_concurrent_violations(void) { return atomic_load(&g_concurrent_violations); }
void test_reset_counters(void) {
    atomic_store(&g_active_sessions, 0);
    atomic_store(&g_active_strings, 0);
    atomic_store(&g_close_calls, 0);
    atomic_store(&g_concurrent_violations, 0);
}
"""


def _compile_fake_lib(out_dir: Path, name: str, abi_version: int) -> Path:
    compiler = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
    if not compiler:
        raise unittest.SkipTest("No C compiler available to build fake melstride_ffi")

    src_path = out_dir / f"{name}.c"
    src_path.write_text(_FAKE_C_SOURCE, encoding="utf-8")

    ext = ".dylib" if sys.platform == "darwin" else ".so"
    lib_path = out_dir / f"lib{name}{ext}"
    cmd = [
        compiler,
        "-shared",
        "-fPIC",
        "-O2",
        f"-DTEST_ABI_VERSION={abi_version}",
        str(src_path),
        "-o",
        str(lib_path),
    ]
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    return lib_path


class SessionTests(unittest.TestCase):
    _tmpdir: tempfile.TemporaryDirectory[str]
    _lib_path: Path
    _bad_abi_path: Path
    _raw_lib: ctypes.CDLL

    @classmethod
    def setUpClass(cls) -> None:
        cls._tmpdir = tempfile.TemporaryDirectory(prefix="melstride-py-test-")
        tmp = Path(cls._tmpdir.name)
        cls._lib_path = _compile_fake_lib(tmp, "melstride_ffi", ABI_VERSION)
        cls._bad_abi_path = _compile_fake_lib(tmp, "melstride_ffi_bad_abi", 2)

        cls._raw_lib = ctypes.CDLL(str(cls._lib_path))
        cls._raw_lib.test_active_sessions.restype = ctypes.c_int32
        cls._raw_lib.test_active_strings.restype = ctypes.c_int32
        cls._raw_lib.test_close_calls.restype = ctypes.c_int32
        cls._raw_lib.test_concurrent_violations.restype = ctypes.c_int32
        cls._raw_lib.test_reset_counters.restype = None

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmpdir.cleanup()

    def setUp(self) -> None:
        self._raw_lib.test_reset_counters()
        with _ffi._CACHE_LOCK:
            _ffi._BINDING_CACHE.clear()

    def assertNoLeaksOrRaces(self) -> None:
        self.assertEqual(self._raw_lib.test_active_sessions(), 0, "session leak")
        self.assertEqual(self._raw_lib.test_active_strings(), 0, "string leak")
        self.assertEqual(
            self._raw_lib.test_concurrent_violations(), 0, "concurrency violation"
        )

    def test_context_manager_reusable_and_env_var(self) -> None:
        with mock.patch.dict(os.environ, {ENV_LIBRARY_PATH: str(self._lib_path)}):
            with Session("whisper:tiny") as session:
                self.assertFalse(session.closed)
                self.assertEqual(session.transcribe_wav("a.wav"), "[whisper:tiny] a.wav")
                self.assertEqual(
                    session.transcribe_wav(Path("b.wav")), "[whisper:tiny] b.wav"
                )
                self.assertEqual(session.transcribe_wav("utf8.wav"), "héllo 世界")
            self.assertTrue(session.closed)
            session.close()  # idempotent

        self.assertEqual(self._raw_lib.test_close_calls(), 1)
        self.assertNoLeaksOrRaces()

    def test_use_after_close_raises(self) -> None:
        session = Session("whisper:tiny", library_path=self._lib_path)
        session.close()
        session.close()
        self.assertTrue(session.closed)
        with self.assertRaises(MelstrideError):
            session.transcribe_wav("a.wav")
        with self.assertRaises(MelstrideError):
            with session:
                pass
        self.assertEqual(self._raw_lib.test_close_calls(), 1)
        self.assertNoLeaksOrRaces()

    def test_open_and_transcribe_errors_free_strings(self) -> None:
        with self.assertRaises(MelstrideError) as open_ctx:
            Session("bad-model", library_path=self._lib_path)
        self.assertEqual(open_ctx.exception.code, 2)
        self.assertIn("unknown model: bad-model", str(open_ctx.exception))

        with self.assertRaises(MelstrideError):
            Session("null-session-bug", library_path=self._lib_path)

        with Session("whisper:tiny", library_path=self._lib_path) as session:
            with self.assertRaises(MelstrideError) as tr_ctx:
                session.transcribe_wav("fail.wav")
            self.assertEqual(tr_ctx.exception.code, 4)
            self.assertIn("failed to decode wav", str(tr_ctx.exception))

            # Session remains usable after an error.
            self.assertEqual(session.transcribe_wav("ok.wav"), "[whisper:tiny] ok.wav")

        self.assertNoLeaksOrRaces()

    def test_invalid_utf8_from_c_still_frees_string(self) -> None:
        with Session("whisper:tiny", library_path=self._lib_path) as session:
            with self.assertRaises(UnicodeDecodeError):
                session.transcribe_wav("invalid-utf8.wav")
        self.assertNoLeaksOrRaces()

    def test_input_validation_rejects_nul_and_bad_types(self) -> None:
        with self.assertRaises(ValueError):
            Session("whisper\x00tiny", library_path=self._lib_path)
        with self.assertRaises(TypeError):
            Session(b"whisper:tiny", library_path=self._lib_path)  # type: ignore[arg-type]

        with Session("whisper:tiny", library_path=self._lib_path) as session:
            with self.assertRaises(ValueError):
                session.transcribe_wav("bad\x00.wav")
            with self.assertRaises(TypeError):
                session.transcribe_wav(b"bad.wav")  # type: ignore[arg-type]
            with self.assertRaises(ValueError):
                session.transcribe_wav("lone-\ud800-surrogate.wav")

        self.assertNoLeaksOrRaces()

    def test_library_path_validation_and_abi_mismatch(self) -> None:
        with mock.patch.dict(os.environ, {ENV_LIBRARY_PATH: "relative/libmelstride_ffi.so"}):
            with self.assertRaises(ValueError):
                Session("whisper:tiny")

        with self.assertRaises(ValueError):
            Session("whisper:tiny", library_path="relative.so")

        with self.assertRaises(MelstrideError):
            Session("whisper:tiny", library_path="/nonexistent/libmelstride_ffi.so")

        with self.assertRaises(MelstrideError) as abi_ctx:
            Session("whisper:tiny", library_path=self._bad_abi_path)
        self.assertIn("ABI version 2", str(abi_ctx.exception))

        self.assertNoLeaksOrRaces()

    def test_gc_cleanup_closes_session(self) -> None:
        session = Session("whisper:tiny", library_path=self._lib_path)
        self.assertEqual(self._raw_lib.test_active_sessions(), 1)
        del session
        gc.collect()
        self.assertEqual(self._raw_lib.test_close_calls(), 1)
        self.assertNoLeaksOrRaces()

    def test_thread_safety_concurrent_transcribe_and_close(self) -> None:
        session = Session("whisper:tiny", library_path=self._lib_path)
        barrier = threading.Barrier(6)
        results: list[str] = []
        closed_errors: list[MelstrideError] = []
        unexpected: list[BaseException] = []
        res_lock = threading.Lock()

        def worker(idx: int) -> None:
            try:
                barrier.wait(timeout=5)
                for _ in range(5):
                    try:
                        out = session.transcribe_wav("slow.wav")
                        with res_lock:
                            results.append(out)
                    except MelstrideError as exc:
                        if "closed" in str(exc).lower():
                            with res_lock:
                                closed_errors.append(exc)
                        else:
                            raise
            except BaseException as exc:  # pragma: no cover
                with res_lock:
                    unexpected.append(exc)

        def closer() -> None:
            try:
                barrier.wait(timeout=5)
                session.close()
                session.close()
            except BaseException as exc:  # pragma: no cover
                with res_lock:
                    unexpected.append(exc)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
        threads.extend(threading.Thread(target=closer) for _ in range(2))
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10)
            self.assertFalse(t.is_alive(), "worker thread hung")

        self.assertEqual(unexpected, [])
        self.assertTrue(session.closed)
        self.assertEqual(self._raw_lib.test_close_calls(), 1)
        self.assertGreater(len(results) + len(closed_errors), 0)
        self.assertNoLeaksOrRaces()

    def test_runnable_example(self) -> None:
        example = Path(__file__).resolve().parent.parent / "examples" / "transcribe_wav.py"
        env = os.environ.copy()
        env[ENV_LIBRARY_PATH] = str(self._lib_path)
        proc = subprocess.run(
            [sys.executable, str(example), "whisper:tiny", "clip1.wav", "clip2.wav"],
            env=env,
            check=True,
            capture_output=True,
            text=True,
        )
        self.assertEqual(
            proc.stdout.splitlines(),
            [
                "clip1.wav: [whisper:tiny] clip1.wav",
                "clip2.wav: [whisper:tiny] clip2.wav",
            ],
        )


if __name__ == "__main__":
    unittest.main()
