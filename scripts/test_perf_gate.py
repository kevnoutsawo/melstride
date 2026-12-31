import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import perf_gate

BASE = {
    "machine": "t1",
    "model_sha256": "a" * 64,
    "wav_sha256": "b" * 64,
    "threads": 4,
    "runs": 10,
    "p50_ms": 100.0,
    "p95_ms": 200.0,
    "ipc_p50_ms": 0.2,
    "peak_rss_kib": 1000,
    "transcript_sha256": "c" * 64,
}


class PerfGateTest(unittest.TestCase):
    def gate(self, *options, baseline=None, **changes):
        with tempfile.TemporaryDirectory() as directory:
            old, new = Path(directory, "old.json"), Path(directory, "new.json")
            old.write_text(json.dumps(BASE | (baseline or {})), encoding="utf-8")
            new.write_text(json.dumps(BASE | changes), encoding="utf-8")
            sink = io.StringIO()
            with contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
                return perf_gate.main([str(old), str(new), *options])

    def test_passes_at_limits(self):
        self.assertEqual(self.gate(), 0)
        self.assertEqual(
            self.gate(p50_ms=110, p95_ms=220, peak_rss_kib=1100, ipc_p50_ms=1), 0
        )

    def test_workload_mismatch(self):
        for key, value in {
            "machine": "t2",
            "model_sha256": "d" * 64,
            "wav_sha256": "d" * 64,
            "threads": 8,
            "runs": 20,
        }.items():
            with self.subTest(key=key):
                self.assertEqual(self.gate(**{key: value}), 1)

    def test_changed_transcript(self):
        self.assertEqual(self.gate(transcript_sha256="d" * 64), 1)

    def test_regressions_and_threshold(self):
        for key, value in {"p50_ms": 111, "p95_ms": 221, "peak_rss_kib": 1101}.items():
            with self.subTest(key=key):
                self.assertEqual(self.gate(**{key: value}), 1)
                self.assertEqual(self.gate("--max-regression", "12", **{key: value}), 0)

    def test_ipc_limit_is_absolute_and_candidate_only(self):
        self.assertEqual(self.gate(ipc_p50_ms=0.9), 0)
        self.assertEqual(self.gate(ipc_p50_ms=1.01), 1)
        self.assertEqual(self.gate(baseline={"ipc_p50_ms": 2}), 0)

    def test_invalid_reports(self):
        for key, value in (
            ("runs", 9),
            ("threads", True),
            ("machine", ""),
            ("wav_sha256", "bad"),
            ("p50_ms", float("nan")),
            ("p95_ms", float("inf")),
            ("p95_ms", 50),
            ("peak_rss_kib", 0),
            ("ipc_p50_ms", -1),
            ("ipc_p50_ms", None),
        ):
            with self.subTest(key=key, value=value):
                self.assertEqual(self.gate(**{key: value}), 2)
                self.assertEqual(self.gate(baseline={key: value}), 2)

    def test_backend_validation_and_mismatch(self):
        vk = {
            "backend": "vulkan",
            "backend_verified": True,
            "backend_marker": {"hardware_gpu": True},
        }
        self.assertEqual(self.gate(baseline=vk, **vk), 0)
        self.assertEqual(self.gate(baseline={"backend": "cpu"}, **vk), 1)
        self.assertEqual(self.gate(backend="vulkan", backend_verified=False), 2)
        self.assertEqual(
            self.gate(backend="vulkan", backend_verified=True, backend_marker={"hardware_gpu": False}),
            2,
        )
        self.assertEqual(self.gate(backend="metal"), 2)


if __name__ == "__main__":
    unittest.main()
