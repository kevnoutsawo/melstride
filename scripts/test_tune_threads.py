import contextlib
import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import tune_threads


class TuneThreadsTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.paths = [Path(directory.name, name) for name in ("runner", "model", "wav")]
        for path in self.paths:
            path.write_bytes(path.name.encode())

    def run_cli(self, samples, threads, cpus=8):
        """samples maps thread count to (p50_ms, transcript digest)."""
        self.calls = []

        def fake_measure(runner, model, wav, count, runs):
            self.calls.append((count, runs))
            p50, digest = samples[count]
            return {
                "p50_ms": p50,
                "p95_ms": p50 + 1,
                "transcript_sha256": digest,
                "peak_rss_kib": 1024,
            }

        output = io.StringIO()
        with mock.patch.object(tune_threads, "measure", fake_measure), mock.patch.object(
            tune_threads.os, "sched_getaffinity", return_value=set(range(cpus))
        ), contextlib.redirect_stdout(output):
            tune_threads.main([*map(str, self.paths), "--threads", threads, "--runs", "3"])
        return json.loads(output.getvalue())

    def test_picks_lowest_p50_and_reports_identity(self):
        report = self.run_cli({2: (30, "a"), 4: (10, "a"), 6: (20, "a")}, "2,4,6")
        self.assertEqual(report["recommended_threads"], 4)
        self.assertEqual(self.calls, [(2, 3), (4, 3), (6, 3)])
        self.assertEqual(report["runner_sha256"], hashlib.sha256(b"runner").hexdigest())
        self.assertEqual(report["model_sha256"], hashlib.sha256(b"model").hexdigest())
        self.assertTrue(report["cpu"])

    def test_rejects_changed_transcript(self):
        report = self.run_cli({2: (30, "a"), 4: (10, "b"), 6: (20, "a")}, "2,4,6")
        self.assertEqual(report["recommended_threads"], 6)
        self.assertEqual([r["accepted"] for r in report["results"]], [True, False, True])

    def test_tie_prefers_fewer_threads(self):
        report = self.run_cli({6: (10, "a"), 4: (10, "a")}, "6,4")
        self.assertEqual(report["recommended_threads"], 4)

    def test_caps_to_affinity_without_repeat_measurements(self):
        report = self.run_cli({2: (20, "a"), 3: (10, "a")}, "2,4,6", cpus=3)
        self.assertEqual(self.calls, [(2, 3), (3, 3)])
        self.assertEqual(report["recommended_threads"], 3)

    def test_rejects_invalid_threads(self):
        for value in ("0", "2,", "x"):
            with self.subTest(value=value), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    self.run_cli({}, value)


if __name__ == "__main__":
    unittest.main()
