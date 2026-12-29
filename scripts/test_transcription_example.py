"""Keep the README's local-only transcription contract executable."""

import importlib.util
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "transcribe.py"
spec = importlib.util.spec_from_file_location("example", EXAMPLE)
example = importlib.util.module_from_spec(spec)
spec.loader.exec_module(example)

LOCAL = {"id": "whisper:tiny", "local": True, "capability": "transcribe"}


class LocalTranscription(unittest.TestCase):
    def test_reject_before_reading_or_uploading(self):
        for entries in (
            [],
            [dict(LOCAL, local=False)],
            [dict(LOCAL, local="true")],
            [dict(LOCAL, capability="chat")],
            [{"id": LOCAL["id"]}],
            [dict(LOCAL, local=False), dict(LOCAL, id="other")],
        ):
            clip = Mock()
            with self.subTest(entries=entries), patch.object(
                example, "request", return_value={"data": entries}
            ) as request:
                with self.assertRaises(RuntimeError):
                    example.transcribe(clip)
                request.assert_called_once_with("GET", "/v1/models")
                clip.read_bytes.assert_not_called()

    def test_upload_only_after_local_match(self):
        clip = Mock()
        clip.read_bytes.return_value = b"test bytes"
        with patch.object(
            example, "request", side_effect=[{"data": [LOCAL]}, {"text": "test"}]
        ) as request:
            self.assertEqual(example.transcribe(clip), "test")
            self.assertEqual(request.call_count, 2)
            method, url, body, headers = request.call_args.args
            self.assertEqual((method, url), ("POST", "/v1/audio/transcriptions"))
            self.assertIn(b"test bytes", body)
            self.assertIn(b"whisper:tiny", body)
            self.assertIn("multipart/form-data", headers["Content-Type"])
