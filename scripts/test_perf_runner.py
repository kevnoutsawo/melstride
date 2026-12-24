"""Exercise benchmark framing, privacy and cleanup without downloading weights."""
import hashlib
import json
import sys
import tempfile
import unittest
import wave
from pathlib import Path

import perf_runner

FAKE = r"""
import json, struct, sys, time

def send(**fields):
    data = json.dumps(fields).encode()
    sys.stdout.buffer.write(struct.pack('<IB', len(data), 1) + data)
    sys.stdout.buffer.flush()

def read(kind):
    header = sys.stdin.buffer.read(5)
    if not header:
        sys.exit(0)
    size, actual = struct.unpack('<IB', header)
    assert actual == kind
    return sys.stdin.buffer.read(size)

mode = open(sys.argv[2]).read()
if mode == 'hang':
    time.sleep(15)
send(ready=True, protocol=2 if mode == 'bad' else 1)
while True:
    req = json.loads(read(1))
    assert read(2) == struct.pack('<ff', -1.0, 0.5)
    text = 'private text' if mode != 'drift' else str(req['id'])
    send(ok=True, id=req['id'], text=text, timings=dict(run_ms=0.0))
"""


@unittest.skipUnless(sys.platform == 'linux', 'uses Linux VmHWM')
class RunnerTest(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        d = Path(root.name)
        self.runner = d / 'runner'
        self.runner.write_text('#!' + sys.executable + '\n' + FAKE)
        self.runner.chmod(0o700)
        self.model = d / 'mode'
        self.wav = d / 'clip.wav'
        with wave.open(str(self.wav), 'wb') as writer:
            writer.setparams((1, 2, 16000, 2, 'NONE', 'uncompressed'))
            writer.writeframes(b'\x00\x80\x00\x40')

    def run_mode(self, mode, timeout=5):
        self.model.write_text(mode)
        return perf_runner.measure(self.runner, self.model, self.wav, 2, 3, timeout)

    def test_protocol_and_privacy(self):
        report = self.run_mode('ok')
        self.assertGreater(report['peak_rss_kib'], 0)
        self.assertGreaterEqual(report['p95_ms'], report['p50_ms'])
        self.assertNotIn('private text', json.dumps(report))
        self.assertEqual(report['transcript_sha256'], hashlib.sha256(b'private text').hexdigest())

    def test_bad_handshake(self):
        with self.assertRaisesRegex(RuntimeError, 'handshake'):
            self.run_mode('bad')

    def test_inconsistent_transcripts(self):
        with self.assertRaisesRegex(RuntimeError, 'transcript changed'):
            self.run_mode('drift')

    def test_timeout(self):
        with self.assertRaises(TimeoutError):
            self.run_mode('hang', timeout=0.2)
