"""Exercise benchmark framing, privacy, Vulkan verification, comparison and failure modes."""
import contextlib
import hashlib
import io
import json
import os
import sys
import tempfile
import unittest
import wave
from pathlib import Path
from unittest import mock

import perf_runner

FAKE = r"""
import json, os, struct, sys, time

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

def emit_marker(obj):
    sys.stderr.write('runner: backend_selected ' + json.dumps(obj) + '\n')
    sys.stderr.flush()

mode = open(sys.argv[2]).read().strip()
vk_env = os.environ.get('MELSTRIDE_VULKAN_DEVICE')

if mode == 'hang':
    time.sleep(15)

if mode == 'startup_err':
    send(ready=False, error='vulkan backend requested, but no Vulkan device is available')
    sys.exit(1)

if mode == 'bad':
    send(ready=True, protocol=2)
elif mode == 'ok':
    send(ready=True, protocol=1)
elif mode == 'drift':
    send(ready=True, protocol=1)
elif mode == 'dual_ok':
    sys.stderr.write('debug log: private text must never leak\n')
    if vk_env is not None:
        dev_idx = int(vk_env)
        emit_marker({
            'backend': 'vulkan',
            'device_index': dev_idx,
            'device_name': f'Vulkan{dev_idx}',
            'device': 'Intel(R) Iris(R) Xe Graphics (ADL GT2)',
            'device_type': 'igpu',
            'hardware_gpu': True,
            'vram_mb': 812,
        })
        send(ready=True, protocol=1, backend='vulkan',
             device='Intel(R) Iris(R) Xe Graphics (ADL GT2)',
             load_ms=120.5, warmup_ms=45.0, rss_mb=320, vram_mb=812)
    else:
        emit_marker({
            'backend': 'cpu',
            'device_index': None,
            'device_name': 'CPU',
            'device': 'CPU',
            'device_type': 'cpu',
            'hardware_gpu': False,
            'vram_mb': 0,
        })
        send(ready=True, protocol=1, backend='cpu', device='CPU',
             load_ms=40.0, warmup_ms=15.0, rss_mb=210, vram_mb=0)
elif mode == 'vk_fallback_cpu':
    emit_marker({
        'backend': 'cpu',
        'device_index': None,
        'device_name': 'CPU',
        'device': 'CPU',
        'device_type': 'cpu',
        'hardware_gpu': False,
        'vram_mb': 0,
    })
    send(ready=True, protocol=1, backend='cpu', device='CPU', vram_mb=0)
elif mode == 'vk_missing_marker':
    send(ready=True, protocol=1, backend='vulkan',
         device='Intel(R) Iris(R) Xe Graphics (ADL GT2)', vram_mb=512)
elif mode == 'vk_marker_cpu_lie':
    emit_marker({
        'backend': 'cpu',
        'device_index': None,
        'device_name': 'CPU',
        'device': 'CPU',
        'device_type': 'cpu',
        'hardware_gpu': False,
        'vram_mb': 0,
    })
    send(ready=True, protocol=1, backend='vulkan',
         device='Intel(R) Iris(R) Xe Graphics (ADL GT2)', vram_mb=0)
elif mode == 'vk_software_llvmpipe':
    emit_marker({
        'backend': 'vulkan',
        'device_index': 0,
        'device_name': 'Vulkan0',
        'device': 'llvmpipe (LLVM 18.1.3, 256 bits)',
        'device_type': 'gpu',
        'hardware_gpu': True,
        'vram_mb': 100,
    })
    send(ready=True, protocol=1, backend='vulkan',
         device='llvmpipe (LLVM 18.1.3, 256 bits)', vram_mb=100)
elif mode == 'vk_not_hardware_gpu':
    emit_marker({
        'backend': 'vulkan',
        'device_index': 0,
        'device_name': 'Vulkan0',
        'device': 'Intel(R) Iris(R) Xe Graphics (ADL GT2)',
        'device_type': 'igpu',
        'hardware_gpu': False,
        'vram_mb': 100,
    })
    send(ready=True, protocol=1, backend='vulkan',
         device='Intel(R) Iris(R) Xe Graphics (ADL GT2)', vram_mb=100)
elif mode == 'vk_wrong_device_index':
    emit_marker({
        'backend': 'vulkan',
        'device_index': 1,
        'device_name': 'Vulkan1',
        'device': 'Intel(R) Iris(R) Xe Graphics (ADL GT2)',
        'device_type': 'igpu',
        'hardware_gpu': True,
        'vram_mb': 512,
    })
    send(ready=True, protocol=1, backend='vulkan',
         device='Intel(R) Iris(R) Xe Graphics (ADL GT2)', vram_mb=512)
elif mode == 'vk_wrong_device_name':
    emit_marker({
        'backend': 'vulkan',
        'device_index': 0,
        'device_name': 'Vulkan1',
        'device': 'Intel(R) Iris(R) Xe Graphics (ADL GT2)',
        'device_type': 'igpu',
        'hardware_gpu': True,
        'vram_mb': 512,
    })
    send(ready=True, protocol=1, backend='vulkan',
         device='Intel(R) Iris(R) Xe Graphics (ADL GT2)', vram_mb=512)
elif mode == 'vk_virtual_virtio':
    emit_marker({
        'backend': 'vulkan',
        'device_index': 0,
        'device_name': 'Vulkan0',
        'device': 'virtio-gpu Venus',
        'device_type': 'gpu',
        'hardware_gpu': True,
        'vram_mb': 512,
    })
    send(ready=True, protocol=1, backend='vulkan',
         device='virtio-gpu Venus', vram_mb=512)
elif mode == 'vk_fake_device_type':
    emit_marker({
        'backend': 'vulkan',
        'device_index': 0,
        'device_name': 'Vulkan0',
        'device': 'Fake Device',
        'device_type': 'fake',
        'hardware_gpu': True,
        'vram_mb': 0,
    })
    send(ready=True, protocol=1, backend='vulkan', device='Fake Device', vram_mb=0)
elif mode == 'vk_bad_marker_json':
    sys.stderr.write('runner: backend_selected {not-json\n')
    sys.stderr.flush()
    send(ready=True, protocol=1, backend='vulkan', device='GPU', vram_mb=10)
elif mode == 'vk_duplicate_markers':
    m = {
        'backend': 'vulkan',
        'device_index': 0,
        'device_name': 'Vulkan0',
        'device': 'Intel(R) Iris(R) Xe Graphics (ADL GT2)',
        'device_type': 'igpu',
        'hardware_gpu': True,
        'vram_mb': 812,
    }
    emit_marker(m)
    emit_marker(m)
    send(ready=True, protocol=1, backend='vulkan',
         device='Intel(R) Iris(R) Xe Graphics (ADL GT2)', vram_mb=812)
elif mode == 'vk_device_mismatch':
    emit_marker({
        'backend': 'vulkan',
        'device_index': 0,
        'device_name': 'Vulkan0',
        'device': 'GPU A',
        'device_type': 'gpu',
        'hardware_gpu': True,
        'vram_mb': 500,
    })
    send(ready=True, protocol=1, backend='vulkan', device='GPU B', vram_mb=500)
elif mode == 'vk_vram_mismatch':
    emit_marker({
        'backend': 'vulkan',
        'device_index': 0,
        'device_name': 'Vulkan0',
        'device': 'GPU A',
        'device_type': 'gpu',
        'hardware_gpu': True,
        'vram_mb': 500,
    })
    send(ready=True, protocol=1, backend='vulkan', device='GPU A', vram_mb=600)
elif mode == 'cpu_leaks_vulkan':
    emit_marker({
        'backend': 'vulkan',
        'device_index': 0,
        'device_name': 'Vulkan0',
        'device': 'GPU A',
        'device_type': 'gpu',
        'hardware_gpu': True,
        'vram_mb': 500,
    })
    send(ready=True, protocol=1, backend='vulkan', device='GPU A', vram_mb=500)
elif mode in ('dual_transcript_diff', 'dual_punct_diff'):
    if vk_env is not None:
        emit_marker({
            'backend': 'vulkan',
            'device_index': int(vk_env),
            'device_name': f'Vulkan{vk_env}',
            'device': 'NVIDIA GeForce RTX 4060',
            'device_type': 'gpu',
            'hardware_gpu': True,
            'vram_mb': 640,
        })
        send(ready=True, protocol=1, backend='vulkan',
             device='NVIDIA GeForce RTX 4060', load_ms=90.0, warmup_ms=30.0,
             rss_mb=300, vram_mb=640)
    else:
        emit_marker({
            'backend': 'cpu',
            'device_index': None,
            'device_name': 'CPU',
            'device': 'CPU',
            'device_type': 'cpu',
            'hardware_gpu': False,
            'vram_mb': 0,
        })
        send(ready=True, protocol=1, backend='cpu', device='CPU',
             load_ms=50.0, warmup_ms=10.0, rss_mb=200, vram_mb=0)
elif mode == 'stderr_flood_vulkan':
    for i in range(4000):
        sys.stderr.write(f'ggml_vulkan: compiling shader {i:04d} private text\n')
    emit_marker({
        'backend': 'vulkan',
        'device_index': 0,
        'device_name': 'Vulkan0',
        'device': 'AMD Radeon RX 7800 XT',
        'device_type': 'gpu',
        'hardware_gpu': True,
        'vram_mb': 900,
    })
    send(ready=True, protocol=1, backend='vulkan',
         device='AMD Radeon RX 7800 XT', vram_mb=900)
else:
    raise RuntimeError(f'unknown fake mode {mode}')

while True:
    req = json.loads(read(1))
    assert read(2) == struct.pack('<ff', -1.0, 0.5)
    if mode == 'drift':
        text = str(req['id'])
    elif mode == 'dual_transcript_diff' and vk_env is not None:
        text = 'different vulkan transcript'
    elif mode == 'dual_punct_diff' and vk_env is not None:
        text = 'Private, text!'
    else:
        text = 'private text'
    run_ms = 2.0 if vk_env is not None else 5.0
    send(ok=True, id=req['id'], text=text, timings=dict(run_ms=run_ms))
"""


@unittest.skipUnless(sys.platform == 'linux', 'uses Linux VmHWM')
class RunnerTest(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        d = Path(root.name)
        self.dir = d
        self.runner = d / 'runner'
        self.runner.write_text('#!' + sys.executable + '\n' + FAKE)
        self.runner.chmod(0o700)
        self.model = d / 'mode'
        self.wav = d / 'clip.wav'
        with wave.open(str(self.wav), 'wb') as writer:
            writer.setparams((1, 2, 16000, 2, 'NONE', 'uncompressed'))
            writer.writeframes(b'\x00\x80\x00\x40')

    def run_mode(self, mode, timeout=5, **kwargs):
        self.model.write_text(mode)
        return perf_runner.measure(self.runner, self.model, self.wav, 2, 3, timeout, **kwargs)

    def run_cli(self, *argv):
        stdout, stderr = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            code = perf_runner.main(list(argv))
        return code, stdout.getvalue(), stderr.getvalue()

    def test_protocol_and_privacy(self):
        report = self.run_mode('ok')
        self.assertEqual(report['backend'], 'cpu')
        self.assertFalse(report['backend_verified'])
        self.assertGreater(report['peak_rss_kib'], 0)
        self.assertGreaterEqual(report['p95_ms'], report['p50_ms'])
        self.assertAlmostEqual(report['audio_duration_s'], 2 / 16000)
        self.assertGreater(report['rtf_p50'], 0)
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

    def test_cpu_default_clears_inherited_vulkan_env(self):
        with mock.patch.dict(os.environ, {'MELSTRIDE_VULKAN_DEVICE': '0'}):
            report = self.run_mode('dual_ok')
        self.assertEqual(report['backend'], 'cpu')
        self.assertTrue(report['backend_verified'])
        self.assertIsNone(report['vulkan_device'])
        self.assertEqual(report['vram_mb'], 0)
        self.assertNotIn('private text', json.dumps(report))

    def test_vulkan_verified_success_and_stderr_flood_privacy(self):
        report = self.run_mode('dual_ok', backend='vulkan', vulkan_device=0)
        self.assertEqual(report['backend'], 'vulkan')
        self.assertEqual(report['vulkan_device'], 0)
        self.assertTrue(report['backend_verified'])
        self.assertEqual(report['device'], 'Intel(R) Iris(R) Xe Graphics (ADL GT2)')
        self.assertEqual(report['vram_mb'], 812)
        self.assertEqual(report['ready_load_ms'], 120.5)
        self.assertEqual(report['ready_warmup_ms'], 45.0)
        self.assertEqual(report['ready_rss_mb'], 320)
        self.assertNotIn('private text', json.dumps(report))

        flood = self.run_mode('stderr_flood_vulkan', backend='vulkan', vulkan_device=0)
        self.assertTrue(flood['backend_verified'])
        self.assertEqual(flood['device'], 'AMD Radeon RX 7800 XT')
        self.assertNotIn('private text', json.dumps(flood))

    def test_vulkan_rejects_fallbacks_and_invalid_markers(self):
        cases = [
            ('startup_err', 'startup failed'),
            ('vk_fallback_cpu', 'vulkan fallback detected'),
            ('vk_missing_marker', 'missing verified Vulkan stderr marker'),
            ('vk_marker_cpu_lie', 'vulkan fallback detected'),
            ('vk_software_llvmpipe', 'software/virtual renderer rejected'),
            ('vk_not_hardware_gpu', 'hardware_gpu=False'),
            ('vk_wrong_device_index', 'device_index mismatch'),
            ('vk_wrong_device_name', 'device_name mismatch'),
            ('vk_virtual_virtio', 'software/virtual renderer rejected'),
            ('vk_fake_device_type', 'non-GPU device_type'),
            ('vk_bad_marker_json', 'invalid backend stderr marker JSON'),
            ('vk_duplicate_markers', 'multiple backend markers'),
            ('vk_device_mismatch', 'device mismatch'),
            ('vk_vram_mismatch', 'vram_mb mismatch'),
        ]
        for mode, pattern in cases:
            with self.subTest(mode=mode):
                with self.assertRaisesRegex(RuntimeError, pattern):
                    self.run_mode(mode, backend='vulkan', vulkan_device=0)

    def test_cpu_rejects_unexpected_vulkan_or_missing_required_marker(self):
        with self.assertRaisesRegex(RuntimeError, 'expected cpu backend'):
            self.run_mode('cpu_leaks_vulkan', backend='cpu')
        with self.assertRaisesRegex(RuntimeError, 'missing verified CPU stderr marker'):
            self.run_mode('ok', backend='cpu', require_marker=True)

    def test_compare_vulkan_cli_success_and_fields(self):
        self.model.write_text('dual_ok')
        code, out, err = self.run_cli(
            '--compare-vulkan', str(self.runner), str(self.model), str(self.wav),
            '--threads', '2', '--runs', '3', '--vulkan-device', '0',
        )
        self.assertEqual(code, 0, err)
        self.assertEqual(err, '')
        self.assertNotIn('private text', out)
        report = json.loads(out)
        self.assertTrue(report['hashes']['model_match'])
        self.assertTrue(report['hashes']['wav_match'])
        self.assertTrue(report['hashes']['same_runner_binary'])
        self.assertEqual(report['cpu']['backend'], 'cpu')
        self.assertEqual(report['vulkan']['backend'], 'vulkan')
        self.assertTrue(report['vulkan']['backend_verified'])
        comp = report['comparison']
        for key in ('cold_ms', 'ready_ms', 'ready_load_ms', 'ready_warmup_ms', 'p50_ms', 'p95_ms'):
            self.assertIsNotNone(comp[key]['speedup'])
        self.assertIn('cpu_realtime', comp['rtf_p50'])
        self.assertIn('vulkan_realtime', comp['rtf_p95'])
        self.assertEqual(comp['memory']['cpu_vram_mb'], 0)
        self.assertEqual(comp['memory']['vulkan_vram_mb'], 812)
        self.assertGreater(comp['memory']['cpu_peak_rss_kib'], 0)
        self.assertGreater(comp['memory']['vulkan_peak_rss_kib'], 0)
        self.assertTrue(comp['transcript']['exact_match'])
        self.assertTrue(comp['transcript']['normalized_match'])

    def test_compare_vulkan_separate_runners_and_reverse_order(self):
        self.model.write_text('dual_ok')
        vk_runner = self.dir / 'vk_runner'
        vk_runner.write_text(self.runner.read_text() + '\n# separate binary\n')
        vk_runner.chmod(0o700)
        code, out, err = self.run_cli(
            '--compare-vulkan', str(self.runner), str(self.model), str(self.wav),
            '--vulkan-runner', str(vk_runner), '--order', 'vulkan-first',
            '--threads', '2', '--runs', '3',
        )
        self.assertEqual(code, 0, err)
        report = json.loads(out)
        self.assertEqual(report['order'], 'vulkan-first')
        self.assertFalse(report['hashes']['same_runner_binary'])
        self.assertNotEqual(
            report['hashes']['cpu_runner_sha256'], report['hashes']['vulkan_runner_sha256']
        )

    def test_compare_vulkan_transcript_mismatch_fails_unless_allowed(self):
        self.model.write_text('dual_transcript_diff')
        code, out, err = self.run_cli(
            '--compare-vulkan', str(self.runner), str(self.model), str(self.wav),
            '--threads', '2', '--runs', '3',
        )
        self.assertEqual(code, 1)
        self.assertIn('transcript_sha256 mismatch', err)
        report = json.loads(out)
        self.assertFalse(report['comparison']['transcript']['exact_match'])
        self.assertFalse(report['comparison']['transcript']['normalized_match'])
        self.assertNotIn('different vulkan transcript', out)

        code, out, _ = self.run_cli(
            '--compare-vulkan', str(self.runner), str(self.model), str(self.wav),
            '--threads', '2', '--runs', '3', '--allow-transcript-diff',
        )
        self.assertEqual(code, 0)
        self.assertFalse(json.loads(out)['comparison']['transcript']['exact_match'])

        self.model.write_text('dual_punct_diff')
        code, out, _ = self.run_cli(
            '--compare-vulkan', str(self.runner), str(self.model), str(self.wav),
            '--threads', '2', '--runs', '3',
        )
        self.assertEqual(code, 1)
        tx = json.loads(out)['comparison']['transcript']
        self.assertFalse(tx['exact_match'])
        self.assertTrue(tx['normalized_match'])

    def test_compare_reports_rejects_hash_and_backend_violations(self):
        self.model.write_text('dual_ok')
        base = perf_runner.compare_cpu_vulkan(self.runner, self.model, self.wav, 2, 3)
        cpu, vk = base['cpu'], base['vulkan']

        with self.assertRaisesRegex(RuntimeError, 'model_sha256 mismatch'):
            perf_runner.compare_reports(cpu, {**vk, 'model_sha256': '0' * 64})
        with self.assertRaisesRegex(RuntimeError, 'wav_sha256 mismatch'):
            perf_runner.compare_reports(cpu, {**vk, 'wav_sha256': '0' * 64})
        with self.assertRaisesRegex(RuntimeError, 'lacks verified stderr marker'):
            perf_runner.compare_reports(cpu, {**vk, 'backend_verified': False})
        with self.assertRaisesRegex(RuntimeError, 'hardware_gpu=True'):
            perf_runner.compare_reports(
                cpu, {**vk, 'backend_marker': {**vk['backend_marker'], 'hardware_gpu': False}}
            )

    def test_cli_rejects_invalid_args_and_fallback(self):
        self.model.write_text('vk_fallback_cpu')
        code, out, err = self.run_cli(
            '--compare-vulkan', str(self.runner), str(self.model), str(self.wav),
            '--threads', '2', '--runs', '3',
        )
        self.assertEqual(code, 1)
        self.assertEqual(out, '')
        self.assertIn('vulkan fallback detected', err)

        self.model.write_text('dual_ok')
        code, _, err = self.run_cli(
            str(self.runner), str(self.model), str(self.wav),
            '--backend', 'cpu', '--vulkan-device', '0',
        )
        self.assertEqual(code, 1)
        self.assertIn('vulkan_device is only valid', err)

        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as cm:
                perf_runner.main([
                    str(self.runner), str(self.model), str(self.wav),
                    '--backend', 'vulkan', '--vulkan-device', '-1',
                ])
            self.assertEqual(cm.exception.code, 2)


if __name__ == '__main__':
    unittest.main()
