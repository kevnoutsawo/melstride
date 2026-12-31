import subprocess
import sys
import unittest
from pathlib import Path

import catalog
import smoke

SCRIPT = Path(smoke.__file__)


class SmokeTest(unittest.TestCase):
    def test_gpu_runner_is_packaged_but_not_a_cpu_variant(self):
        self.assertIn(smoke.VULKAN_RUNNER, [f"melstride-runner-{n}" for n in catalog.RUNNERS])
        run = subprocess.run([sys.executable, str(SCRIPT), "--help"], capture_output=True, text=True)
        self.assertEqual(run.returncode, 0)
        choices = run.stdout.split("--expected {")[1].split("}")[0].split(",")
        self.assertIn("transcribe-x86-64-v3", choices)
        self.assertNotIn("transcribe-vulkan", choices)

    def test_hardware_run_needs_vulkan_flag(self):
        run = subprocess.run(
            [sys.executable, str(SCRIPT), "a", "b", "c", "d", "--vulkan-hardware", "0"],
            capture_output=True,
            text=True,
        )
        self.assertEqual(run.returncode, 2)
        self.assertIn("--vulkan-hardware needs --vulkan", run.stderr)

    def test_failing_command_is_reported_not_raised(self):
        code, out, err = smoke.run_process("x", ["sh", "-c", "echo o; echo e >&2; exit 3"], None, ".")
        self.assertEqual((code, out.strip(), err.strip()), (3, "o", "e"))
        with self.assertRaises(SystemExit):
            smoke.call("x", ["sh", "-c", "exit 3"], None, ".")


if __name__ == "__main__":
    unittest.main()
