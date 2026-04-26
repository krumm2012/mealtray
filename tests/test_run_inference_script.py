import subprocess
import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PACKAGE_DIR = ROOT / "yolo11_mlx"


class RunInferenceScriptTest(unittest.TestCase):
    def test_help_from_package_directory(self) -> None:
        proc = subprocess.run(
            [sys.executable, "run_inference.py", "--help"],
            cwd=PACKAGE_DIR,
            capture_output=True,
            text=True,
        )

        self.assertEqual(
            proc.returncode,
            0,
            msg=f"stdout={proc.stdout}\nstderr={proc.stderr}",
        )
        self.assertIn("Run MLX YOLO11 inference", proc.stdout)


if __name__ == "__main__":
    unittest.main()
