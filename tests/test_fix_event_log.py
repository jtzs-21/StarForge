"""Exercise the maintenance CLI with synthetic files only."""

import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "fix_event_log.py"
SOURCE = b'2026-11-09 16:16:23 [INFO] {"turn":1}\n{"turn":2}\ninvalid\n[]\n\n'
REPAIRED = '{"turn": 1}\n{"turn": 2}\n'


class RepairEventLogTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.src = self.root / "events.jsonl"
        self.src.write_bytes(SOURCE)
        self.dst = self.src.with_suffix(".jsonl.repaired")

    def run_cli(self, *args, script=SCRIPT):
        result = subprocess.run(
            [sys.executable, "-X", "utf8", str(script), *args],
            cwd=self.root,
            capture_output=True,
            encoding="utf-8",
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("总行数: 4 · 保留 2 · 丢弃 2", result.stdout)

    def test_dry_run_preserves_existing_output_and_source_even_with_in_place(self):
        self.dst.write_bytes(b"previous repair\n")
        before = self.dst.stat().st_mtime_ns
        self.run_cli("--path", str(self.src), "--dry-run", "--in-place")
        self.assertEqual(self.src.read_bytes(), SOURCE)
        self.assertTrue(self.dst.is_file(), "dry-run removed the existing repair")
        self.assertEqual(self.dst.read_bytes(), b"previous repair\n")
        self.assertEqual(self.dst.stat().st_mtime_ns, before)
        self.assertEqual(set(self.root.iterdir()), {self.src, self.dst})

    def test_dry_run_default_path_creates_no_output(self):
        script = self.root / "scripts" / SCRIPT.name
        script.parent.mkdir()
        shutil.copyfile(SCRIPT, script)
        src = self.root / "data" / "logs" / "starforge.events.jsonl"
        src.parent.mkdir(parents=True)
        src.write_bytes(SOURCE)
        self.run_cli("--dry-run", script=script)
        self.assertEqual(src.read_bytes(), SOURCE)
        self.assertEqual(list(src.parent.iterdir()), [src])

    def test_dry_run_never_opens_output_for_writing(self):
        self.dst.mkdir()
        self.run_cli("--path", str(self.src), "--dry-run")
        self.assertTrue(self.dst.is_dir())
        self.assertEqual(self.src.read_bytes(), SOURCE)

    def test_normal_repair_outputs_jsonl_without_modifying_source(self):
        self.run_cli("--path", str(self.src))
        self.assertEqual(self.src.read_bytes(), SOURCE)
        self.assertEqual(self.dst.read_text(encoding="utf-8"), REPAIRED)

    def test_in_place_repair_backs_up_original(self):
        self.run_cli("--path", str(self.src), "--in-place")
        self.assertEqual(self.src.read_text(encoding="utf-8"), REPAIRED)
        self.assertEqual(self.src.with_suffix(".jsonl.bak").read_bytes(), SOURCE)
        self.assertFalse(self.dst.exists())


if __name__ == "__main__":
    unittest.main()
