"""Regression tests for msa.py corrupt JSON handling and incomplete-cache resume."""
import contextlib
import io
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest import mock

import msa


class MsaSafetyTests(unittest.TestCase):
    def test_missing_msa_fields_caught_removed_and_batch_continues(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "jobs").mkdir()
            (root / "jobs" / "T1.json").write_text(
                json.dumps({"sequences": [{"protein": {"id": "A", "sequence": "ACDE"}}]}),
                encoding="utf-8",
            )
            (root / "jobs" / "T2.json").write_text(
                json.dumps({"sequences": [{"protein": {"id": "A", "sequence": "FGHI"}}]}),
                encoding="utf-8",
            )
            subset = root / "subset.txt"
            subset.write_text("T1\nT2\n", encoding="utf-8")

            def fake_run(cmd, **kw):
                out_path = Path(cmd[1])
                if out_path.stem == "T1":
                    # Missing unpairedMsa and pairedMsa keys.
                    out_path.write_text(
                        json.dumps({"sequences": [{"protein": {"sequence": "ACDE"}}]}),
                        encoding="utf-8",
                    )
                else:
                    out_path.write_text(
                        json.dumps({"sequences": [{"protein": {
                            "sequence": "FGHI", "unpairedMsa": ">q\nFGHI\n", "pairedMsa": "",
                        }}]}),
                        encoding="utf-8",
                    )
                return subprocess.CompletedProcess(cmd, 0, "", "")

            buf = io.StringIO()
            with mock.patch.object(msa.subprocess, "run", side_effect=fake_run), \
                 contextlib.redirect_stdout(buf):
                with self.assertRaises(SystemExit) as cm:
                    msa.main([f"--data={root}", f"--subset={subset}", "--msa-search=fake-msa"])
            self.assertEqual(cm.exception.code, 1)
            self.assertFalse((root / "msa" / "T1.json").exists(), "corrupt MSA cache was not removed")
            self.assertFalse((root / "inputs" / "T1.json").exists())
            self.assertTrue((root / "inputs" / "T2.json").exists(), "subsequent valid target was skipped")
            t2 = json.loads((root / "inputs" / "T2.json").read_text(encoding="utf-8"))
            self.assertEqual(t2["sequences"][0]["protein"]["unpairedMsa"], ">q\nFGHI\n")

    def test_incomplete_msa_deletes_stale_cache_so_rerun_researches(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "jobs").mkdir()
            (root / "jobs" / "T1.json").write_text(
                json.dumps({"sequences": [
                    {"protein": {"id": "A", "sequence": "ACDE"}},
                    {"protein": {"id": "B", "sequence": "FGHI"}},
                ]}),
                encoding="utf-8",
            )
            subset = root / "subset.txt"
            subset.write_text("T1\n", encoding="utf-8")

            calls = []

            def fake_run(cmd, **kw):
                calls.append(cmd)
                out_path = Path(cmd[1])
                if len(calls) == 1:
                    # First attempt only returns one of the two protein sequences.
                    out_path.write_text(
                        json.dumps({"sequences": [{"protein": {
                            "sequence": "ACDE", "unpairedMsa": ">q\nACDE\n", "pairedMsa": "",
                        }}]}),
                        encoding="utf-8",
                    )
                else:
                    out_path.write_text(
                        json.dumps({"sequences": [
                            {"protein": {"sequence": "ACDE", "unpairedMsa": ">q\nACDE\n", "pairedMsa": ""}},
                            {"protein": {"sequence": "FGHI", "unpairedMsa": ">q\nFGHI\n", "pairedMsa": ""}},
                        ]}),
                        encoding="utf-8",
                    )
                return subprocess.CompletedProcess(cmd, 0, "", "")

            with mock.patch.object(msa.subprocess, "run", side_effect=fake_run), \
                 contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(SystemExit) as cm1:
                    msa.main([f"--data={root}", f"--subset={subset}", "--msa-search=fake-msa"])
                self.assertEqual(cm1.exception.code, 1)
                self.assertFalse((root / "msa" / "T1.json").exists(), "incomplete MSA cache was not deleted")

                with self.assertRaises(SystemExit) as cm2:
                    msa.main([f"--data={root}", f"--subset={subset}", "--msa-search=fake-msa"])
                self.assertEqual(cm2.exception.code, 0)

            self.assertEqual(len(calls), 2, "rerun did not re-invoke msa-search")
            out = json.loads((root / "inputs" / "T1.json").read_text(encoding="utf-8"))
            self.assertEqual(out["sequences"][0]["protein"]["unpairedMsa"], ">q\nACDE\n")
            self.assertEqual(out["sequences"][1]["protein"]["unpairedMsa"], ">q\nFGHI\n")

    def test_empty_subset_fails_before_mkdir_and_duplicates_are_deduped(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            empty_sub = root / "empty.txt"
            empty_sub.write_text("  \n\t\n", encoding="utf-8")
            data_dir = root / "fresh_data"
            with self.assertRaises(SystemExit) as cm:
                msa.main([f"--data={data_dir}", f"--subset={empty_sub}", "--msa-search=fake-msa"])
            self.assertNotEqual(cm.exception.code, 0)
            self.assertFalse(data_dir.exists(), "empty subset must not create msa/inputs directories")

            # Duplicate target IDs in subset must invoke msa-search only once.
            (data_dir / "jobs").mkdir(parents=True)
            (data_dir / "jobs" / "T1.json").write_text(
                json.dumps({"sequences": [{"protein": {"id": "A", "sequence": "ACDE"}}]}),
                encoding="utf-8",
            )
            dup_sub = root / "dup.txt"
            dup_sub.write_text("T1\nT1\n", encoding="utf-8")
            calls = []
            def fake_fail(cmd, **kw):
                calls.append(cmd)
                return subprocess.CompletedProcess(cmd, 1, "", "boom")
            with mock.patch.object(msa.subprocess, "run", side_effect=fake_fail), \
                 contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(SystemExit) as cm2:
                    msa.main([f"--data={data_dir}", f"--subset={dup_sub}", "--msa-search=fake-msa"])
            self.assertEqual(cm2.exception.code, 1)
            self.assertEqual(len(calls), 1, "duplicate subset ID must not search MMseqs2 twice")


if __name__ == "__main__":
    unittest.main()
