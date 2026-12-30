import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pool


def write_run(root: Path, name: str, raw_rows, ref_rows=None):
    run = root / name
    raw_dir = run / "eval" / "run" / "raw"
    raw_dir.mkdir(parents=True)
    if ref_rows is None:
        ref_rows = [{"pdb_id": "t1", "seed": "1", "sample": "0", "ranking_score": "0.9"}]
    with open(run / "eval" / "run" / "prediction_reference.csv", "w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=["pdb_id", "seed", "sample", "ranking_score"])
        w.writeheader()
        w.writerows(ref_rows)
    with open(raw_dir / "interface_protein_protein_ost.csv", "w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=["pdb_id", "seed", "sample", "interface_chain_id_1", "interface_chain_id_2", "dockq_score"])
        w.writeheader()
        w.writerows(raw_rows)
    (run / "run.json").write_text(json.dumps({"targets": ["t1"], "seeds": ["1"]}), encoding="utf-8")
    return str(run)


class PoolTopValidationTests(unittest.TestCase):
    def test_valid_vs_missing_or_invalid_duplicate_rows_raise_in_either_order(self):
        for bad in ("", "   ", "NA", "nan", "inf", "-inf", "-0.1", "1.5"):
            for order in (
                [
                    {"pdb_id": "t1", "seed": "1", "sample": "0", "interface_chain_id_1": "A", "interface_chain_id_2": "B", "dockq_score": "0.8"},
                    {"pdb_id": "t1", "seed": "1", "sample": "0", "interface_chain_id_1": "A", "interface_chain_id_2": "B", "dockq_score": bad},
                ],
                [
                    {"pdb_id": "t1", "seed": "1", "sample": "0", "interface_chain_id_1": "A", "interface_chain_id_2": "B", "dockq_score": bad},
                    {"pdb_id": "t1", "seed": "1", "sample": "0", "interface_chain_id_1": "A", "interface_chain_id_2": "B", "dockq_score": "0.8"},
                ],
            ):
                with tempfile.TemporaryDirectory() as td:
                    run = write_run(Path(td), "r1", order)
                    with self.assertRaisesRegex(ValueError, "conflicting DockQ"):
                        pool.top(run)

    def test_whitespace_or_non_numeric_single_row_is_unscored_and_identical_dups_allowed(self):
        for bad in ("", "   ", "NA", "nan", "-0.1", "1.5"):
            with tempfile.TemporaryDirectory() as td:
                rows = [
                    {"pdb_id": "t1", "seed": "1", "sample": "0", "interface_chain_id_1": "A", "interface_chain_id_2": "B", "dockq_score": bad},
                    {"pdb_id": "t1", "seed": "1", "sample": "0", "interface_chain_id_1": "A", "interface_chain_id_2": "B", "dockq_score": bad},
                ]
                run = write_run(Path(td), "r1", rows)
                with mock.patch("builtins.print"):
                    self.assertEqual(pool.top(run), {})
        with tempfile.TemporaryDirectory() as td:
            rows = [
                {"pdb_id": "t1", "seed": "1", "sample": "0", "interface_chain_id_1": "A", "interface_chain_id_2": "B", "dockq_score": "0.0"},
                {"pdb_id": "t1", "seed": "1", "sample": "0", "interface_chain_id_1": "A", "interface_chain_id_2": "B", "dockq_score": "0.0"},
                {"pdb_id": "t1", "seed": "1", "sample": "0", "interface_chain_id_1": "A", "interface_chain_id_2": "C", "dockq_score": "1.0"},
            ]
            run = write_run(Path(td), "r1", rows)
            self.assertEqual(pool.top(run), {("t1", "A", "B"): 0.0, ("t1", "A", "C"): 1.0})


if __name__ == "__main__":
    unittest.main(verbosity=2)
