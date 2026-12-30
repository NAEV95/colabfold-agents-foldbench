import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import groups


class GroupsSeedDenominatorTests(unittest.TestCase):
    def test_classifies_partial_seed_hits_against_total_runs(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ref_dir = root / "reference"
            ref_dir.mkdir()
            targets = ["t_easy_12of12", "t_mid_6of12", "t_hard_1of12", "t_unscored"]
            for s in range(12):
                rd = ref_dir / f"stock-test-s{s:02d}"
                rd.mkdir()
                (rd / "run.json").write_text(json.dumps({"targets": targets}), encoding="utf-8")
            with open(root / "manifest.csv", "w", newline="", encoding="utf-8") as mf:
                w = csv.DictWriter(mf, fieldnames=["pdb_id", "tasks", "tokens", "model_tokens"])
                w.writeheader()
                w.writerow({"pdb_id": "t_easy_12of12", "tasks": "interface_protein_protein", "tokens": "800", "model_tokens": "800"})
                w.writerow({"pdb_id": "t_mid_6of12", "tasks": "interface_protein_protein", "tokens": "820", "model_tokens": "820"})
                w.writerow({"pdb_id": "t_hard_1of12", "tasks": "interface_protein_protein", "tokens": "900", "model_tokens": "900"})
                w.writerow({"pdb_id": "t_unscored", "tasks": "interface_protein_protein", "tokens": "850", "model_tokens": "850"})

            def fake_pool_top(run_path):
                idx = int(run_path[-2:])
                res = {("t_easy_12of12", "A", "B"): 0.80}
                if idx < 6:
                    res[("t_mid_6of12", "A", "B")] = 0.80
                if idx == 0:
                    res[("t_hard_1of12", "A", "B")] = 0.80
                return res

            with mock.patch.object(groups, "HERE", str(root)), \
                 mock.patch.object(groups.pool, "top", side_effect=fake_pool_top), \
                 mock.patch.object(groups.ligands, "top", return_value={}), \
                 mock.patch("builtins.print"):
                groups.main()

            with open(root / "groups.csv", newline="", encoding="utf-8") as gf:
                by_t = {r["target"]: r for r in csv.DictReader(gf)}
            self.assertEqual(by_t["t_easy_12of12"]["group"], "easy")
            self.assertEqual(by_t["t_mid_6of12"]["group"], "medium")
            self.assertEqual(by_t["t_hard_1of12"]["group"], "hard")
            self.assertEqual(by_t["t_unscored"]["group"], "unscored")
            long_targets = (root / "subset-long.txt").read_text(encoding="utf-8").splitlines()
            self.assertEqual(long_targets, ["t_easy_12of12", "t_mid_6of12"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
