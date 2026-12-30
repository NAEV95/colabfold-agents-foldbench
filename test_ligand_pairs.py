"""Check rank-first, one-to-one ligand scoring without downloading structures."""
import contextlib
import csv
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

if __package__:
    from . import ligand_pairs, ligands
else:
    import ligand_pairs
    import ligands


class LigandPairTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.module = Mock()
        self.module.evaluate_structure.return_value.returncode = 0
        self.module.complete_ost_detail.return_value = True
        self.site = ("case", "A", "L", "(ABC)")
        self.other = ("case", "A", "M", "(ABC)")

    def score(self, sites):
        return ligand_pairs.evaluate(self.module, "model.cif", "native.cif", sites, self.root)

    def test_different_copies_pass_different_thresholds(self):
        # A has (1.5, .70), B has (2.7, .90). Neither passes both.
        self.module.get_ligand_value.return_value = (1.5, None, .90, 0)
        v = self.score([self.site])[self.site]
        self.assertFalse(ligands.success(v))
        self.assertTrue(ligands.success(v[:2]))  # legacy calculation

    def test_use_one_assignment_over_all_evaluated_sites(self):
        self.module.get_ligand_value.side_effect = [(1., None, .9, 1), (None, None, None, 0)]
        scores = self.score([self.site, self.other])
        self.assertEqual(sum(map(ligands.success, scores.values())), 1)
        self.module.evaluate_structure.assert_called_once()
        self.assertEqual([c.args[3] for c in self.module.get_ligand_value.call_args_list], [["L", "M"]] * 2)

    def test_missing_joint_verdict_stays_unscored(self):
        self.module.get_ligand_value.return_value = (1.5, None, .9, None)
        self.assertEqual(self.score([self.site]), {})

    def test_incomplete_full_result_cannot_fall_back_to_assigned_scores(self):
        self.module.complete_ost_detail.return_value = False
        self.module.evaluate_structure.return_value.stderr = b""
        with self.assertRaisesRegex(ValueError, "complete ligand pair"):
            self.score([self.site])
        self.module.get_ligand_value.assert_not_called()

    def test_invalid_scores_are_rejected(self):
        for row in [(float("nan"), 0, 1., 1), (-1., 0, .5, 0), (0., 0, 1.2, 1), (1., 0, .9, 2)]:
            self.module.get_ligand_value.return_value = row
            with self.subTest(row=row), self.assertRaisesRegex(ValueError, "invalid FoldBench"):
                self.score([self.site])

    def test_rank_first_ignore_paths_and_do_not_rerank(self):
        obj = ligand_pairs.Joint.__new__(ligand_pairs.Joint)
        obj.module, obj.truth, obj.sites = self.module, self.root, {"case": [self.site]}
        ev = self.root / "eval"
        (ev / "run").mkdir(parents=True)
        (ev / "post").mkdir()
        with (ev / "run/prediction_reference.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["pdb_id", "seed", "sample", "ranking_score", "prediction_path"])
            w.writerows([["case", 44, 0, .6, "wrong.cif"], ["case", "44.0", "1.0", .8, "moved.cif"]])
        (obj.truth / "case.cif").touch()
        (ev / "post/case_seed44_sample0.cif").touch()
        with self.assertRaisesRegex(ValueError, "selected CIF"):
            obj.top(self.root, {"case"})
        winner = ev / "post/case_seed44_sample1.cif"
        winner.touch()
        self.module.get_ligand_value.return_value = (3., None, .6, 0)
        with contextlib.redirect_stderr(io.StringIO()):
            scores = obj.top(self.root, {"case"})
        self.assertFalse(ligands.success(scores[self.site]))
        self.assertEqual(self.module.evaluate_structure.call_args.args[0], winner.resolve())
        self.module.evaluate_structure.assert_called_once()

    def test_legacy_mode_refuses_already_joint_tables(self):
        r = self.root / "eval/run"
        (r / "raw").mkdir(parents=True)
        (r / "prediction_reference.csv").write_text("pdb_id,seed,sample,ranking_score\ncase,44,0,1.0\n")
        (r / "raw/interface_protein_ligand_ost.csv").write_text("pdb_id,rmsd,lddt-pli,ligand_success\n")
        with self.assertRaisesRegex(ValueError, "joint success column"):
            ligands.top(self.root)

    def test_legacy_thresholds_stay_strict(self):
        self.assertFalse(ligands.success((2., .9)))
        self.assertFalse(ligands.success((1., .8)))
        self.assertTrue(ligands.success((1.99, .81)))

    def test_ligands_cli_preserves_subset_value_and_rejects_empty_ost_or_truth(self):
        subset_file = self.root / "--joint"
        subset_file.write_text("t1\nt2\n", encoding="utf-8")
        cwd = Path.cwd()
        try:
            import os
            os.chdir(self.root)
            opts, specs, wanted, different = ligands.parse_cli(["--subset", "--joint", "a:b"])
        finally:
            os.chdir(cwd)
        self.assertIsNone(opts.joint)
        self.assertEqual(specs, ["a:b"])
        self.assertEqual(wanted, {"t1", "t2"})
        self.assertFalse(different)

        with self.assertRaisesRegex(ValueError, "--ost"):
            ligands.parse_cli(["--joint=fb", "--ost=", "a:b"])
        with self.assertRaisesRegex(ValueError, "--truth"):
            ligands.parse_cli(["--joint=fb", "--truth=   ", "a:b"])

    def test_old_checkout_rejected(self):
        with self.assertRaisesRegex(ValueError, "FoldBench v1.1"):
            ligand_pairs.evaluator(self.root, self.root)

    def test_failed_old_checkout_does_not_poison_valid_v11_evaluator(self):
        ost_dir = self.root / "ost_bin"
        ost_dir.mkdir()
        (ost_dir / "ost").write_text("", encoding="utf-8")
        old_fb = self.root / "fb_v10"
        (old_fb / "evaluation").mkdir(parents=True)
        (old_fb / "evaluation" / "__init__.py").write_text("", encoding="utf-8")
        (old_fb / "evaluation" / "eval_by_ost.py").write_text("OST_METRICS = {'ligand': ('rmsd',)}\n", encoding="utf-8")
        new_fb = self.root / "fb_v11"
        (new_fb / "evaluation").mkdir(parents=True)
        (new_fb / "evaluation" / "__init__.py").write_text("", encoding="utf-8")
        (new_fb / "evaluation" / "eval_by_ost.py").write_text(
            "OST_METRICS = {'ligand': ('rmsd', 'ligand_success')}\n", encoding="utf-8"
        )
        import sys
        pre = {k: v for k, v in sys.modules.items() if k == "evaluation" or k.startswith("evaluation.")}
        try:
            with self.assertRaisesRegex(ValueError, "FoldBench v1.1"):
                ligand_pairs.evaluator(old_fb, ost_dir)
            mod = ligand_pairs.evaluator(new_fb, ost_dir)
            self.assertEqual(Path(mod.__file__).resolve(), (new_fb / "evaluation/eval_by_ost.py").resolve())
        finally:
            for k in list(sys.modules):
                if (k == "evaluation" or k.startswith("evaluation.")) and k not in pre:
                    del sys.modules[k]
            sys.modules.update(pre)

    def test_joint_top_accepts_wanted_none(self):
        obj = ligand_pairs.Joint.__new__(ligand_pairs.Joint)
        obj.module, obj.truth, obj.sites = self.module, self.root, {"case": [self.site]}
        ev = self.root / "eval"
        (ev / "run").mkdir(parents=True)
        (ev / "post").mkdir()
        with (ev / "run/prediction_reference.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["pdb_id", "seed", "sample", "ranking_score", "prediction_path"])
            w.writerow(["case", 1, 0, 0.9, "p.cif"])
        (obj.truth / "case.cif").touch()
        (ev / "post/case_seed1_sample0.cif").touch()
        self.module.get_ligand_value.return_value = (1.2, None, 0.9, 1)
        with contextlib.redirect_stderr(io.StringIO()):
            scores = obj.top(self.root, None)
        self.assertEqual(scores, {self.site: (1.2, 0.9, 1)})


if __name__ == "__main__":
    unittest.main()
