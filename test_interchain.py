import contextlib
import io
import json
import tarfile
import tempfile
import unittest
from pathlib import Path

import interchain as ic


def cif(name, rows):
    return (f"data_{name}\n#\n_entry.id '{name}'\n#\nloop_\n"
            "_atom_site.group_PDB\n_atom_site.label_atom_id\n_atom_site.label_asym_id\n"
            "_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\n"
            "_atom_site.pdbx_PDB_model_num\n" + rows + "\n#\n").encode()


HIT = "ATOM CA A -0.1 0 0 1\nATOM P B 2.8 0 0 1"
CLEAR = "ATOM CA A 0 0 0 1\nATOM P B 3 0 0 1"


def example(root, seed, reverse=False):
    d = root / "pred" / "abc"
    d.mkdir(parents=True)
    (root / "run.json").write_text(json.dumps({"targets": ["abc"], "seeds": str(seed)}))
    samples = [CLEAR, HIT] if reverse else [HIT, CLEAR]
    for i, rows in enumerate(samples):
        name = f"abc_sample{i}"
        (d / (name + ".cif")).write_bytes(cif(name, rows))
    # The winner changes sample ID, but is clear in both arms.
    (d / "abc.cif").write_bytes(cif("abc", CLEAR))
    (d / "abc_ranking_scores.csv").write_text(
        f"seed,sample,ranking_score\n{seed},1,{int(not reverse)}\n{seed},0,{int(reverse)}\n")
    post = root / "eval" / "post"
    post.mkdir(parents=True)
    (post / "abc.cif").write_bytes(b"evaluation copy")
    return d


class InterchainTests(unittest.TestCase):
    def test_strict_cutoff_atom_and_chain_filters(self):
        self.assertTrue(ic.under_three(cif("x", HIT)))
        self.assertFalse(ic.under_three(cif("x", CLEAR)))
        self.assertFalse(ic.under_three(cif("x", "ATOM CA A 0 0 0 1\nATOM P A 0 0 1 1\n"
                                             "HETATM P B 1 0 0 1\nATOM C B 1 0 0 1\nATOM CA B 0 0 1 2")))
        self.assertTrue(ic.under_three(cif("x", "ATOM 'CA' 'chain one' -3.1 -3.1 -3.1 1\n"
                                            "ATOM P B -2.9 -2.9 -2.9 1")))
        with self.assertRaisesRegex(ValueError, "non-finite"):
            ic.under_three(cif("x", HIT + "\nATOM CA C NaN 0 1 1"))

    def test_archive_rank_identity_and_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            d = example(p / "run", 42)
            with tarfile.open(p / "one.tgz", "w:gz") as t:
                t.add(p / "run", "round")
            expected = {("abc", 42, 0): (True, False), ("abc", 42, 1): (False, True)}
            self.assertEqual(ic.load_run(p / "run"), expected)
            self.assertEqual(ic.load_run(p / "one.tgz"), expected)
            with self.assertRaisesRegex(ValueError, "duplicate"):
                ic.load([str(p / "run"), str(p / "one.tgz")], None)
            (d / "abc_sample1.cif").unlink()
            with self.assertRaisesRegex(ValueError, "missing ranked file"):
                ic.load_run(p / "run")

    def test_failed_folds_do_not_contribute_samples_or_winners(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stderr(io.StringIO()) as err:
            root = Path(tmp) / "run"
            bad = example(root, 42)
            ok = root / "pred" / "def"
            ok.mkdir()
            (ok / "def.cif").write_bytes(cif("def", CLEAR))
            (root / "run.json").write_text(json.dumps({"targets": ["abc", "def"], "seeds": "42"}))
            status = root / "status.csv"
            status.write_text("pdb_id,exit\nabc,1\ndef,0\n")
            expected = {("def", 42, 0): (False, True)}
            self.assertEqual(ic.load_run(root), expected)
            self.assertIn("1 targets without predictions", err.getvalue())

            # A partial CIF can precede the status table in a streamed archive.
            (bad / "abc_sample0.cif").write_bytes(b"partial")
            status.write_text("pdb_id,exit\nabc,running\n")
            archive = Path(tmp) / "run.tgz"
            with tarfile.open(archive, "w:gz") as t:
                for name in ("pred", "run.json", "status.csv"):
                    t.add(root / name, "round/" + name)
            self.assertEqual(ic.load_run(archive), expected)
            status.write_text("pdb_id,exit\nabc,0\n")
            with self.assertRaisesRegex(ValueError, "no atom_site"):
                ic.load_run(root)

    def test_many_seeds_choose_top_per_seed(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            table = ["seed,sample,ranking_score"]
            for seed in [9, 10]:
                for draw in [1, 0]:
                    (p / f"x_seed{seed}_sample{draw}.cif").write_bytes(cif("x", HIT if draw else CLEAR))
                    table.append(f"{seed},{draw},{draw if seed == 10 else 1}")
            (p / "x_ranking_scores.csv").write_text("\n".join(table) + "\n")
            rows = ic.load_run(p)
            self.assertEqual(len(rows), 4)
            self.assertEqual(ic.top_rows(rows), {("x", 9): False, ("x", 10): True})

    def test_no_table_keeps_equal_draws_and_skips_winner_copy(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = example(Path(tmp), 11)
            (d / "abc_ranking_scores.csv").unlink()
            (d / "abc_sample0.cif").write_bytes(cif("abc_sample0", CLEAR))
            self.assertEqual(ic.load_run(Path(tmp)), {
                ("abc", 11, 0): (False, True), ("abc", 11, 1): (False, False)})

    def test_csv_pool_matches_by_key_and_counts_experiment_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            for seed in (1, 2):
                example(p / f"o{seed}", seed)
                example(p / f"n{seed}", seed, True)
            (p / "truth").mkdir()
            (p / "truth" / "abc.cif").write_bytes(cif("abc", HIT))
            with contextlib.redirect_stdout(io.StringIO()):
                ic.main([str(p / "o1"), str(p / "o2"), "--csv", str(p / "o.csv")])
            with contextlib.redirect_stdout(io.StringIO()) as text:
                ic.main(["--base", str(p / "o.csv"), "--arm", str(p / "n2"), str(p / "n1"),
                         "--truth", str(p / "truth")])
            out = text.getvalue()
            self.assertIn("paired all  base 2/4", out)
            self.assertIn("new 2  gone 2", out)
            self.assertIn("paired top  base 0/2", out)
            self.assertIn("experimental 1/1", out)
            self.assertNotIn("experimental 2/2", out)
