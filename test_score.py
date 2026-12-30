"""Regression tests for score.py subset filtering and single-sample seed normalization."""
import csv
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
SCORE_PY = HERE / "score.py"
_OMIT = object()


def _write_biotite_stub(stub_dir: Path):
    pkg = stub_dir / "biotite" / "structure" / "io"
    pkg.mkdir(parents=True, exist_ok=True)
    for p in (stub_dir / "biotite", stub_dir / "biotite" / "structure", pkg):
        (p / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "pdbx.py").write_text(
        "class _Arr:\n"
        "    def __init__(self, vals): self._vals = list(vals)\n"
        "    def tolist(self): return list(self._vals)\n"
        "    def __len__(self): return len(self._vals)\n"
        "    def __eq__(self, other): return _Arr(x == other for x in self._vals)\n"
        "    def any(self): return any(self._vals)\n"
        "class CIFData:\n"
        "    def __init__(self, vals): self.vals = list(vals)\n"
        "class CIFColumn:\n"
        "    def __init__(self, data): self.data = data\n"
        "    def as_array(self): return _Arr(self.data.vals)\n"
        "    def __len__(self): return len(self.data.vals)\n"
        "class CIFCategory(dict): pass\n"
        "class CIFFile:\n"
        "    def __init__(self, txt):\n"
        "        self.txt = txt\n"
        "        self.block = {'atom_site': {\n"
        "            'group_PDB': CIFColumn(CIFData(['ATOM'])),\n"
        "            'label_entity_id': CIFColumn(CIFData(['1'])),\n"
        "            'label_comp_id': CIFColumn(CIFData(['ALA'])),\n"
        "        }}\n"
        "    @classmethod\n"
        "    def read(cls, p):\n"
        "        with open(p, encoding='utf-8') as f: return cls(f.read())\n"
        "    def write(self, p):\n"
        "        with open(p, 'w', encoding='utf-8') as f: f.write(self.txt)\n",
        encoding="utf-8",
    )


def _ost_dir(root: Path) -> Path:
    if os.name == "nt":
        py_dir = Path(sys.executable).resolve().parent
        if (py_dir / "python.exe").is_file() and len(str(py_dir).split()) == 1:
            return py_dir
        raise unittest.SkipTest("Windows python dir unavailable or contains spaces")
    ost_dir = root / "ost" / "bin"
    ost_dir.mkdir(parents=True, exist_ok=True)
    py = ost_dir / "python"
    py.write_text(f"#!/bin/sh\nexec {sys.executable!r} \"$@\"\n", encoding="utf-8")
    py.chmod(py.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return ost_dir


class ScoreSafetyTests(unittest.TestCase):
    def _setup_fixture(self, root: Path, seeds, extra_pred=()):
        stub = root / "stub"
        _write_biotite_stub(stub)
        ost_dir = _ost_dir(root)

        fb = root / "fb"
        (fb / "evaluation").mkdir(parents=True)
        (fb / "targets").mkdir(parents=True)
        (fb / "evaluation" / "__init__.py").write_text("", encoding="utf-8")
        (fb / "evaluation" / "eval_by_ost.py").write_text(
            "def get_structure_value(*a, **k): return (None,) * 8\n",
            encoding="utf-8",
        )
        (fb / "evaluate.py").write_text(
            "import argparse, csv, pathlib\n"
            "ap = argparse.ArgumentParser()\n"
            "ap.add_argument('--evaluation_dir', required=True)\n"
            "ap.add_argument('--algorithm_name', required=True)\n"
            "args, _ = ap.parse_known_args()\n"
            "ev = pathlib.Path(args.evaluation_dir) / args.algorithm_name\n"
            "raw = ev / 'raw'\n"
            "raw.mkdir(parents=True, exist_ok=True)\n"
            "with (ev / 'prediction_reference.csv').open() as f:\n"
            "    refs = list(csv.DictReader(f))\n"
            "with (raw / 'monomer_protein_ost.csv').open('w', newline='') as f:\n"
            "    w = csv.DictWriter(f, fieldnames=['pdb_id', 'chain_id', 'seed', 'sample', 'lddt'])\n"
            "    w.writeheader()\n"
            "    for r in refs:\n"
            "        w.writerow({'pdb_id': r['pdb_id'], 'chain_id': 'A', 'seed': r['seed'], 'sample': r['sample'], 'lddt': '0.9'})\n",
            encoding="utf-8",
        )
        (fb / "task_score_summary.py").write_text(
            "import argparse, pathlib\n"
            "ap = argparse.ArgumentParser()\n"
            "ap.add_argument('--output_path', required=True)\n"
            "args, _ = ap.parse_known_args()\n"
            "pathlib.Path(args.output_path).write_text('task,score\\nmonomer_protein,0.9\\n', encoding='utf-8')\n",
            encoding="utf-8",
        )
        for task in ("interface_protein_protein", "interface_antibody_antigen", "interface_protein_ligand",
                     "interface_protein_peptide", "interface_protein_dna", "interface_protein_rna",
                     "monomer_protein", "monomer_dna", "monomer_rna"):
            rows = [{"pdb_id": "T1", "chain_id": "A"}] if task == "monomer_protein" else []
            with (fb / "targets" / f"{task}.csv").open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=["pdb_id", "chain_id"])
                w.writeheader()
                w.writerows(rows)

        truth = root / "truth"
        truth.mkdir()
        run = root / "run"
        (run / "pred" / "T1").mkdir(parents=True)
        (run / "pred" / "T1" / "T1.cif").write_text("fold\n", encoding="utf-8")
        for extra in extra_pred:
            (run / "pred" / extra).mkdir(parents=True)
            (run / "pred" / extra / f"{extra}.cif").write_text("stray\n", encoding="utf-8")
        meta = {"targets": ["T1"]}
        if seeds is not _OMIT:
            meta["seeds"] = seeds
        (run / "run.json").write_text(json.dumps(meta), encoding="utf-8")

        env = {**os.environ, "PYTHONPATH": str(stub)}
        cmd = [sys.executable, str(SCORE_PY), "--run", str(run), "--foldbench", str(fb),
               "--truth", str(truth), "--ost", str(ost_dir)]
        return run, cmd, env

    def test_stray_pred_directory_is_excluded_from_prediction_reference(self):
        with tempfile.TemporaryDirectory() as td:
            run, cmd, env = self._setup_fixture(Path(td), seeds="42", extra_pred=("STRAY",))
            r = subprocess.run(cmd, env=env, capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            with (run / "eval" / "run" / "prediction_reference.csv").open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual([row["pdb_id"] for row in rows], ["T1"])

    def test_incomplete_ranking_table_cannot_change_the_top_sample(self):
        header = "seed,sample,ranking_score\n"
        first = header + "42,0,0.1\n"
        for text in ("", header, "seed,sample\n42,0\n", first + "42,1", first + "42,1,",
                     first + "42,1,   ", first + "42,,0.9", first + "   ,1,0.9"):
            with self.subTest(text=text), tempfile.TemporaryDirectory() as td:
                run, cmd, env = self._setup_fixture(Path(td), seeds="42")
                pred = run / "pred" / "T1"
                for i in (0, 1):
                    (pred / f"T1_sample{i}.cif").write_text("V1")
                (pred / "T1_ranking_scores.csv").write_text(text)
                result = subprocess.run(cmd, env=env, capture_output=True, text=True)
                self.assertNotEqual(result.returncode, 0, result.stdout)
                self.assertIn("T1_ranking_scores.csv", result.stderr)
                self.assertNotIn("Traceback", result.stderr)
                self.assertEqual((run / "eval" / "lookup.txt").read_text().strip(), "scoring in progress")

    def test_ranked_decimal_ids_stage_the_winners_integer_filename(self):
        with tempfile.TemporaryDirectory() as td:
            run, cmd, env = self._setup_fixture(Path(td), seeds="75")
            pred = run / "pred/T1"
            (pred / "T1_ranking_scores.csv").write_text(
                "seed,sample,ranking_score\n75.0,0.0,0.9\n75,1,0.7\n75.0,2.0,0.6\n")
            for name in ("T1_sample0.cif", "T1_sample1.cif", "T1_sample2.0.cif"):
                (pred / name).write_text("fold\n")
            result = subprocess.run(cmd, env=env, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            with (run / "eval/run/prediction_reference.csv").open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual([(r["seed"], r["sample"]) for r in rows], [("75", str(i)) for i in range(3)])
            for i, r in enumerate(rows):
                path = run / f"eval/post/T1_seed75_sample{i}.cif"
                self.assertTrue(path.is_file())
                self.assertEqual(Path(r["prediction_path"]), path)

    def test_ranked_id_alias_cannot_replace_a_sample(self):
        with tempfile.TemporaryDirectory() as td:
            run, cmd, env = self._setup_fixture(Path(td), seeds="75")
            (run / "pred/T1/T1_ranking_scores.csv").write_text(
                "seed,sample,ranking_score\n75,0,0.9\n75.0,0.0,0.7\n")
            result = subprocess.run(cmd, env=env, capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("duplicate seed and sample", result.stderr)
            self.assertFalse((run / "eval/post/T1_seed75_sample0.cif").exists())

    def test_single_sample_seed_normalization(self):
        cases = [
            ("42", "42"),
            (" 42 ", "42"),
            ("-1", "-1"),
            (42, "42"),
            ([42], "42"),
            ([" -7 "], "-7"),
            (None, "0"),
            (_OMIT, "0"),
            ("", "0"),
            ("the input's", "0"),
        ]
        for declared, expected in cases:
            with self.subTest(seeds=declared), tempfile.TemporaryDirectory() as td:
                run, cmd, env = self._setup_fixture(Path(td), seeds=declared)
                r = subprocess.run(cmd, env=env, capture_output=True, text=True)
                self.assertEqual(r.returncode, 0, f"seeds={declared!r}: {r.stdout}\n{r.stderr}")
                with (run / "eval" / "run" / "prediction_reference.csv").open() as f:
                    rows = list(csv.DictReader(f))
                self.assertEqual(len(rows), 1)
                self.assertEqual(rows[0]["seed"], expected)

    def test_single_sample_forwarded_seeds(self):
        cases = [
            ({"extra": ["--samples=1", "--seed=66"]}, "66"),
            ({"extra": ["--seeds=9007199254740993"]}, "9007199254740993"),
            ({"seeds": "66", "extra": ["--seed=66"]}, "66"),
            ({"extra": ["--samples=1"]}, "0"),
            ({"extra": "--seed=66"}, None),
            ({"extra": ["--seed="]}, None),
            ({"settings": "--samples=1 '--seed=77'"}, "77"),
            ({"settings": "--seed=77", "extra": ["--seeds=78"]}, None),
            ({"settings": "'--seed=77"}, None),
            ({"seeds": "42", "extra": ["--seed=66"]}, None),
            ({"extra": ["--seeds=42,66"]}, None),
        ]
        for flags, expected in cases:
            with self.subTest(flags=flags), tempfile.TemporaryDirectory() as td:
                run, cmd, env = self._setup_fixture(Path(td), seeds="the input's")
                meta = run / "run.json"
                meta.write_text(json.dumps({**json.loads(meta.read_text()), **flags}))
                r = subprocess.run(cmd, env=env, capture_output=True, text=True)
                if expected is None:
                    self.assertNotEqual(r.returncode, 0)
                    self.assertIn("seed", r.stderr)
                else:
                    self.assertEqual(r.returncode, 0, r.stderr)
                    with (run / "eval/run/prediction_reference.csv").open() as f:
                        self.assertEqual(next(csv.DictReader(f))["seed"], expected)

    def test_single_sample_rejects_multiple_or_invalid_seeds(self):
        for bad in ("42,66", [42, 66], [], "abc", "42.5", True):
            with self.subTest(seeds=bad), tempfile.TemporaryDirectory() as td:
                _, cmd, env = self._setup_fixture(Path(td), seeds=bad)
                r = subprocess.run(cmd, env=env, capture_output=True, text=True)
                self.assertNotEqual(r.returncode, 0, f"seeds={bad!r} unexpectedly succeeded")
                self.assertNotIn("Traceback", r.stderr)

    def test_single_sample_raw_json_float_and_bool_seeds(self):
        valid = [
            ('{"targets": ["T1"], "seeds": 9007199254740993.0}', "9007199254740993"),
            ('{"targets": ["T1"], "seeds": [9007199254740993.0]}', "9007199254740993"),
            ('{"targets": ["T1"], "seeds": "9007199254740993.0"}', "9007199254740993"),
            ('{"targets": ["T1"], "seeds": ["9007199254740993.0"]}', "9007199254740993"),
        ]
        for raw_json, expected in valid:
            with self.subTest(raw_json=raw_json), tempfile.TemporaryDirectory() as td:
                run, cmd, env = self._setup_fixture(Path(td), seeds="0")
                (run / "run.json").write_text(raw_json, encoding="utf-8")
                r = subprocess.run(cmd, env=env, capture_output=True, text=True)
                self.assertEqual(r.returncode, 0, f"raw_json={raw_json}: {r.stdout}\n{r.stderr}")
                with (run / "eval" / "run" / "prediction_reference.csv").open() as f:
                    rows = list(csv.DictReader(f))
                self.assertEqual(len(rows), 1)
                self.assertEqual(rows[0]["seed"], expected)

        invalid = [
            '{"targets": ["T1"], "seeds": 1.0000000000000001}',
            '{"targets": ["T1"], "seeds": [1.0000000000000001]}',
            '{"targets": ["T1"], "seeds": [true]}',
            '{"targets": ["T1"], "seeds": [false]}',
        ]
        for raw_json in invalid:
            with self.subTest(raw_json=raw_json), tempfile.TemporaryDirectory() as td:
                run, cmd, env = self._setup_fixture(Path(td), seeds="0")
                (run / "run.json").write_text(raw_json, encoding="utf-8")
                r = subprocess.run(cmd, env=env, capture_output=True, text=True)
                self.assertNotEqual(r.returncode, 0, f"raw_json={raw_json} unexpectedly succeeded")
                self.assertNotIn("Traceback", r.stderr)


if __name__ == "__main__":
    unittest.main()
