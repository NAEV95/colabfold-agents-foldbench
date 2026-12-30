"""Regression cases for coverage and interface lookup versions."""
import unittest

if __package__:
    from . import foldbench_eval as fb
else:
    import foldbench_eval as fb


class CoverageTests(unittest.TestCase):
    def test_missing_interface_stays_missing_across_samples_and_seeds(self):
        refs = [
            dict(pdb_id="p", seed="7", sample="0", ranking_score=".9"),
            dict(pdb_id="p", seed="6", sample="2", ranking_score=".9"),
            dict(pdb_id="p", seed="6", sample="1", ranking_score=".9"),
            dict(pdb_id="q", seed="1", sample="0", ranking_score="nan"),
        ]
        best, missing = fb.top_samples(refs)
        self.assertEqual(best, {"p": (6, 1)})
        self.assertEqual(missing, ["q"])
        rows = [dict(r, interface_chain_id_2="B", dockq_score="0.9") for r in refs]
        rows[2].update(sample="1.0", dockq_score="")
        rows.append(dict(rows[2], interface_chain_id_2="C", dockq_score="0.5"))
        self.assertEqual(list(fb.top_rows(rows, best)), [rows[2], rows[4]])

    def test_distinct_large_ids_and_conflicting_ranks(self):
        a = dict(pdb_id="p", seed="9007199254740992", sample="0", ranking_score="0.1")
        b = dict(a, seed="9007199254740993", ranking_score="0.9")
        best, _ = fb.top_samples([a, b])
        self.assertEqual(list(fb.top_rows([a, b], best)), [b])
        with self.assertRaisesRegex(ValueError, "conflicting ranking_score"):
            fb.top_samples([a, dict(a, ranking_score="0.3")])

    def test_pending_and_mixed_models_are_refused(self):
        import tempfile
        from pathlib import Path
        if __package__:
            from . import pool
        else:
            import pool

        with tempfile.TemporaryDirectory() as path:
            a, b = (Path(path) / name for name in ("old", "new"))
            for root in (a, b):
                (root / "eval").mkdir(parents=True)
                (root / "run.json").write_text('{"targets":["a"]}')
            specs = [f"{a}:{a}", f"{b}:{b}"]
            self.assertEqual(len(pool.checked_pairs(specs)), 2)
            marker = b / "eval" / "lookup.txt"
            for text in ("", fb.PENDING):
                marker.write_text(text)
                with self.assertRaisesRegex(SystemExit, "incomplete"):
                    pool.main(specs[1:])
            marker.write_text(fb.LOOKUP)
            with self.assertRaisesRegex(SystemExit, "different interface lookups"):
                pool.main(specs)
            (a / "eval" / "lookup.txt").write_text(fb.LOOKUP)
            self.assertEqual(len(pool.checked_pairs(specs)), 2)

    def test_a_run_of_fewer_targets_needs_the_subset_named(self):
        import contextlib, csv, io, json, tempfile
        from pathlib import Path
        if __package__:
            from . import compare, pool
        else:
            import compare, pool

        def run(root, targets, scores):
            raw = root / "eval/run/raw"
            raw.mkdir(parents=True)
            (root / "run.json").write_text(json.dumps({"targets": targets}))
            (root / "eval/lookup.txt").write_text(fb.LOOKUP)
            rows = [dict(pdb_id=t, seed="1", sample="0", ranking_score="0.5", interface_chain_id_1="A", interface_chain_id_2="B",
                         dockq_score=scores.get(t, "")) for t in targets]
            for path in (root / "eval/run/prediction_reference.csv", raw / "interface_protein_protein_ost.csv"):
                with open(path, "w", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=list(rows[0]))
                    w.writeheader()
                    w.writerows(rows)

        with tempfile.TemporaryDirectory() as path, contextlib.redirect_stdout(io.StringIO()) as said:
            root = Path(path)
            names = [f"t{i}" for i in range(10)]
            run(root / "all", names, {n: "0.8" for n in names})
            run(root / "few", names[:4], {n: "0.8" for n in names[:4]})
            run(root / "lost", names[:4], {n: "0.8" for n in names[1:4]})
            (root / "list").write_text("\n".join(names[:4]))
            for tool in (compare.compare, lambda spec: pool.main([spec])):
                with self.assertRaisesRegex(SystemExit, "different targets"):
                    tool(f"{root / 'all'}:{root / 'few'}")
            specs, wanted = pool.arguments([f"--subset={root / 'list'}", f"{root / 'all'}:{root / 'few'}"])
            self.assertEqual(pool.arguments([specs[0], "--subset", str(root / "list")]), (specs, wanted))
            self.assertTrue(compare.compare(specs[0], wanted))
            self.assertEqual(pool.main(specs, wanted), 0)
            self.assertIn("4 interface pairs", said.getvalue())

            a, b, other = root / "all", root / "few", root / "lost"
            self.assertEqual(pool.main([f"{a}:{a}", f"{b}:{b}"], wanted), 0)
            for repeat in (specs[0], f"{b}/.:{other}", f"{other}:{b}/"):
                with self.assertRaisesRegex(SystemExit, "more than one pooled pair"):
                    pool.main([specs[0], repeat], wanted)

            lost = f"{root / 'all'}:{root / 'lost'}"      # (asked for and not scored: still a failure)
            self.assertFalse(compare.compare(lost, wanted))
            self.assertEqual(pool.main([lost], wanted), 1)
            self.assertIn("1 more the mode has no score for", said.getvalue())
            self.assertNotIn("not checked", said.getvalue())
            self.assertTrue(compare.compare(f"{root / 'all'}:{root / 'all'}"))
            self.assertNotIn("not checked", said.getvalue())
            run(root / "again", names, {n: "0.8" for n in names})      # (seed 1 under another name)
            twice = f"{root / 'all'},{root / 'again'}"
            for tool in (compare.compare, lambda spec: pool.main([spec])):
                with self.assertRaisesRegex(SystemExit, "a seed twice"):
                    tool(f"{twice}:{twice}")
            with self.assertRaisesRegex(SystemExit, "was not asked for 6"):
                compare.compare(specs[0], set(names))

            with self.assertRaisesRegex(SystemExit, "only once"):
                pool.arguments(["--subset=a", "--subset=b", specs[0]])

            # Extra rows in a retained score table must not affect either
            # side's seeds, ranking, missing-interface report or denominator.
            pred = root / "all/eval/run/prediction_reference.csv"
            with pred.open("a") as f:
                f.write("t8,2,0,0.7,A,B,0.9\n")
                f.write("t8,2,0,0.8,A,B,0.9\n")
            self.assertTrue(compare.compare(specs[0], wanted))
            self.assertEqual(pool.main(specs, wanted), 0)
            (root / "all/run.json").write_text(json.dumps({"targets": names[:4]}))
            self.assertTrue(compare.compare(specs[0]))
            self.assertEqual(pool.main(specs), 0)
            self.assertTrue(compare.compare(f"{root / 'few'}:{root / 'all'}"))

            # No selected predictions for a known seed is still a loss.
            run(root / "empty", names, {n: "0.8" for n in names})
            (root / "empty/run.json").write_text(json.dumps({"targets": names, "seeds": "2"}))
            (root / "empty/eval/run/prediction_reference.csv").write_text("pdb_id,seed,sample,ranking_score\n")
            self.assertEqual(pool.seed_ids(str(root / "empty"), wanted), {2})
            run(root / "two", names, {n: "0.8" for n in names})
            for file in (root / "two/eval/run").rglob("*.csv"):
                file.write_text(file.read_text().replace(",1,0,", ",2,0,"))
            paired = f"{root / 'few'},{root / 'two'}:{root / 'empty'},{root / 'few'}"
            self.assertFalse(compare.compare(paired, wanted))
            self.assertEqual(pool.main([paired], wanted), 1)

            meta = root / "few/run.json"
            for record in (None, {}, {"targets": []}, {"targets": "t0"}, {"targets": [None]}, {"targets": [" "]}):
                if record is None: meta.unlink()
                else: meta.write_text(json.dumps(record))
                for scope in (wanted, None):
                    with self.assertRaisesRegex(SystemExit, "targets list"):
                        compare.compare(specs[0], scope)
                    with self.assertRaisesRegex(SystemExit, "targets list"):
                        pool.main(specs, scope)

    def test_declared_seeds_and_selected_predictions(self):
        import json, tempfile
        from pathlib import Path
        if __package__:
            from . import compare, pool
        else:
            import compare, pool

        with tempfile.TemporaryDirectory() as run:
            folder = Path(run) / "eval/run"
            folder.mkdir(parents=True)
            (folder / "prediction_reference.csv").write_text("pdb_id,seed\na,41\nb,42\n")
            meta = Path(run) / "run.json"
            for seeds in ("the input's", [41]):
                meta.write_text(json.dumps({"seeds": seeds}))
                self.assertEqual(pool.seed_ids(run, {"a"}), {41})
            meta.write_text(json.dumps({"seeds": "41"}))
            with self.assertRaisesRegex(SystemExit, "run.json"):
                pool.seed_ids(run, {"b"})
            meta.write_text(json.dumps({"seeds": "41,42"}))
            with self.assertRaisesRegex(SystemExit, "2 seeds identified"):
                compare.run_seeds(run, {"a"})

            (folder / "prediction_reference.csv").write_text("pdb_id,seed\na,1\nb,0\n")
            for seeds, target in (("[true]", "a"), ("[false]", "b"),
                                  ("1.0000000000000001", "a"), ("[1.0000000000000001]", "a")):
                with self.subTest(seeds=seeds):
                    meta.write_text('{"seeds": ' + seeds + '}')
                    with self.assertRaisesRegex(ValueError, "integer seed"):
                        pool.seed_ids(run, {target})
            (folder / "prediction_reference.csv").write_text(
                "pdb_id,seed\na,9007199254740993\nb,9007199254740992\n")
            meta.write_text('{"seeds": [9007199254740993.0]}')
            self.assertEqual(pool.seed_ids(run, {"a"}), {9007199254740993})
            with self.assertRaisesRegex(SystemExit, "absent from run.json"):
                pool.seed_ids(run, {"b"})

    def test_conflicting_ligand_scores(self):
        import tempfile
        from pathlib import Path
        if __package__:
            from . import ligands
        else:
            import ligands

        with tempfile.TemporaryDirectory() as root:
            run = Path(root) / "eval/run"
            (run / "raw").mkdir(parents=True)
            (run / "prediction_reference.csv").write_text("pdb_id,seed,sample,ranking_score\na,1,0,1\na,1,1,0\n")
            raw = run / "raw/interface_protein_ligand_ost.csv"
            rows = ("pdb_id,native_chain_id_1,native_chain_id_2,ligand_id,seed,sample,rmsd,lddt-pli\n"
                    "a,A,B,X,1,0,1,0.9\na,A,B,X,1,0,1.0,.9\na,A,B,X,1,1,3,.9\n")
            raw.write_text(rows)
            self.assertEqual(ligands.top(root), {("a", "A", "B", "X"): (1., .9)})
            for scores in ("3,.9", "1,.7"):
                raw.write_text(rows + f"a,A,B,X,1,0,{scores}\n")
                with self.assertRaisesRegex(ValueError, "conflicting ligand scores"):
                    ligands.top(root)

    def test_different_seeds_and_ligands(self):
        import contextlib, csv, io, json, tempfile
        from pathlib import Path
        if __package__:
            from . import compare, ligands
        else:
            import compare, ligands

        def table(path, rows):
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

        def run(root, seed, dockq, rmsd):
            base = dict(seed=str(seed), sample="0", ranking_score="0.5")
            table(root / "eval/run/prediction_reference.csv", [dict(pdb_id=t, **base) for t in ("a", "b")])
            table(root / "eval/run/raw/interface_protein_protein_ost.csv",
                  [dict(pdb_id=t, **base, interface_chain_id_1="A", interface_chain_id_2="B", dockq_score=v) for t, v in zip("ab", dockq)])
            table(root / "eval/run/raw/interface_protein_ligand_ost.csv",
                  [dict(pdb_id=t, **base, native_chain_id_1="A", native_chain_id_2="B", ligand_id="(X)", rmsd=v, **{"lddt-pli": "0.9"}) for t, v in zip("ab", rmsd)])
            (root / "run.json").write_text(json.dumps({"targets": ["a", "b"]}))
            (root / "eval/lookup.txt").write_text(fb.LOOKUP)
            return str(root)

        with tempfile.TemporaryDirectory() as path, contextlib.redirect_stdout(io.StringIO()) as said:
            root = Path(path)
            r1, r2 = run(root / "r1", 1, ("0.8", "0.2"), ("1", "1")), run(root / "r2", 2, ("0.6", "0.4"), ("1", "3"))
            m = run(root / "m3", 3, ("0.7", ""), ("1", "3"))
            with self.assertRaisesRegex(SystemExit, "different seeds"):
                compare.compare(f"{r1}:{m}")
            A = [compare.pool.top(r) for r in (r1, r2)]
            B = [compare.pool.top(m)]
            mean, share, both, judged, extra, missing, rates = compare.rows(A, B, lambda v: v >= 0.23, float, True)
            self.assertEqual((both, judged, extra, missing), (1, 2, 0, 0))      # (the mode has no score for b)
            self.assertEqual(rates, [75.0, 50.0])
            out = compare.rows([{"a": 0.8}, {"a": 0.8}], [{"a": 0.8}, {}], lambda v: v >= 0.23, float, True)      # one seed of the mode lacks it
            self.assertEqual((out[2], out[3], out[5], out[6]), (1, 1, 1, [100.0, 50.0]))
            self.assertAlmostEqual(mean[0][1], 0.0)                 # 0.7 against the mean of 0.8 and 0.6
            self.assertEqual([x[1] for x in share], [0.0, -50.0])   # b: one of two seeds, against none
            compare.compare(f"{r1},{r2}:{m}", different=True)
            self.assertIn("reference 1 2; mode 3", said.getvalue())
            ligands.compare_pair("x", [r1, r2], [m], {"a", "b"}, different=True)
            self.assertIn("success 75.0% in the reference, 50.0% in the mode", said.getvalue())
            specs, wanted, different = compare.options(["--different-seeds", "x:y"])
            self.assertEqual((specs, wanted, different), (["x:y"], None, True))


if __name__ == "__main__":
    unittest.main()
