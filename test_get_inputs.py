import contextlib
import io
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import get_inputs


class GetInputsSafetyTests(unittest.TestCase):
    def test_fetch_scorer_skips_non_linux_even_with_space_in_path(self):
        with tempfile.TemporaryDirectory(prefix="dir with space ") as td:
            with mock.patch.object(get_inputs, "HERE", td), \
                 mock.patch.object(get_inputs.platform, "system", return_value="Darwin"), \
                 mock.patch.object(get_inputs.platform, "machine", return_value="arm64"), \
                 contextlib.redirect_stdout(io.StringIO()) as out:
                get_inputs.fetch_scorer(mock.Mock())
            self.assertIn("Linux x86_64", out.getvalue())

    def test_fetch_scorer_rejects_trailing_space_on_linux_x86_64(self):
        with tempfile.TemporaryDirectory() as td:
            spaced = os.path.join(td, "repo ")
            os.makedirs(spaced)
            with mock.patch.object(get_inputs, "HERE", spaced), \
                 mock.patch.object(get_inputs.platform, "system", return_value="Linux"), \
                 mock.patch.object(get_inputs.platform, "machine", return_value="x86_64"):
                with self.assertRaises(SystemExit) as cm:
                    get_inputs.fetch_scorer(mock.Mock())
                self.assertIn("space in its path", str(cm.exception))

    def test_main_allows_data_equal_to_repo_dir_without_samefile_error(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "manifest.csv").write_text("pdb_id,tasks\n", encoding="utf-8")
            with mock.patch.object(get_inputs, "HERE", str(root)), \
                 mock.patch.object(get_inputs, "SETS", ()), \
                 mock.patch.object(get_inputs.sys, "argv", ["get_inputs.py", f"--data={root}", "--no-scorer"]):
                get_inputs.main()
            self.assertEqual((root / "manifest.csv").read_text(encoding="utf-8"), "pdb_id,tasks\n")


if __name__ == "__main__":
    unittest.main(verbosity=2)
