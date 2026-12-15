"""Exercise notebook path resolution without importing or training ML models."""
import ast
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = sorted((ROOT / "experiments").rglob("*.ipynb"))
DATASET = ROOT / "data" / "raw" / "dataset_9_commodities_daily.csv"


def source(cell):
    value = cell["source"]
    return "".join(value) if isinstance(value, list) else value


def cells(notebook):
    return json.loads(notebook.read_text(encoding="utf-8"))["cells"]


def bootstrap(notebook, cwd):
    first = next(source(c) for c in cells(notebook) if c["cell_type"] == "code")
    start = first.index("# Repository paths:")
    code = first[start:].split("\n\n", 1)[0]
    namespace = {}
    with patch.object(Path, "cwd", return_value=cwd):
        exec(compile(code, str(notebook), "exec"), namespace)
    return namespace


def notebook_function(notebook, name, namespace):
    for cell in cells(notebook):
        if cell["cell_type"] != "code" or f"def {name}(" not in source(cell):
            continue
        tree = ast.parse(source(cell))
        definition = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
        exec(compile(ast.Module(body=[definition], type_ignores=[]), str(notebook), "exec"), namespace)
        return namespace[name]
    raise AssertionError(f"Missing function {name} in {notebook}")


class RepositoryPathsTests(unittest.TestCase):
    def test_every_active_notebook_resolves_from_root_and_its_own_folder(self):
        self.assertTrue(NOTEBOOKS)
        for notebook in NOTEBOOKS:
            for cwd in (ROOT, notebook.parent):
                with self.subTest(notebook=notebook.relative_to(ROOT), cwd=cwd):
                    namespace = bootstrap(notebook, cwd)
                    self.assertEqual(namespace["REPO_ROOT"], ROOT)
                    if "LOCAL_RESULTS" in namespace:
                        method = notebook.relative_to(ROOT / "experiments").parts[0][:4]
                        self.assertEqual(namespace["LOCAL_RESULTS"], ROOT / "results" / method / "runs")

    def test_pp2_resolves_shared_csv_and_honors_explicit_override(self):
        notebooks = sorted((ROOT / "experiments" / "pp02_hpo_sa_tpe_lstm").glob("notebooks/fs*/*.ipynb"))
        self.assertEqual(len(notebooks), 6)
        for notebook in notebooks:
            with self.subTest(notebook=notebook.name):
                namespace = bootstrap(notebook, notebook.parent)
                resolve = notebook_function(notebook, "resolve_csv", namespace)
                self.assertEqual(resolve(None, DATASET.name), DATASET)
                with tempfile.TemporaryDirectory() as temporary:
                    override = Path(temporary) / "custom.csv"
                    override.write_text("Date,Copper\n", encoding="utf-8")
                    self.assertEqual(resolve(str(override), DATASET.name), override)
                    with self.assertRaises(FileNotFoundError):
                        resolve(str(override.with_name("missing.csv")), DATASET.name)

    def test_pp4_resolves_data_from_both_notebook_folders(self):
        for notebook in sorted((ROOT / "experiments" / "pp04_walk_forward_lstm").rglob("*.ipynb")):
            with self.subTest(notebook=notebook.name):
                namespace = bootstrap(notebook, notebook.parent)
                resolve = notebook_function(notebook, "resolve_data_path", namespace)
                with patch.object(Path, "cwd", return_value=notebook.parent):
                    self.assertEqual(resolve(), DATASET.resolve())

    def test_active_notebook_python_syntax(self):
        from IPython.core.inputtransformer2 import TransformerManager

        transformer = TransformerManager()
        for notebook in NOTEBOOKS:
            for index, cell in enumerate(cells(notebook)):
                if cell["cell_type"] == "code":
                    with self.subTest(notebook=notebook.name, cell=index):
                        ast.parse(transformer.transform_cell(source(cell)))


if __name__ == "__main__":
    unittest.main(verbosity=2)
