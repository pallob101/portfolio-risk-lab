"""Execute the walkthrough notebook's code cells in-process (no Jupyter needed)."""

import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "examples" / "walkthrough.ipynb"


def code_cells():
    nb = json.loads(NB.read_text())
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


def test_notebook_is_valid_and_has_code():
    nb = json.loads(NB.read_text())
    assert nb["nbformat"] == 4
    assert len(code_cells()) >= 5


def test_notebook_runs(monkeypatch, capsys):
    mpl = pytest.importorskip("matplotlib")
    mpl.use("Agg")
    import matplotlib.pyplot as plt

    monkeypatch.chdir(NB.parent)
    monkeypatch.setattr(plt, "show", lambda *a, **k: plt.close("all"))
    ns: dict = {"__name__": "__notebook__"}
    for i, src in enumerate(code_cells()):
        try:
            exec(compile(src, f"walkthrough.ipynb[cell {i}]", "exec"), ns)
        except Exception as e:  # pragma: no cover - failure path
            pytest.fail(f"cell {i} failed: {e!r}\n{src}")
    out = capsys.readouterr().out
    assert "risklab" in out and "zone" in out
    assert set(ns["results"]) == {"historical", "parametric"}


def test_notebook_matches_builder():
    """The committed notebook's cells are exactly the ones in tools/build_notebook.py."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("build_notebook", ROOT / "tools" / "build_notebook.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    nb = json.loads(NB.read_text())
    got = [("md" if c["cell_type"] == "markdown" else "code", "".join(c["source"])) for c in nb["cells"]]
    assert got == mod.CELLS
