import re
from pathlib import Path

import pytest

import risklab
from risklab import cli

ROOT = Path(__file__).resolve().parents[1]


def test_version_is_semver_and_single_sourced():
    assert re.fullmatch(r"\d+\.\d+\.\d+", risklab.__version__)
    toml = (ROOT / "pyproject.toml").read_text()
    assert 'dynamic = ["version"]' in toml
    assert 'version = {attr = "risklab.__version__"}' in toml
    project = toml.split("[project]", 1)[1].split("\n[", 1)[0]
    assert not re.search(r'^version\s*=', project, re.M), "version must only live in risklab/__init__.py"


def test_cli_version_flag(capsys):
    with pytest.raises(SystemExit) as e:
        cli.main(["--version"])
    assert e.value.code == 0
    assert capsys.readouterr().out.strip() == f"risklab {risklab.__version__}"


def test_package_is_typed():
    assert (ROOT / "src" / "risklab" / "py.typed").exists()


def test_changelog_has_current_version():
    assert f"## [{risklab.__version__}]" in (ROOT / "CHANGELOG.md").read_text()
