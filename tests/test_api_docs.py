import importlib.util
from pathlib import Path

import risklab

ROOT = Path(__file__).resolve().parents[1]


def _gen():
    spec = importlib.util.spec_from_file_location("gen_api_docs", ROOT / "tools" / "gen_api_docs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_every_public_name_is_documented():
    assert _gen().undocumented() == []


def test_api_reference_is_up_to_date():
    gen = _gen()
    assert (ROOT / "docs" / "API.md").read_text() == gen.render(), \
        "docs/API.md is stale: run python tools/gen_api_docs.py"


def test_reference_covers_top_level_exports():
    text = (ROOT / "docs" / "API.md").read_text()
    for name in risklab.__all__:
        assert f"### `{name}`" in text, name


def test_all_exports_resolve():
    for name in risklab.__all__:
        assert callable(getattr(risklab, name)), name


def test_signature_formatting_wraps_and_keeps_string_defaults():
    gen = _gen()

    def f(a, method: str = "normal", *args, seed=None, **kw) -> int:
        return 0

    assert gen.format_signature("f", f) == \
        "f(a, method: str = 'normal', *args, seed=None, **kw) -> int"
    wrapped = gen.format_signature("f", f, width=20)
    assert wrapped.splitlines()[0] == "f(" and wrapped.endswith(") -> int")
    assert "    method: str = 'normal'," in wrapped.splitlines()
