"""Generate docs/API.md from the package's docstrings and signatures.

    python tools/gen_api_docs.py           # rewrite docs/API.md
    python tools/gen_api_docs.py --check   # exit 1 if docs/API.md is out of date

``tests/test_api_docs.py`` runs the check, so the reference can't drift from the code.
"""

from __future__ import annotations

import argparse
import dataclasses
import importlib
import inspect
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

OUT = ROOT / "docs" / "API.md"

# Order follows the README: single asset, multi-asset, optimization, simulation, backtest, I/O.
MODULES = ["metrics", "var", "portfolio", "optimize", "montecarlo", "backtest", "data", "plots"]


def public_members(module) -> list[tuple[str, object]]:
    """Functions and classes defined in ``module`` whose names don't start with ``_``."""
    out = []
    for name, obj in vars(module).items():
        if name.startswith("_") or getattr(obj, "__module__", None) != module.__name__:
            continue
        if inspect.isfunction(obj) or inspect.isclass(obj):
            out.append((name, obj))
    return out


def _ann(a) -> str:
    # With ``from __future__ import annotations`` annotations are already source strings.
    return a if isinstance(a, str) else inspect.formatannotation(a)


def _params(sig: inspect.Signature, skip_self: bool = False) -> list[str]:
    out = []
    for p in sig.parameters.values():
        if skip_self and p.name == "self":
            continue
        text = ("*" if p.kind is p.VAR_POSITIONAL else "**" if p.kind is p.VAR_KEYWORD else "") + p.name
        if p.annotation is not p.empty:
            text += f": {_ann(p.annotation)}"
        if p.default is not p.empty:
            text += (" = " if p.annotation is not p.empty else "=") + repr(p.default)
        out.append(text)
    return out


def format_signature(name: str, obj, width: int = 88, skip_self: bool = False) -> str:
    """Deterministic signature text, one parameter per line when it would exceed ``width``."""
    if dataclasses.is_dataclass(obj):
        params = [f"{f.name}: {_ann(f.type)}" for f in dataclasses.fields(obj)]
        head, ret = f"class {name}", ""
    else:
        sig = inspect.signature(obj)
        params = _params(sig, skip_self)
        head = ("class " if inspect.isclass(obj) else "") + name
        ret = "" if sig.return_annotation is sig.empty else f" -> {_ann(sig.return_annotation)}"
    one_line = f"{head}({', '.join(params)}){ret}"
    if len(one_line) <= width or not params:
        return one_line
    return f"{head}(\n" + "".join(f"    {p},\n" for p in params) + f"){ret}"


def _doc(obj) -> str:
    # Dataclasses get an auto-generated "Name(field: type, ...)" doc; treat that as missing.
    doc = obj.__doc__ or ""
    if dataclasses.is_dataclass(obj) and doc.startswith(obj.__name__ + "("):
        return ""
    return inspect.cleandoc(doc)


def _methods(obj) -> list[tuple[str, object]]:
    return [(n, f) for n, f in vars(obj).items()
            if inspect.isfunction(f) and not n.startswith("_")]


def render() -> str:
    import risklab

    lines = [
        "# API reference",
        "",
        f"`risklab` {risklab.__version__}. Generated from docstrings by "
        "`python tools/gen_api_docs.py`; do not edit by hand.",
        "",
        "Conventions: returns are simple periodic returns (daily by default, `periods=252`);",
        "return matrices are shaped `(periods, assets)`; VaR, CVaR and drawdowns are positive",
        "loss fractions; `confidence` is in (0, 1).",
        "",
        "Names re-exported from the top-level package: "
        + ", ".join(f"`{n}`" for n in sorted(risklab.__all__)) + ".",
        "",
    ]
    lines += ["## Contents", ""]
    lines += [f"- [`risklab.{m}`](#risklab{m})" for m in MODULES]
    lines.append("")
    for mod_name in MODULES:
        mod = importlib.import_module(f"risklab.{mod_name}")
        lines += [f"## risklab.{mod_name}", "", inspect.cleandoc(mod.__doc__ or ""), ""]
        for name, obj in public_members(mod):
            lines += [f"### `{name}`", "", "```python", format_signature(name, obj), "```", ""]
            doc = _doc(obj)
            if doc:
                lines += [doc, ""]
            for mname, meth in _methods(obj) if inspect.isclass(obj) else []:
                mdoc = _doc(meth)
                lines.append(f"- `.{format_signature(mname, meth, width=10**6, skip_self=True)}`"
                             + (f": {mdoc.splitlines()[0]}" if mdoc else ""))
            if inspect.isclass(obj) and _methods(obj):
                lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def undocumented() -> list[str]:
    missing = []
    for mod_name in MODULES:
        mod = importlib.import_module(f"risklab.{mod_name}")
        if not mod.__doc__:
            missing.append(f"risklab.{mod_name}")
        missing += [f"risklab.{mod_name}.{n}" for n, o in public_members(mod) if not _doc(o)]
    return missing


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="fail if docs/API.md is stale")
    a = ap.parse_args(argv)
    missing = undocumented()
    if missing:
        print("missing docstrings:\n  " + "\n  ".join(missing), file=sys.stderr)
        return 1
    text = render()
    if a.check:
        if not OUT.exists() or OUT.read_text() != text:
            print(f"{OUT.relative_to(ROOT)} is out of date; run python tools/gen_api_docs.py",
                  file=sys.stderr)
            return 1
        return 0
    OUT.write_text(text)
    print(f"wrote {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
