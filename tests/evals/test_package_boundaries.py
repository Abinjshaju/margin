from __future__ import annotations

import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
EVALS_DIR = ROOT / "evals"
MARGIN_DIR = ROOT / "margin"

LAYER_RANK = {
    "dataset": 1,
    "search": 2,
    "answers": 3,
    "grading": 4,
    "report": 5,
    "cli": 6,
    "__main__": 6,
}


def _module_name(path: Path) -> tuple[str, bool]:
    rel = path.relative_to(ROOT).with_suffix("")
    parts = list(rel.parts)
    is_init = parts[-1] == "__init__"
    if is_init:
        parts.pop()
    return ".".join(parts), is_init


def _layer(module: str) -> int:
    parts = module.split(".")
    if len(parts) < 2:
        return 0
    return LAYER_RANK.get(parts[1], 0)


def _known_evals_modules() -> set[str]:
    known = {"evals"}
    for path in EVALS_DIR.rglob("*.py"):
        mod, _ = _module_name(path)
        known.add(mod)
    return known


def _resolve_from_base(mod_name: str, is_init: bool, module: str | None, level: int) -> str:
    if level == 0:
        return module or ""
    parts = mod_name.split(".")
    pkg_parts = parts if is_init else parts[:-1]
    up = level - 1
    if up > len(pkg_parts):
        raise AssertionError(f"Relative import escapes package from {mod_name}")
    anchor = pkg_parts[: len(pkg_parts) - up]
    return ".".join([*anchor, module] if module else anchor)


def _resolved_evals_imports(
    source: str, mod_name: str, is_init: bool, known_modules: set[str]
) -> list[str]:
    tree = ast.parse(source)
    found: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "evals" or alias.name.startswith("evals."):
                    found.append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            base = _resolve_from_base(mod_name, is_init, node.module, node.level)
            if base != "evals" and not base.startswith("evals."):
                continue
            for alias in node.names:
                candidate = f"{base}.{alias.name}"
                found.append(candidate if candidate in known_modules else base)
    return found


def _assert_one_way(mod_name: str, is_init: bool, source: str, known_modules: set[str]) -> None:
    src_layer = _layer(mod_name)
    for target in _resolved_evals_imports(source, mod_name, is_init, known_modules):
        target_layer = _layer(target)
        assert target_layer <= src_layer, (
            f"{mod_name} (layer {src_layer}) imports {target} (layer {target_layer})"
        )


def test_margin_never_imports_evals() -> None:
    known = _known_evals_modules()
    for path in sorted(MARGIN_DIR.rglob("*.py")):
        mod, is_init = _module_name(path)
        found = _resolved_evals_imports(path.read_text(encoding="utf-8"), mod, is_init, known)
        assert not found, f"{path.relative_to(ROOT)} imports {found}"


def test_evals_imports_flow_one_way() -> None:
    known = _known_evals_modules()
    for path in sorted(EVALS_DIR.rglob("*.py")):
        mod, is_init = _module_name(path)
        _assert_one_way(mod, is_init, path.read_text(encoding="utf-8"), known)


@pytest.mark.parametrize(
    ("mod_name", "source"),
    [
        ("evals.config", "import evals.report.build"),
        ("evals.config", "from evals.report import build"),
        ("evals.config", "from evals import report"),
        ("evals.config", "from evals import report as later_layer"),
        ("evals.config", "from .report import build"),
        ("evals.config", "from . import report"),
        ("evals.dataset.loading", "from ..answers import generation"),
    ],
)
def test_boundary_checker_rejects_forbidden_import_spellings(mod_name: str, source: str) -> None:
    known = _known_evals_modules()
    with pytest.raises(AssertionError, match="layer"):
        _assert_one_way(mod_name, False, source, known)


def test_evals_subpackage_inits_have_only_docstring() -> None:
    for pkg in ("dataset", "search", "answers", "grading", "report"):
        init_path = EVALS_DIR / pkg / "__init__.py"
        tree = ast.parse(init_path.read_text(encoding="utf-8"))
        assert len(tree.body) == 1 and isinstance(tree.body[0], ast.Expr)
        assert isinstance(tree.body[0].value, ast.Constant)
        assert isinstance(tree.body[0].value.value, str)
