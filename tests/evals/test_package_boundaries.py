from __future__ import annotations

import ast
from pathlib import Path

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


def _module_name(path: Path) -> str:
    rel = path.relative_to(ROOT).with_suffix("")
    parts = list(rel.parts)
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def _layer(module: str) -> int:
    parts = module.split(".")
    if len(parts) < 2:
        return 0
    return LAYER_RANK.get(parts[1], 0)


def _imported_modules(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    found: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            found.append(node.module)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                found.append(alias.name)
    return found


def test_margin_never_imports_evals() -> None:
    for path in sorted(MARGIN_DIR.rglob("*.py")):
        for imported in _imported_modules(path):
            assert imported != "evals" and not imported.startswith("evals."), (
                f"{path.relative_to(ROOT)} imports {imported}"
            )


def test_evals_imports_flow_one_way() -> None:
    for path in sorted(EVALS_DIR.rglob("*.py")):
        mod = _module_name(path)
        src_layer = _layer(mod)
        for imported in _imported_modules(path):
            if not imported.startswith("evals."):
                continue
            target_layer = _layer(imported)
            assert target_layer <= src_layer, (
                f"{mod} (layer {src_layer}) imports {imported} (layer {target_layer})"
            )


def test_evals_subpackage_inits_have_only_docstring() -> None:
    for pkg in ("dataset", "search", "answers", "grading", "report"):
        init_path = EVALS_DIR / pkg / "__init__.py"
        tree = ast.parse(init_path.read_text(encoding="utf-8"))
        assert len(tree.body) == 1 and isinstance(tree.body[0], ast.Expr)
        assert isinstance(tree.body[0].value, ast.Constant)
        assert isinstance(tree.body[0].value.value, str)
