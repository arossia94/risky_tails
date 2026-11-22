"""Each method module may import only the engine interface and numerical libraries."""

import ast
from pathlib import Path

import pytest

METHODS_DIR = Path(__file__).resolve().parents[1] / "src" / "tailrisk" / "methods"
ALLOWED_TAILRISK = {"tailrisk.engine.base", "tailrisk.engine"}


def _imports(path: Path):
    tree = ast.parse(path.read_text(encoding="utf8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield alias.name, 0
        elif isinstance(node, ast.ImportFrom):
            yield node.module or "", node.level


@pytest.mark.parametrize("path", [p for p in METHODS_DIR.glob("*.py") if p.name != "__init__.py"],
                         ids=lambda p: p.name)
def test_method_is_independent(path):
    for module, level in _imports(path):
        if level == 0:
            if module.startswith("tailrisk"):
                assert module in ALLOWED_TAILRISK, f"{path.name} imports {module}"
        elif level == 1:
            raise AssertionError(f"{path.name} imports sibling method '.{module}'")
        else:
            assert module.startswith("engine"), f"{path.name} imports '{'.' * level}{module}'"
