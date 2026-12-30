"""Build a labelled search task from the Python standard library.

Query:  the first sentence of a function's docstring.
Target: that function, indexed without its docstring.
"""

from __future__ import annotations

import ast
import hashlib
import re
import sys
import sysconfig
from dataclasses import dataclass
from pathlib import Path

SKIP = {"test", "tests", "idlelib", "lib2to3", "site-packages", "__pycache__", "turtledemo", "ensurepip"}
STOP = set("a an the is are be of to in on for with and or if it its this that by from as at not return returns none self".split())


@dataclass(frozen=True)
class Function:
    group: str  # top-level module or package: the unit that is kept together when splitting
    qualname: str
    name: str
    code: str
    query: str


def tokenize(text: str) -> list[str]:
    """Split identifiers and prose into lowercase words."""
    text = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", text)
    return [w for w in re.findall(r"[a-z]+|\d+", text.lower()) if len(w) > 1 and w not in STOP]


def first_sentence(docstring: str) -> str:
    paragraph = docstring.strip().split("\n\n")[0]
    return re.split(r"(?<=[.!?])\s", " ".join(paragraph.split()))[0]


def mask_name(query: str, name: str) -> str:
    """Remove the target's exact identifier. Its separate words, or another letter case, can remain."""
    return " ".join(re.sub(rf"\b{re.escape(name)}\b", " ", query).split())


def _functions(tree: ast.Module, source: str, group: str, module: str):
    def visit(node, prefix):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.ClassDef):
                yield from visit(child, f"{prefix}{child.name}.")
            elif isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                doc = ast.get_docstring(child)
                if not doc or child.name.startswith("__") or len(child.body) < 2:
                    continue
                query = mask_name(first_sentence(doc), child.name)
                if len(set(tokenize(query))) < 4:
                    continue
                lines = source.splitlines()
                signature = "\n".join(lines[child.lineno - 1 : child.body[0].lineno - 1])
                body = "\n".join(lines[child.body[0].end_lineno : child.end_lineno])
                yield Function(group, f"{module}.{prefix}{child.name}", child.name, f"{signature}\n{body}", query)

    yield from visit(tree, "")


def load_standard_library(root: Path | None = None) -> list[Function]:
    root = Path(root or sysconfig.get_paths()["stdlib"])
    found: list[Function] = []
    for path in sorted(root.rglob("*.py")):
        relative = path.relative_to(root)
        if SKIP & set(relative.parts) or relative.parts[0].startswith("_"):
            continue
        try:
            source = path.read_text(encoding="utf-8")
            tree = ast.parse(source)
        except (UnicodeDecodeError, SyntaxError):
            continue
        module = ".".join(relative.with_suffix("").parts)
        found.extend(_functions(tree, source, module.split(".")[0], module))
    # Identical queries have no single right answer, so all copies are removed.
    counts: dict[str, int] = {}
    for item in found:
        counts[item.query.lower()] = counts.get(item.query.lower(), 0) + 1
    return [item for item in found if counts[item.query.lower()] == 1]


def name_words_remaining(functions: list[Function]) -> float:
    """Share of queries that still contain every word of the target's name."""
    return sum(set(tokenize(f.name)) <= set(tokenize(f.query)) for f in functions if tokenize(f.name)) / len(functions)


def split_of(group: str) -> str:
    """Assign whole modules by a hash of their name. No result can influence the split."""
    bucket = int(hashlib.sha256(f"calibration-demo:{group}".encode()).hexdigest(), 16) % 10
    return "train" if bucket < 5 else "validation" if bucket < 7 else "test"


def python_version() -> str:
    return sys.version.split()[0]
