"""The Modal image must satisfy exactly the container-side import graph.

Why: `build_image` used to install the whole pyproject, and `tablassert==22.3.0` publishes no
cp313 wheel, so pip fell back to a maturin/Rust build that fails inside the CUDA runtime image.
Every GPU stage then died with `ImageBuildError` before any work ran, and nothing in the CPU gate
could see it because `src/ced/modal_app.py` is omitted from coverage. These tests re-derive the
container import graph from modal_app's own AST -- the `ced.*` modules its `@app.function` bodies
import, transitively -- and require every eager third-party import to be declared, while
requiring that Rust-built packages stay out of the image.
"""

from __future__ import annotations

import ast
import re
import sys
from pathlib import Path

from ced.modal_app import CONTAINER_REQUIREMENTS, TEXT_REQUIREMENTS

SRC = Path(__file__).resolve().parents[1] / "src"
MODAL_APP = SRC / "ced" / "modal_app.py"
STDLIB = set(sys.stdlib_module_names)
# Import name -> distribution name where they differ.
DISTRIBUTION = {
    "hf_transfer": "hf-transfer",
    "huggingface_hub": "huggingface-hub",
    "sentence_transformers": "sentence-transformers",
    "yaml": "pyyaml",
}
# Packages whose only wheels are source distributions needing a Rust toolchain.
RUST_BUILT = ("tablassert",)
# The client-side orchestrator. Containers never import it: `serialized=True` cloudpickles the
# remote function bodies by value, and the only imports of `ced.modal_app` inside the graph are
# lazy client-side dispatch points (`semantic_encoding`, `statement_encoding`, `analysis.pipeline`)
# that run on wenceslaus to hand work to Modal. Following them would demand the Modal SDK, and
# therefore a whole client dependency tree, inside a GPU image.
CLIENT_ONLY = frozenset({"ced.modal_app"})


def _module_file(module: str) -> Path | None:
    flat = SRC / f"{module.replace('.', '/')}.py"
    if flat.is_file():
        return flat
    package = SRC / module.replace(".", "/") / "__init__.py"
    return package if package.is_file() else None


def _imports(path: Path) -> tuple[set[str], set[str]]:
    """Eager (module-level) and lazy (function-level) imported module names in one file."""
    eager: set[str] = set()
    lazy: set[str] = set()

    def names_of(node: ast.Import | ast.ImportFrom) -> list[str]:
        if isinstance(node, ast.Import):
            return [alias.name for alias in node.names]
        if node.module is not None and node.level == 0:
            return [node.module]
        return []

    def walk(node: ast.AST, inside_function: bool) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.FunctionDef | ast.AsyncFunctionDef):
                walk(child, True)
            elif isinstance(child, ast.Import | ast.ImportFrom):
                (lazy if inside_function else eager).update(names_of(child))
                walk(child, inside_function)
            else:
                walk(child, inside_function)

    walk(ast.parse(path.read_text()), False)
    return eager, lazy


def _decorated_with_app_function(node: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    for decorator in node.decorator_list:
        call = decorator.func if isinstance(decorator, ast.Call) else decorator
        if isinstance(call, ast.Attribute) and call.attr == "function":
            return True
    return False


def container_roots() -> set[str]:
    """`ced.*` modules imported inside modal_app's serialized remote functions."""
    tree = ast.parse(MODAL_APP.read_text())
    roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef) and _decorated_with_app_function(node):
            for child in ast.walk(node):
                if isinstance(child, ast.ImportFrom) and child.level == 0 and (child.module or "").startswith("ced."):
                    roots.add(str(child.module))
    return roots


def container_imports() -> tuple[set[str], set[str]]:
    """Transitive eager and lazy third-party imports reachable from the container roots."""
    eager_third: set[str] = set()
    lazy_third: set[str] = set()
    seen: set[str] = set()
    stack = list(container_roots())
    while stack:
        module = stack.pop()
        if module in seen:
            continue
        seen.add(module)
        path = _module_file(module)
        if path is None:
            continue
        eager, lazy = _imports(path)
        for name in eager | lazy:
            top = name.split(".")[0]
            if name.startswith("ced."):
                if name not in CLIENT_ONLY:
                    stack.append(name)
            elif top not in STDLIB and top != "ced":
                (eager_third if name in eager else lazy_third).add(top)
    return eager_third, lazy_third


def declared_distributions() -> set[str]:
    """Distribution names provided by the image, including torch from the CUDA index."""
    declared = {"torch"}
    for requirement in (*CONTAINER_REQUIREMENTS, *TEXT_REQUIREMENTS):
        declared.add(re.split(r"[<>=!~\[; ]", requirement, maxsplit=1)[0].lower())
    return declared


def test_container_roots_are_discovered_from_the_remote_functions() -> None:
    """Guards the discovery itself: an empty root set would make every other test vacuous."""
    roots = container_roots()

    assert "ced.model.training" in roots
    assert "ced.model.encoding" in roots
    assert "ced.model.text_models" in roots
    assert "ced.kg.audit" not in roots, "checksum audit runs on wenceslaus, never in a container"
    assert not roots & CLIENT_ONLY, "a remote function must not import the client orchestrator"


def test_every_eager_container_import_is_declared_in_the_image() -> None:
    eager, _ = container_imports()
    provided = declared_distributions()

    missing = sorted(
        DISTRIBUTION.get(name, name).lower() for name in eager if DISTRIBUTION.get(name, name).lower() not in provided
    )

    assert missing == [], f"image would fail at import time in the container: {missing}"


def test_rust_built_packages_stay_out_of_the_image() -> None:
    """tablassert has no cp313 wheel; a source build inside the CUDA image fails the whole build."""
    eager, lazy = container_imports()

    assert not any(package in eager for package in RUST_BUILT)
    assert "tablassert" in lazy, "tablassert must remain a lazy import inside require_fullmap"
    declared = {requirement.lower() for requirement in (*CONTAINER_REQUIREMENTS, *TEXT_REQUIREMENTS)}
    assert not any(any(package in requirement for package in RUST_BUILT) for requirement in declared)


def test_container_requirements_are_all_reachable_from_the_container_graph() -> None:
    """No dead weight: an unused pin silently inflates every image build.

    The text extras are checked separately. `hf-transfer` and `huggingface-hub` are not
    imported by CED code at all: the first is required because the image sets
    HF_HUB_ENABLE_HF_TRANSFER=1, and the second is the encoders' own download backend.
    """
    eager, lazy = container_imports()
    imported = {DISTRIBUTION.get(name, name).lower() for name in eager | lazy}
    container_names = {
        re.split(r"[<>=!~\\[; ]", requirement, maxsplit=1)[0].lower() for requirement in CONTAINER_REQUIREMENTS
    }

    assert sorted(container_names - imported) == [], "declared but never imported by container code"
    assert {"sentence-transformers", "transformers"} <= imported
    assert {"hf-transfer", "huggingface-hub"} <= {
        re.split(r"[<>=!~\\[; ]", requirement, maxsplit=1)[0].lower() for requirement in TEXT_REQUIREMENTS
    }


def test_text_extras_cover_backends_that_ced_never_imports() -> None:
    """Reachability cannot see runtime backends, so they are pinned explicitly.

    `google/embeddinggemma-2` is multimodal: transformers resolves an image processor at load
    time and raises ValueError without the pil backend. That cost a paid GPU run to discover,
    because no CED module imports pillow and the CPU gate never loads a model.
    """
    names = {re.split(r"[<>=!~\\[; ]", requirement, maxsplit=1)[0].lower() for requirement in TEXT_REQUIREMENTS}

    assert {"hf-transfer", "huggingface-hub", "pillow"} <= names


def test_requirements_use_the_same_bounds_as_the_project() -> None:
    """Container and client must resolve the same versions, or artifacts differ by build host."""
    pyproject = (SRC.parent / "pyproject.toml").read_text()
    pinned = dict(re.findall(r'"([a-z0-9\-]+)((?:[><=!~][^"]*)?)"', pyproject))

    for requirement in (*CONTAINER_REQUIREMENTS, *TEXT_REQUIREMENTS):
        name = re.split(r"[<>=!~\[; ]", requirement, maxsplit=1)[0]
        bound = requirement[len(name) :]
        assert name in pinned, f"{name} is not a project dependency"
        assert pinned[name] == bound, f"{name}: image pins {bound!r}, pyproject pins {pinned[name]!r}"
