import ast
from pathlib import Path

import pytest

SOURCE = Path(__file__).resolve().parents[2] / "src"
FRAMEWORKS = frozenset(
    {
        "depth_anything_3",
        "fastapi",
        "geocalib",
        "open3d",
        "openai",
        "pydantic",
        "sam2",
        "sqlite3",
        "starlette",
        "torch",
        "transformers",
        "xgrammar",
    }
)


def module_name(path: Path) -> str:
    parts = path.relative_to(SOURCE).with_suffix("").parts
    return ".".join(parts[:-1] if parts[-1] == "__init__" else parts)


def imported_names(path: Path) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, f"{path} has a relative import"
            names.add(node.module or "")
            names.update(f"{node.module}.{alias.name}" for alias in node.names)
    return names


IMPORTS = {module_name(p): imported_names(p) for p in SOURCE.rglob("*.py")}


def within(name: str, *packages: str) -> bool:
    return any(name == p or name.startswith(f"{p}.") for p in packages)


def project_imports(package: str) -> set[tuple[str, str]]:
    return {
        (module, name)
        for module, names in IMPORTS.items()
        if within(module, package)
        for name in names
        if name in IMPORTS
    }


@pytest.mark.parametrize("package", ["domain", "application", "infrastructure", "presentation"])
def test_the_packages_are_found(package: str) -> None:
    assert project_imports(f"scenetiq.{package}")


@pytest.mark.parametrize(
    ("package", "allowed"),
    [
        ("scenetiq.domain", ("scenetiq.domain",)),
        ("scenetiq.application", ("scenetiq.domain", "scenetiq.application")),
        (
            "scenetiq.presentation",
            (
                "scenetiq.domain",
                "scenetiq.application",
                "scenetiq.presentation",
                "scenetiq.config",
            ),
        ),
        ("scenetiq.config", ()),
        (
            "scenetiq_eval",
            ("scenetiq.domain", "scenetiq.application", "scenetiq_eval"),
        ),
    ],
)
def test_a_package_imports_only_what_it_may(package: str, allowed: tuple[str, ...]) -> None:
    assert {i for i in project_imports(package) if not within(i[1], *allowed)} == set()


@pytest.mark.parametrize("layer", ["reconstruction", "perception", "grounding"])
def test_a_layer_imports_no_other_layer(layer: str) -> None:
    own = f"scenetiq.application.{layer}"
    allowed = ("scenetiq.domain", "scenetiq.application.errors", own)
    assert {i for i in project_imports(own) if not within(i[1], *allowed)} == set()


def test_infrastructure_reaches_application_only_through_ports_and_errors() -> None:
    outside = {
        (module, name)
        for module, name in project_imports("scenetiq.infrastructure")
        if not within(name, "scenetiq.domain", "scenetiq.infrastructure")
        and not (within(name, "scenetiq.application") and name.endswith((".ports", ".errors")))
    }
    assert outside == set()


def test_the_app_never_imports_the_evaluation() -> None:
    assert project_imports("scenetiq_eval")
    assert {i for i in project_imports("scenetiq") if within(i[1], "scenetiq_eval")} == set()


def test_only_bootstrap_builds_the_model_adapters() -> None:
    users = {
        module
        for module, names in IMPORTS.items()
        if not within(module, "scenetiq.infrastructure")
        and any(within(name, "scenetiq.infrastructure.models") for name in names)
    }
    assert users == {"scenetiq.bootstrap"}


@pytest.mark.parametrize("package", ["scenetiq.domain", "scenetiq.application"])
def test_the_core_imports_no_framework(package: str) -> None:
    used = {
        (module, name)
        for module, names in IMPORTS.items()
        if within(module, package)
        for name in names
        if name.split(".")[0] in FRAMEWORKS
    }
    assert used == set()
