import argparse
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FRONTEND = ROOT / "frontend"

SKIP_DIRS = {".venv", "venv", "env", "node_modules", ".git", "database"}
PYTHON_DIR_NAMES = {"__pycache__", ".ipynb_checkpoints"}
PYTHON_ROOT_DIRS = [".ruff_cache", ".pytest_cache", ".mypy_cache", ".pyright", "build", "htmlcov"]
PYTHON_FILE_SUFFIXES = {".pyc", ".pyo"}
FRONTEND_DIRS = [
    "dist",
    "dist-ssr",
    "node_modules/.vite",
    "node_modules/.vite-temp",
    "node_modules/.tmp",
]


def walk_python(root: Path) -> list[Path]:
    found: list[Path] = []
    for entry in root.iterdir():
        if entry.is_symlink():
            continue
        if entry.is_dir():
            if entry.name in SKIP_DIRS:
                continue
            if entry.name in PYTHON_DIR_NAMES or entry.name.endswith(".egg-info"):
                found.append(entry)
            else:
                found.extend(walk_python(entry))
        elif entry.suffix in PYTHON_FILE_SUFFIXES:
            found.append(entry)
    return found


def collect(python: bool, frontend: bool, node_modules: bool) -> list[Path]:
    targets: list[Path] = []
    if python:
        targets += [ROOT / name for name in PYTHON_ROOT_DIRS]
        targets += walk_python(ROOT)
    if frontend:
        targets += [FRONTEND / name for name in FRONTEND_DIRS]
        targets += FRONTEND.glob("*.tsbuildinfo")
        if node_modules:
            targets.append(FRONTEND / "node_modules")
    return [path for path in dict.fromkeys(targets) if path.exists()]


def remove(path: Path) -> None:
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path)
    else:
        path.unlink()


def empty_directories_to_remove(targets: list[Path], root: Path) -> list[Path]:
    candidates: set[Path] = set()
    pending = [root]
    while pending:
        directory = pending.pop()
        for child in directory.iterdir():
            if child.is_symlink() or not child.is_dir():
                continue
            if child.name in SKIP_DIRS or child.name == ".repos":
                continue
            candidates.add(child)
            pending.append(child)

    for target in targets:
        parent = target.parent
        while parent != root:
            candidates.add(parent)
            parent = parent.parent

    empty: set[Path] = set()
    for directory in sorted(candidates, key=lambda path: len(path.parts), reverse=True):
        if not directory.is_dir() or directory.is_symlink():
            continue
        if any(directory == target or target in directory.parents for target in targets):
            continue
        children = list(directory.iterdir())
        if all(
            child in targets or any(target in child.parents for target in targets) or child in empty
            for child in children
        ):
            empty.add(directory)
    return sorted(empty, key=lambda path: len(path.parts), reverse=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Delete the Python and frontend caches of the project."
    )
    parser.add_argument("--python-only", action="store_true", help="clean only the Python caches")
    parser.add_argument(
        "--frontend-only", action="store_true", help="clean only the frontend caches"
    )
    parser.add_argument(
        "--node-modules", action="store_true", help="also delete frontend/node_modules"
    )
    parser.add_argument("--dry-run", action="store_true", help="list what would be deleted")
    args = parser.parse_args()
    if args.python_only and args.frontend_only:
        parser.error("--python-only and --frontend-only exclude each other")

    targets = collect(
        python=not args.frontend_only,
        frontend=not args.python_only,
        node_modules=args.node_modules,
    )
    empty_directories = empty_directories_to_remove(targets, ROOT)
    if not targets and not empty_directories:
        print("Nothing to clean.")
        return

    for path in targets:
        print(("would delete " if args.dry_run else "deleting ") + str(path.relative_to(ROOT)))
        if not args.dry_run:
            remove(path)
    for path in empty_directories:
        print(
            ("would delete empty directory " if args.dry_run else "deleting empty directory ")
            + str(path.relative_to(ROOT))
        )
        if not args.dry_run:
            path.rmdir()
    total = len(targets) + len(empty_directories)
    print(f"{total} {'found' if args.dry_run else 'deleted'}.")


if __name__ == "__main__":
    main()
