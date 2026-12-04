import argparse
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FRONTEND = ROOT / "frontend"

# Never walked: the environments themselves, database and git internals.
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
    if not targets:
        print("Nothing to clean.")
        return
    for path in targets:
        print(("would delete " if args.dry_run else "deleting ") + str(path.relative_to(ROOT)))
        if not args.dry_run:
            remove(path)
    print(f"{len(targets)} {'found' if args.dry_run else 'deleted'}.")


if __name__ == "__main__":
    main()
