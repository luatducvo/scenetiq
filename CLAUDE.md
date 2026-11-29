SceneTIQ turns uncalibrated photos into a 3D Reconstruction split into Instances that free-text Queries can find; the GPU backend runs on a GPU runtime, the React viewer runs in the browser.

Python 3.13 on **uv**; `frontend/` is React + Vite + TS on **Bun** (no Node or npm). Nothing has run end to end on a GPU yet.

## Commands

```bash
uv run pre-commit install         # once per clone

# checks
uv run ruff check . && uv run ruff format --check .
uv run ty check
bun run --cwd frontend format:check && bun run --cwd frontend lint && bun run --cwd frontend typecheck && bun run --cwd frontend build

# after an API change
uv run python scripts/export_openapi.py && bun run --cwd frontend generate:api
```

## Every task

- Name things with the `GLOSSARY.md` terms and steer clear of its *Avoid* list.
- `docs/adr/` binds. When a change contradicts an ADR, name the ADR and wait for the owner's OK; then update or supersede it in the same change.
- Import `torch`, `open3d`, `sam2`, `transformers`, `xgrammar` and `depth_anything_3` only inside functions, so the package imports on CPU.
- The `ruff-pre-commit` and `ty-pre-commit` revs match the ruff and ty versions in `uv.lock`; move them together.
- Comments are `#` lines that give a non-obvious *why*; write no docstrings (outside `src/scenetiq/vendor/`).
- Done means: every check above passes (frontend ones when `frontend/` changed), and any new non-obvious constraint is recorded in this file (never what the code already says).

## Before working in an area, read its file

- [Dependencies](docs/agents/dependencies.md): `pyproject.toml`, `uv.lock`, the `gpu` extra, DA3, SAM2, `xgrammar`/`transformers` pins, `src/scenetiq/vendor/`.
- [Models](docs/agents/models.md): GPU memory, resident models and their locks, schema-forced generation.
- [Pipeline](docs/agents/pipeline.md): any Model Pipeline stage, from fusion to Captioning.
- [Queries](docs/agents/queries.md): Query ranking, the Query parser, Relations, stored embeddings.
- [API](docs/agents/api.md): routes or their request and response models.
- [Frontend](docs/agents/frontend.md): `frontend/` tooling and dependencies.
- [Deployment](docs/agents/deployment.md): the notebook, `scenetiq.config` settings, logging.

Skills: issues live in `.scratch/<feature>/` ([issue tracker](docs/agents/issue-tracker.md), [triage labels](docs/agents/triage-labels.md)); domain docs are `GLOSSARY.md` and `docs/adr/` ([domain](docs/agents/domain.md)).
