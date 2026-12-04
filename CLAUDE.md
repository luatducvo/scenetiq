SceneTIQ turns uncalibrated photos into a 3D Reconstruction split into Instances that free-text Queries can find; the GPU backend runs on a GPU runtime, the React viewer runs in the browser.

## Commands

```bash
uv run pre-commit install         # once per clone

# checks
uv run ruff check . && uv run ruff format --check .
uv run ty check
uv run pytest
bun run --cwd frontend format:check && bun run --cwd frontend lint && bun run --cwd frontend typecheck && bun run --cwd frontend build

# after an API change
uv run python scripts/export_openapi.py && bun run --cwd frontend generate:api
```

## Every task

- The source is the record of design decisions; [docs/ADRs/](docs/ADRs/) keeps a short note (cause, fix, before and after) for the important ones.
- Write no comments and no docstrings (Python `#` and docstrings, TypeScript `//`, `/* */` and JSDoc, CSS `/* */`); only `src/scenetiq/vendor/` and the generated `frontend/src/api-schema.ts` keep theirs.
- After an important change (behaviour users see, the API, ranking, a storage format), ask the owner whether to record it in `docs/ADRs/` as the next numbered file.
- Done means: every check above passes (frontend ones when `frontend/` changed), and any new non-obvious constraint is recorded in this file (never what the code already says).

## Before working in an area, read its file

- [Purpose](docs/agents/purpose.md): what the research claims, which code is the contribution, what the evaluation must show.
- [Dependencies](docs/agents/dependencies.md): `pyproject.toml`, `uv.lock`, the `gpu` extra, DA3, SAM2, `xgrammar`/`transformers` pins, `src/scenetiq/vendor/`.
- [Models](docs/agents/models.md): GPU memory, resident models and their locks, schema-forced generation.
- [Pipeline](docs/agents/pipeline.md): any Model Pipeline stage, from fusion to Captioning.
- [Queries](docs/agents/queries.md): Query ranking, the Query parser, Relations, stored embeddings.
- [API](docs/agents/api.md): routes or their request and response models.
- [Frontend](docs/agents/frontend.md): `frontend/` tooling and dependencies.
- [Deployment](docs/agents/deployment.md): `notebooks/`, the GPU runtime, the tunnel.
- [Settings](docs/agents/settings.md): `scenetiq.config`, `main.py`, logging.
- [Tests](docs/agents/testing.md): `tests/`, the fakes, what a unit test may touch.
