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

- Write no comments and no docstrings (Python `#` and docstrings, TypeScript `//`, `/* */` and JSDoc, CSS `/* */`); only `src/scenetiq/vendor/` and the generated `frontend/src/api-schema.ts` keep theirs.
- Keep `docs/agents/` in step with the code, in the same commit: when a change makes a rule in an area's file wrong, removes what it names, or adds a rule the code cannot show (a constraint, a pin, a reason), update that file. A change to behaviour that `docs/technical/` describes (layers and their stages, Queries, API, evaluation) updates those reports too.

## Before working in an area, read its file

- [Dependencies](docs/agents/dependencies.md): `pyproject.toml`, `uv.lock`, the `gpu` extra, DA3, SAM2, `xgrammar`/`transformers` pins, `src/scenetiq/vendor/`.
- [Models](docs/agents/models.md): GPU memory, resident models and their locks, schema-forced generation.
- [Pipeline](docs/agents/pipeline.md): the three layers, their contracts and `scenetiq.pipeline`; read it before any layer's file.
- [Reconstruction](docs/agents/reconstruction.md): `scenetiq.reconstruction`: DA3, fusion, gravity alignment, `SceneGeometry`.
- [Perception](docs/agents/perception.md): `scenetiq.perception`: superpoints, SAM2 masks, MV3DIS merging, Instance confidence.
- [Understanding](docs/agents/understanding.md): `scenetiq.understanding`: Instance embeddings and Captioning.
- [Queries](docs/agents/queries.md): `scenetiq.understanding.query`: ranking, the Query parser, Relations, stored embeddings.
- [API](docs/agents/api.md): routes or their request and response models.
- [Frontend](docs/agents/frontend.md): `frontend/` tooling and dependencies.
- [Deployment](docs/agents/deployment.md): `notebooks/`, the GPU runtime, the tunnel.
- [Settings](docs/agents/settings.md): `scenetiq.config`, `main.py`, logging.
- [Evaluation](docs/agents/evaluation.md): `src/scenetiq/evaluation/`, `scripts/scannetpp_eval/`, the ScanNet++ data and its metrics.
- [Tests](docs/agents/testing.md): `tests/`, the fakes, what a unit test may touch.
