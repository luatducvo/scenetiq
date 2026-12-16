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

- Write no comments and no docstrings (Python `#` and docstrings, TypeScript `//`, `/* */` and JSDoc, CSS `/* */`); only the generated `frontend/src/api-schema.ts` keeps its own.
- Architecture names are fixed and name a role, never a technology: the layers (`ReconstructionLayer`, `PerceptionLayer`, `GroundingLayer`), the `Stage` values, the contracts between layers (`SceneGeometry`, `FusedGeometry`, `InstanceMap`, `GroundedScene`, the Protocols) and the evaluation run names (`photos`, `gt`, `gt-mesh`, `gt-instances`). Swapping a model or method changes an adapter or helper module (`DA3Reconstructor`, `SAM2Masker`, `mask_clustering`), which may carry the technology name; docs write a Stage as "Stage — technology" (Fusing — depth point cloud).
- Never change anything under `.repos/`: it is third-party source kept as published, for reading only. Do not edit, format, lint-fix, add or delete files there, and do not run a tool that rewrites them; put the change in our own code or in the fork instead. Only the user updates it, through `git subtree`.
- Keep `docs/agents/` in step with the code, in the same commit: when a change makes a rule in an area's file wrong, removes what it names, or adds a rule the code cannot show (a constraint, a pin, a reason), update that file. A change to behaviour that `docs/technical/` describes (layers and their stages, Queries, API, evaluation) updates both `technical-report-vi.md` and `technical-report-en.md`.

## Before working in an area, read its file

- [Overview](docs/agents/overview.md): read first in every task: request flow, package map, the three layers and their contracts, the Scene directory, rules shared by all layers.
- [Reconstruction](docs/agents/reconstruction.md): `scenetiq.reconstruction`: DA3, depth point cloud, gravity alignment, `SceneGeometry`.
- [Perception](docs/agents/perception.md): `scenetiq.perception`: SAM2 masks, MaskClustering, Instance confidence.
- [Grounding](docs/agents/grounding.md): `scenetiq.grounding`: Instance embeddings and Captioning.
- [Queries](docs/agents/queries.md): `scenetiq.grounding.query`: ranking, the Query parser, Relations, stored embeddings.
- [Models](docs/agents/models.md): GPU memory, resident models and their locks, schema-forced generation.
- [API](docs/agents/api.md): routes or their request and response models.
- [Frontend](docs/agents/frontend.md): `frontend/` tooling and dependencies.
- [Deployment](docs/agents/deployment.md): `notebooks/`, the GPU runtime, the tunnel.
- [Settings](docs/agents/settings.md): `scenetiq.config`, `main.py`, logging.
- [Dependencies](docs/agents/dependencies.md): `pyproject.toml`, `uv.lock`, the `gpu` extra, DA3, SAM2, `xgrammar`/`transformers` pins.
- [Evaluation](docs/agents/evaluation.md): `src/scenetiq/evaluation/`, `scripts/scannetpp_eval/`, the ScanNet++ data, runs and metrics; [ScanRefer and Nr3D](docs/agents/evaluation-referit.md) for `prepare_referit.py`, `referit`, `eval_referit.py`.
- [Tests](docs/agents/testing.md): `tests/`, the fakes, what a unit test may touch.
