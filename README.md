<h1 align="center"><img src="docs/assets/logo.svg" alt="SceneTIQ" width="520"></h1>

SceneTIQ reconstructs a static 3D scene from uncalibrated photos. Its point cloud is split into Instances that users can find with free-text Queries, such as “red chair” or “box on the shelf.”

## Technology

- **Backend:** Python, FastAPI
- **Frontend:** React, TypeScript and Vite

## Local development

Requires [uv](https://docs.astral.sh/uv/) and [Bun](https://bun.sh/).

```bash
uv sync
bun install --cwd frontend
bun run --cwd frontend dev
```

The frontend needs a running backend to process Scenes. The backend runs on a GPU machine with the `gpu` extra installed:

```bash
SCENETIQ_TOKEN=... uv run uvicorn --factory scenetiq.main:build_app
```
