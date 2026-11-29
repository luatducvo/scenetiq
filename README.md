# SceneTIQ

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

The frontend needs a running backend to process Scenes. See `notebooks/` for GPU runtime setup.
