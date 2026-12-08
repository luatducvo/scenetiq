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
Open `notebooks/gpu_server.ipynb` on a GPU runtime:

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/luatducvo/scenetiq/blob/main/notebooks/gpu_server.ipynb)
[![Open in Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/luatducvo/scenetiq/blob/main/notebooks/gpu_server.ipynb)

## Documentation

- [Technical report](docs/technical/technical-report.md) and [deep dive](docs/technical/technical-deep-dive.md) (Vietnamese): architecture, algorithms, diagrams.
- [ScanNet++ evaluation on Colab](docs/guides/scannetpp-evaluation-colab.md) (Vietnamese).
- [Agent rules](docs/agents/): per-area rules for working on the code, listed in [CLAUDE.md](CLAUDE.md).
- [Thesis](docs/thesis/README.md): SCRUM documents and defense material.
