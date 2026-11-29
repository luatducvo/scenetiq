# SceneTIQ

Turns uncalibrated photos of a static scene into a metric 3D point cloud split into objects (Instances) that free-text Queries can find, such as "red chair" or "the box on the shelf". The GPU backend runs on a GPU runtime; the React viewer runs locally.

> The GPU Pipeline has not been run end to end yet.

## Layout

| Path | What |
|---|---|
| `src/scenetiq/domain/` | The vocabulary: Scene types, parsed Queries, and the Ports the API depends on |
| `src/scenetiq/api/` | HTTP API, job runner, progress lines |
| `src/scenetiq/storage/` | Scene records (SQLite) and Reconstruction files |
| `src/scenetiq/query/` | Query ranking, the Query parser, the spatial solver |
| `src/scenetiq/pipeline/` | The Model Pipeline: `stages/` (DA3 → TSDF fusion → gravity alignment → SAM2 + MV3DIS → SigLIP2 + Qwen3-VL Captions) and `models/` (the resident models shared with Queries) |
| `src/scenetiq/deployment/` | The GPU runtime notebook's helpers |
| `src/scenetiq/config.py`, `server.py` | Every setting and its default; wiring the Ports into the app |
| `frontend/` | React + Vite + TypeScript viewer |
| `notebooks/` | Starts the backend on a GPU runtime |
| `scripts/export_openapi.py` | Writes the API's OpenAPI schema to `frontend/openapi.json` |
| `GLOSSARY.md`, `docs/adr/` | Domain terms and design decisions |

## Local development

Needs [uv](https://docs.astral.sh/uv/) and [Bun](https://bun.sh/) (no Node.js). The frontend builds on its own: its API types come from the committed `frontend/openapi.json`, so no backend is needed to build it. To use it, point it at a backend on a GPU runtime (see below).

```bash
uv sync
uv run pre-commit install                   # file checks, codespell, pyproject-fmt, ruff, ty, uv lock, bun fmt, ESLint, bun check, bun.lock and API schema drift on every commit

cp frontend/.env.example frontend/.env      # then fill in the tunnel URL and token
bun install --cwd frontend
bun run --cwd frontend dev                  # http://localhost:3000
```

After changing a route or its models, regenerate the schema and the frontend types:

```bash
uv run python scripts/export_openapi.py && bun run --cwd frontend generate:api
```

Checks:

```bash
uv run ruff check . && uv run ruff format --check .
uv run ty check
bun run --cwd frontend format:check && bun run --cwd frontend lint && bun run --cwd frontend typecheck && bun run --cwd frontend build
```

## Running on a GPU

1. Create a Cloudflare named tunnel (Zero Trust → Networks → Tunnels) with a public hostname pointing to `http://localhost:8001`.
2. Add two secrets to the runtime: `SCENETIQ_TOKEN` (any long random string) and `CLOUDFLARE_TUNNEL_TOKEN`.
3. Open the notebook in `notebooks/` on a GPU runtime. It clones `main`, so the repo must be public.
4. Edit `CONFIG` in the first cell (every key is in `src/scenetiq/config.py`), then run all cells.
5. Point `frontend/.env` at `https://<tunnel hostname>` with your `SCENETIQ_TOKEN`, and restart `bun run dev`.

Scenes live on the runtime's disk and are lost when it disconnects. The first real job downloads about 15 GB of weights. Vite bakes the token into the bundle, so never host a build publicly.

## License

DA3 Nested weights are CC BY-NC 4.0 (ADR 0001), so SceneTIQ is for non-commercial use only.
