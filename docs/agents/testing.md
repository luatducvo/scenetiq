# Tests

- `tests/unit/` holds pure logic only: no filesystem, SQLite, threads, FastAPI, `open3d` or `torch`. A test that needs one of them belongs to another layer beside `unit/`. `cluster_masks` is the exception: it spreads pure work over threads, and its result does not depend on them.
- `tests/integration/` drives the API over HTTP on a temporary storage root with fake models, and checks replies and stored files, never internals. Starlette's `TestClient` needs `httpx2`; with `httpx` it warns, which fails the run.
- The OpenRouter tests in `tests/integration/` sit there because `run_concurrently` uses threads. OpenRouter tests answer through `httpx2.MockTransport` (`tests/support/openrouter.py`) and never reach the network.
- Tests never load a model or download weights. Models are reached through the Protocols their consumers declare, and `bootstrap.build_models` is the only place that builds the real ones; the fakes in `tests/support/fakes.py` follow those Protocols so `ty` checks them.
- CI (`.github/workflows/ci.yml`) runs `pre-commit run --all-files` on Linux, so every hook must run there, and `pytest` on Python 3.13 without the `gpu` extra.
- Warnings fail the run (`filterwarnings = ["error"]`): fix the cause or filter that one warning in the test.
- `tests/architecture/` reads the imports in `src/` and fails when a package imports one it may not. A new package or layer gets its rule there; fix a failing rule by moving the code or adding a port, not by widening the rule.
