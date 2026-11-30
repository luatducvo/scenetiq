# Tests

- `tests/unit/` holds pure logic only: no filesystem, SQLite, threads, FastAPI, `open3d` or `torch`. A test that needs one of them starts a new layer beside `unit/`.
- Tests never load a model or download weights. Models are reached through the Protocols their consumers declare, and `main.build_models` is the only place that builds the real ones; the fakes in `tests/support/fakes.py` follow those Protocols so `ty` checks them.
- CI (`.github/workflows/ci.yml`) runs `pre-commit run --all-files` on Linux, so every hook must run there, and `pytest` on each Python that `requires-python` allows, without the `gpu` extra.
- Warnings fail the run (`filterwarnings = ["error"]`): fix the cause or filter that one warning in the test.
