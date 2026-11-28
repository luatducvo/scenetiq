# Tests are unit, integration and smoke

The checks split by what they need, one directory per layer under `tests/`. `tests/unit/` holds pure, model-free functions; `tests/integration/` drives the HTTP API through TestClient with the Stubs of `tests/stubs/` (ADR 0009). Both run on CPU, on every push. `tests/smoke/` runs the Model Pipeline and its models on one Capture on a GPU runtime and checks that the results are plausible (a metric point cloud, consistent Instances, a Query that lands on its object): pass or fail, not a measure of quality. `testpaths` lists only the two CPU layers, so `uv run pytest` never collects the smoke tests; `uv run pytest tests/smoke` runs them, and without CUDA they skip as a whole.

## Considered Options

- A `gpu` marker deselected by default in `addopts`: the boundary hid in a flag, and a forgotten marker pulled model loads into the CPU run. The directory boundary in `testpaths` needs no marker.
- The GPU suite in `evaluation/` at the root, beside a `scenetiq.evaluation` package that scored Queries against hand-labelled Instances: two things under one name, and the suite was a smoke test, not an evaluation. The scoring tool is gone; nothing measures the ranking defaults (ADR 0006).
- Testing the deployment code (subprocesses, a real uvicorn server, the tunnel): slow and tied to the GPU runtime's process table; the notebook is its check, so `scenetiq.deployment` has no tests.

## Consequences

- The smoke tests share their models across files through session fixtures; a test that loads a second copy of a model must free it before it returns.
- The smoke `conftest.py` skips only items under `tests/smoke/`: its collection hook sees every item, so `uv run pytest tests` still runs the CPU layers.
- Nothing on CPU checks `scenetiq.deployment`; a change there is verified by running the notebook.
