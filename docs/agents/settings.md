# Settings and the entry point

- `scenetiq.main:build_app` is the uvicorn factory; `bootstrap.py` builds the shared models and stores, `main.py` wires the routers and the error handlers and owns the app lifespan.
- `scenetiq.config.Settings` holds only what the owner sets: the token (`SCENETIQ_TOKEN`), the OpenRouter key (`OPENROUTER_API_KEY`, needed only with `vlm_backend` `openrouter`) and the keys of `SCENETIQ_CONFIG`; a secret in `SCENETIQ_CONFIG` is refused. `.env.example` lists every secret outside `frontend/` (which has its own), whoever reads it: add a new one there in the same commit. The code never reads `.env` itself; `uv run --env-file .env` does. Model ids and tuning values are private constants in the module that uses them; promote one to `Settings` only when the owner asks to set it.
- Logging is loguru, configured once by `scenetiq.infrastructure.logging_setup.configure_logging` from `build_app` only, so `create_app` in a script or test leaves global logging alone. It also routes stdlib `logging` (uvicorn, libraries) into loguru; `uvicorn.access` stays at WARNING because the viewer polls `/jobs/{id}`.
- Sinks keep `diagnose=False`: loguru's diagnose prints local values in tracebacks, which can leak `SCENETIQ_TOKEN`.
- The level comes from `LOGURU_LEVEL` (default INFO), not `Settings`. Log system failures and Pipeline progress; never log Query text.
- Stage progress goes through `JobReporter.progress(total)`, which also checks for cancel: about ten INFO lines per Stage, each step at DEBUG.
