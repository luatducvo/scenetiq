# Settings and the entry point

- `scenetiq.main:build_app` is the uvicorn factory; `main.py` builds the shared models, wires the routers and owns the app lifespan.
- `scenetiq.config.Settings` holds only what the owner sets: the token (`SCENETIQ_TOKEN`) and the keys of `SCENETIQ_CONFIG`, including `reconstruction` and `perception`, which name the layer implementations (see [Pipeline](pipeline.md)); `Settings` checks the names against `RECONSTRUCTION_METHODS` and `PERCEPTION_METHODS`. Model ids and tuning values are private constants in the module that uses them; promote one to `Settings` only when the owner asks to set it.
- Logging is loguru, configured once by `scenetiq.log.configure_logging` from `build_app` only, so `create_app` in a script or test leaves global logging alone. It also routes stdlib `logging` (uvicorn, libraries) into loguru; `uvicorn.access` stays at WARNING because the viewer polls `/jobs/{id}`.
- Sinks keep `diagnose=False`: loguru's diagnose prints local values in tracebacks, which can leak `SCENETIQ_TOKEN`.
- The level comes from `LOGURU_LEVEL` (default INFO), not `Settings`. Log system failures and Pipeline progress; never log Query text.
- Stage progress goes through `JobReporter.progress(total)`, which also checks for cancel: about ten INFO lines per Stage, each step at DEBUG.
