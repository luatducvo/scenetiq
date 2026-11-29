# Settings and the entry point

- `scenetiq.main:build_app` is the uvicorn factory; `main.py` builds the shared models, wires the routers and owns the app lifespan.
- `scenetiq.config.Settings` holds only what the owner sets: the token (`SCENETIQ_TOKEN`) and the keys of `SCENETIQ_CONFIG`. Model ids and tuning values are private constants in the module that uses them; promote one to `Settings` only when the owner asks to set it.
- The codebase has no logging on purpose; it will be added later as one design, not line by line.
