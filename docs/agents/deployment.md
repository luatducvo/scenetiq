# Deployment and configuration

- Deployment is the notebook in `notebooks/` only; its logic belongs in `scenetiq.deployment`.
- `scenetiq.deployment`, `scenetiq.config` and `scenetiq.api.progress` use only the standard library: the notebook imports them before installing anything, so `scenetiq/__init__.py` and `scenetiq/api/__init__.py` stay empty.
- Logs go to stdout only. `src/scenetiq/deployment/logging.json` decides what reaches it, so anything the owner must see goes through a logger it lets through.
- `scenetiq.config` holds only what the owner sets from the notebook (through `SCENETIQ_CONFIG`; only the token travels separately). Model ids and tuning values are private constants in the module that uses them; promote one to `Settings` only when the owner asks to set it.
