# Deployment

- Deployment is `notebooks/gpu_server.ipynb` only. It runs on any Jupyter GPU runtime, so it uses the standard library and no platform API except the secret lookups (environment, Colab, Kaggle, then a prompt). It keeps one short intro markdown cell; code cells follow the no-comment rule and each prints one line when it succeeds.
- The clone must not be named `scenetiq`: the runtime's working directory is on `sys.path` and would shadow the package as an empty namespace.
- `scenetiq.config` stays standard-library only: the notebook imports it from the clone to check `CONFIG` before installing anything.
- A runtime's own `torch` and `torchvision` are held as constraints; a machine without `torch` gets the locked ones first, because SAM2 builds without isolation against the installed `torch`.
- The frontend reaches the backend through a Cloudflare named tunnel, so its hostname survives runtime restarts. Cloudflare refuses large request bodies (a 105 MB POST got a 413), which is why a Capture is uploaded one View per request.
- Scenes, SQLite and `logs/` live on the runtime's local disk and are lost with it. Restarting the backend marks an in-flight job failed.
- `nbstripout` runs in pre-commit: notebook outputs can hold tokens, hostnames and logs.
