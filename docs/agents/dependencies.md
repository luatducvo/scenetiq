# Dependencies and the GPU stack

- The stack is the `gpu` extra, locked in `uv.lock`; `uv sync` does not select it. Rerun `uv lock` after changing the extra.
- On a GPU runtime keep its own CUDA build of `torch` and `torchvision`: installing the lock's torch would replace it. The notebook also leaves torch's own requirements out of the export (the lock's torch 2.15 allows `setuptools` 84, Kaggle's torch 2.11 needs `<82`).
- DA3 comes from our fork pinned by commit: upstream caps `requires-python <=3.13` and `numpy<2`. Its `requires-python <3.14` caps ours. Leave `xformers` out: its wheels pin a torch.
- SAM2 only from Meta's GitHub (PyPI `sam2` is a third-party upload). Its metadata in `[[tool.uv.dependency-metadata]]` must follow `setup.py` when the pin moves. It builds with `SAM2_BUILD_CUDA=0` and `--no-build-isolation-package sam-2`; `sam2._C` is unused.
- `xgrammar` and `transformers` are pinned together; before moving either, check on the GPU runtime that `torch.__version__` stays the same.
- `openai` is only the HTTP client for OpenRouter (`infrastructure/models/openrouter_client.py`); nothing is sent to OpenAI. It is a base dependency, so the adapter is tested without the `gpu` extra.
- `open3d` stays in the extra for the RANSAC planes of Aligning.
- `.repos/` holds third-party source, kept as published: pre-commit, ruff and ty all exclude it, so do not reformat or fix it here. Depth-Anything-3 carries a submodule (`salad`), so the root `.gitmodules` declares it, or the cleanup step of `actions/checkout` fails with git exit code 128; `update = none` keeps it from being downloaded.
- The project installs two packages, `scenetiq` and `scenetiq_eval`, both named in `tool.uv.build-backend.module-name`; a package missing from that list is left out of the wheel.
