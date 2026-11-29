# Dependencies and the GPU stack

- The stack is the `gpu` extra, locked in `uv.lock`; `uv sync` does not select it. Run `uv sync` only locally: on the GPU runtime the lock's torch would replace the runtime's CUDA build. `install_packages` exports the lock (`--frozen`) without the torch family and holds the runtime's `torch` and `torchvision` only (its full freeze pins a clashing `transformers`). Rerun `uv lock` after changing the extra.
- DA3 comes from our fork pinned by commit (ADR 0001); its `requires-python <3.14` caps ours. Leave `xformers` out: its wheels pin a torch. DA3 from the fork on numpy 2 without xformers is a guess until the Model Pipeline runs on the GPU runtime.
- SAM2 only from Meta's GitHub (PyPI `sam2` is a third-party upload). Its metadata in `[[tool.uv.dependency-metadata]]` must follow `setup.py` when the pin moves. It builds with `SAM2_BUILD_CUDA=0` and `--no-build-isolation-package sam-2` on the command line, since the notebook does not run uv from the checkout; `sam2._C` is unused.
- `xgrammar` and `transformers` are pinned together; before moving either, check on the GPU runtime that `torch.__version__` stays the same.
- `src/scenetiq/vendor/` (excluded from ruff and ty): each directory has `LICENSE` and `PROVENANCE.md` recording every local change; wrappers live outside it.
