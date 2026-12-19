# Models on the GPU

- DA3 and SAM2 leave the GPU when their stage ends, also on failure. SigLIP2, Qwen3-Embedding and Qwen3-VL stay resident (measured 20.9 GB loaded), built once in `bootstrap.build_models` and shared by the Pipeline and the API; their weights load on first use (see [API](api.md)).
- Each resident model sits behind a `ResidentModel` with a move function; `ResidentModelPool.parked()`, which `ModelPipeline` gets as its `ModelParking` port, frees unused GPU memory, then moves the loaded ones to the CPU for Reconstruction and Perception and back afterwards, also on failure: with them on the GPU, DA3 on 80 Views peaked at 37.3 GB and failed on 6 of 10 ScanNet++ scenes on a 40 GB A100. Parking holds each model's lock, so a Query waits until Perception ends. `run_gpu.py` parks around the same two layers.
- Resident model use takes a lock, because Queries and the job run on different threads; each lock is held per call through `ResidentModel.use()` and is not re-entrant.
- A stage's output holds only CPU data. Nothing checks the View count against GPU memory: DA3 takes every View in one pass.

## Qwen3-VL through OpenRouter

- `vlm_backend` (`Settings`, or `run_gpu.py --vlm`) picks what implements `SchemaGenerator`: `local` (`Qwen3VL`, the default) or `openrouter` (`OpenRouterGenerator`, the same model over HTTP). Only Qwen3-VL can move: OpenRouter serves no DA3, GeoCalib, SAM2 or SigLIP2. Local stays the default until both are scored on the same scenes.
- Crops of the photos and the Query text leave the machine, so every request asks for `zdr` and `data_collection: deny`; `require_parameters` keeps out providers without JSON schemas and `bf16` keeps the local precision. Only one provider (Parasail) fitted on 19/12/2026, so there is no fallback.
- A failure is a `ModelServiceError` (503) that names only the status: the provider's message can quote the Query. For the same reason the `openai` and `httpx2` loggers stay at WARNING.
- OpenRouter can report an error inside a 200 reply, which the SDK does not retry; `OpenRouterGenerator` does. A provider may enforce a schema loosely, so the readers stay the second check. Parasail enforced `maxLength` and `enum` on 19/12/2026 but indents its JSON, so a reply costs more tokens than the local one: keep a margin when setting a token budget.
- `scripts/openrouter_probe.py` checks schemas, Captions, parsing, labels and reranking on a public photo (from `.repos/Depth-Anything-3`) and prints the cost; it needs `OPENROUTER_API_KEY` and spends credits.

## Schema-forced generation

Captioning, the Query parser, the label matcher and the reranker:

- Build a new xgrammar `LogitsProcessor` per `generate` and reuse the compiled grammar.
- Size its vocabulary by the model's output layer, not the tokenizer.
- Compile grammars with `any_whitespace=False`: the default allows unbounded whitespace between JSON tokens, so no token budget could cover it.
- `CAPTION_MAX_NEW_TOKENS` is derived from `CAPTION_SCHEMA`'s length limits (12 tokens per character, an escaped surrogate pair) so a Caption reply always closes; recompute it, never hard-code it, when the schema changes.
- Do not add `pattern` to a string that has `minLength`/`maxLength`: xgrammar 0.2.8 then ignores the length limits.
- Keep `parse_caption`, `read_parsed_query` and `read_matching_labels` as second checks: a reply can be cut off at `max_new_tokens`.
- The label matcher's schema is an enum of the Scene's names, so it compiles one grammar per distinct name list; its token budget comes from the names' JSON length. Each name it picks is then confirmed by a yes/no question (`CONFIRM_SCHEMA`): on its own, Qwen3-VL picked an unrelated name (mostly "office chair") for most kinds the Scene lacked.
- `Qwen3VL` only generates: the Caption prompt and schema are in `VLMCaptioner`, the others with their own reader. Every reader takes the JSON object from a reply with `grounding.json_reply.read_json_object`.
- Batches go through `Qwen3VL.generate_many` (one xgrammar matcher per row, the tokenizer pads on the left): Captioning sends `CAPTION_BATCH_SIZE` (32) Instances at once, `VLMQueryParser.parse_many` 32 Queries, the label matcher its confirmations. A batch that runs out of GPU memory is halved and retried, and that schema keeps the smaller batch for the rest of the process; one item that does not fit fails. Greedy replies in a batch can differ slightly from one-at-a-time replies because of padding. At 8 Instances per batch Captioning peaked at 21.9 GB with every resident model loaded.
- `GenerationStats` (prompt and new tokens, prefill and total seconds) reaches the job notes and `timings.json`; read it before changing the batch size or the Caption schema.
