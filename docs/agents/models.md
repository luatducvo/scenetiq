# Models on the GPU

- DA3 and SAM2 leave the GPU when their stage ends, also on failure. SigLIP2, Qwen3-Embedding and Qwen3-VL stay resident (about 17 GB less for DA3 and SAM2), built once in `server.build_components` and shared by the Pipeline and the API; their weights load on first use (see [API](api.md)).
- Resident model loads take a lock, because Queries and the job run on different threads; Qwen3-VL's lock is held per generation through `ResidentModel.use()` and is not re-entrant.
- A stage's output holds only CPU data. Nothing checks the View count against GPU memory: DA3 takes every View in one pass.

## Schema-forced generation

Captioning and the Query parser:

- Build a new xgrammar `LogitsProcessor` per `generate` and reuse the compiled grammar.
- Size its vocabulary by the model's output layer, not the tokenizer.
- Keep `parse_caption` and `read_parsed_query` as second checks: a reply can be cut off at `max_new_tokens`.
