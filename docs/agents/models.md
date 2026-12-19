# Models

- DA3, GeoCalib and SAM2 are the only models on the GPU, because OpenRouter serves none of them. Each leaves it when its stage ends, also on failure, so nothing stays on the GPU between jobs. A stage's output holds only CPU data. Nothing checks the View count against GPU memory: DA3 takes every View in one pass.
- Every language and embedding model runs through OpenRouter, to keep GPU memory for those three; `bootstrap.build_models` builds the adapters once and the Pipeline and the API share them. They hold no state but the HTTP client, so they need no lock and a Query does not wait for a running job.

## OpenRouter

| Adapter | Model | Port |
| --- | --- | --- |
| `OpenRouterGenerator` | `qwen/qwen3-vl-8b-instruct` | `SchemaGenerator` |
| `OpenRouterImageTextEmbedder` | `cohere/embed-5-pro` | `ImageEncoder`, `TextEncoder` |
| `OpenRouterCaptionEmbedder` | `qwen/qwen3-embedding-8b` | `DocumentEncoder`, `CaptionEncoder` |

- Crops of the photos, the Captions and the Query text leave the machine, so every request asks for `zdr` and `data_collection: deny` (`PRIVATE_ROUTING`). This rules out `google/gemini-embedding-2`, which had no such endpoint on 19/12/2026.
- Generation also asks for `require_parameters`, which keeps out providers without JSON schemas, and `bf16`. Only one provider (Parasail) fitted on 19/12/2026, so there is no fallback.
- Caption embeddings ask for `bf16` because a Scene's vectors and a later Query's can come from different providers: the `bf16` ones agreed to a cosine of 0.9999, the one of unknown precision to 0.996.
- Images are embedded with `input_type` `search_document` and text with `search_query`: without them `embed-5-pro` found 4 of 9 crops of a sample photo, with them 8 of 9. Crops are shrunk to a long side of 512 before they are sent.
- A failure is a `ModelServiceError` (503) that names only the status: the provider's message can quote the Query. For the same reason the `openai` and `httpx2` loggers stay at WARNING.
- OpenRouter can report an error inside a 200 reply, which the SDK does not retry; `usable_reply` does. A provider may enforce a schema loosely, so the readers stay the second check. Parasail enforced `maxLength` and `enum` on 19/12/2026 but indents its JSON: keep a margin when setting a token budget.
- `run_concurrently` sends requests from threads and cancels the waiting ones when one fails. The limits were measured on 19/12/2026: generation sends 32 at once (from 32 on Parasail answers some with 429, which the SDK retries), embeddings 16 (32 batches of crops at once took three times as long as 16).
- `scripts/openrouter_probe.py` tries all three adapters on a public photo (from `.repos/Depth-Anything-3`) and prints the cost of generation; it needs `OPENROUTER_API_KEY` and spends credits.

## Schema-forced generation

Captioning, the Query parser, the label matcher and the reranker:

- `CAPTION_MAX_NEW_TOKENS` is derived from `CAPTION_SCHEMA`'s length limits (12 tokens per character, an escaped surrogate pair) so a Caption reply always closes; recompute it, never hard-code it, when the schema changes.
- Keep `parse_caption`, `read_parsed_query` and `read_matching_labels` as second checks: a reply can be cut off at `max_new_tokens`.
- The label matcher's schema is an enum of the Scene's names; its token budget comes from the names' JSON length. Each name it picks is then confirmed by a yes/no question (`CONFIRM_SCHEMA`): on its own, Qwen3-VL picked an unrelated name (mostly "office chair") for most kinds the Scene lacked.
- `OpenRouterGenerator` only generates: the Caption prompt and schema are in `VLMCaptioner`, the others with their own reader. Every reader takes the JSON object from a reply with `grounding.json_reply.read_json_object`.
- `generate_many` sends one request per item: Captioning passes `CAPTION_BATCH_SIZE` (128) Instances at once, since each batch waits for its slowest reply and a cancel waits for the batch, `VLMQueryParser.parse_many` 32 Queries, the label matcher its confirmations.
- `GenerationStats` (prompt and new tokens, seconds, cost) reaches the job notes and `timings.json`; read it before changing the batch size or the Caption schema. It does not count the embedding requests.
