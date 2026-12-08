# Queries

- Stored Scenes keep the embeddings of the models that built them: changing the SigLIP2 or Qwen3-Embedding model id ranks older Scenes wrongly, without an error.
- SigLIP2 text is truncated explicitly (`truncation=True, max_length=64`): `SiglipProcessor` does not truncate. The parser gets the Query whole.
- The parser raises `QueryParseError` only for an unusable reply, answered as a plain Query; a model or CUDA failure fails the request. Its generation rules: [Models](models.md#schema-forced-generation). Its prompt examples must stay valid replies (a test reads them).
- Route on the parsed Query, never on keywords.
- Every Instance has a Caption, so every Query ranks image and Caption scores together.
- The label gate decides relevance: an object whose parse names `categories` keeps only Instances whose Caption name or synonym fits one (`label_fits`: same words joined, or same head noun with every category word), target and Anchors alike. Only when no label fits does Qwen3-VL pick from the Scene's names (`VLMLabelMatcher`); nothing fitting means an empty answer. An object without categories keeps every Instance but walls, floors and ceilings. Never let a raw image or Caption score decide relevance: their ranges for right, wrong and absent objects overlap.
- Phrase scores run from the Scene's lowest fused score (0) to the best kept Instance (1), times `INEXACT_LABEL_FACTOR` for labels that only share the head noun or came from the matcher.
- A Query has no `top_k`. A plain Query returns every Instance the gate keeps when it names a kind; without a kind the score ratio cuts it.
- A spatial Query scores `Relation × phrase(target)^α × Π phrase(Anchor)^β` (`TARGET_PHRASE_EXPONENT`, `ANCHOR_PHRASE_EXPONENT`), so Anchors are chosen by both. Relation scores stay in [0, 1] and relative to the Scene extent. Targets without a kind are cut by phrase score first; Anchors keep the per-object cap and candidate margins. An object with no candidate empties the answer; a best score of 0 answers the target as a plain Query.
- left/right/in front of/behind use `QueryIn.viewer` (the viewer camera's position and forward, in Reconstruction coordinates, up is −y); without one they are dropped and named in `unsupported`. `inside` is the share of the subject's box inside the Anchor's box. Size orderings use the Instance's point count, falling back to box volume for Scenes stored before `point_count`; nearest/farthest break box-gap ties by centre distance.
- `unsupported` never holds the whole Query, an object phrase or the words of a stated Relation (`clean_unsupported`).
- Parses and label matches are cached in memory by their input; a parser prompt change needs a backend restart.
- The ranking and spatial constants (score ratio, phrase exponents, label factor, Relation score ratio, Relation falloff and margins) are guesses until `scripts/scannetpp_eval/replay.py` measures them.
