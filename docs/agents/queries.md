# Queries

- Stored Scenes keep the embeddings of the models that built them: changing the SigLIP2 or Qwen3-Embedding model id ranks older Scenes wrongly, without an error.
- SigLIP2 text is truncated explicitly (`truncation=True, max_length=64`): `SiglipProcessor` does not truncate. The parser gets the Query whole.
- The parser raises `QueryParseError` only for an unusable reply, answered as a plain Query; a model or CUDA failure fails the request. Its generation rules: [Models](models.md#schema-forced-generation).
- Route on the parsed Query, never on keywords.
- Every Instance has a Caption, so every Query ranks image and Caption scores together and the name filter always runs.
- A Query has no `top_k`: it returns every relevant Instance, cut only by the name filter, the score ratio (plain Queries) and the Relation score ratio (spatial Queries). Why: [ADR 0001](../ADRs/0001-query-without-top-k.md).
- Relation scores stay in [0, 1] and relative to the Scene extent; a spatial Query ranks every target candidate the name filter keeps; candidate margins and the per-object cap apply only to Anchors and always leave a candidate; the score ratio never cuts a spatial Query's phrase rankings; a spatial Query whose best Relation score is 0 is answered as a plain Query.
- The ranking and spatial constants (score ratio, Relation score ratio, negative-Query threshold, Relation falloff and margins) are guesses that nothing measures.
