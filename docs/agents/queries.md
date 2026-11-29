# Queries

- Stored Scenes keep the embeddings of the models that built them: changing `siglip.model_id` or `caption_embedding.model_id` ranks older Scenes wrongly, without an error.
- SigLIP2 text is truncated explicitly (`truncation=True, max_length=64`): `SiglipProcessor` does not truncate. The parser gets the Query whole.
- The parser raises `QueryParseError` only for an unusable reply, answered as a plain Query; a model or CUDA failure fails the request. Its generation rules: [Models](models.md#schema-forced-generation).
- Route on the parsed Query, never on keywords.
- Relation scores stay in [0, 1] and relative to the Scene extent; candidate margins apply only to Queries with a Relation and always leave a candidate; `query_score_ratio` never cuts a spatial Query's phrase rankings.
- The ranking and spatial defaults named in ADR 0006 and ADR 0007 are guesses that nothing measures.
