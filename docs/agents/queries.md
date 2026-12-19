# Queries

`QueryAnswerer.answer` (`application/grounding/query/query_answerer.py`) parses the Query, gates and ranks each object, solves the Relations, then reranks. Route on the parsed Query, never on keywords.

## Parser

- `VLMQueryParser` turns a Vietnamese or English Query into a `ParsedQuery` with English phrases and `categories`. Its generation rules: [Models](models.md#schema-forced-generation). Its prompt examples must stay valid replies (a test reads them).
- It raises `QueryParseError` only for an unusable reply, answered as a plain Query of the whole text; a model or CUDA failure fails the request. `read_parsed_query` drops a constraint that names an unknown object, has the wrong Anchor count or uses its subject as Anchor, keeps the first of repeated ids and falls back to the first object for an unknown target.
- `unsupported` never holds the whole Query, an object phrase or the words of a stated Relation (`clean_unsupported`).
- Parses and label matches are cached in memory by their input, so a parser prompt change needs a backend restart. `parse_many` fills the parse cache in batches.

## Label gate and ranking

- The label gate decides relevance; raw image and Caption scores never do, because their ranges for right, wrong and absent objects overlap. An object whose parse names `categories` keeps only Instances whose Caption name or synonym fits one (`label_fits`: same words joined, or same head noun with every category word), target and Anchors alike. Only when no label fits does Qwen3-VL pick from the Scene's names (`VLMLabelMatcher`), keeping only the picks it confirms with a yes/no question; nothing kept means an empty answer. An object without categories keeps every Instance but walls, floors and ceilings.
- Every Instance has a Caption, so every Query fuses image and Caption scores (z-score within the Scene). Phrase scores run from the Scene's lowest fused score (0) to the best kept Instance (1), times `INEXACT_LABEL_FACTOR` for labels that only share the head noun or came from the matcher.
- A Query has no `top_k`. A plain Query returns every Instance the gate keeps when it names a kind; without a kind the score ratio cuts it.
- SigLIP2 text is truncated explicitly (`truncation=True, max_length=64`): `SiglipProcessor` does not truncate. The parser gets the Query whole.
- Stored Scenes keep the embeddings of the models that built them: changing the SigLIP2 or Qwen3-Embedding model id ranks older Scenes wrongly, without an error.

## Attributes

- Colour and measure words in a parsed object's English phrase (`attribute_scoring.phrase_attributes`; a word that is one of its categories is not read) multiply the gated Instances' factors by `0.5 + 0.5 × score` (`ATTRIBUTE_WEIGHT`). Colour is the palette likelihood of the Instance's median point colour in Lab (`Instance.color`, computed from `points.ply` for Scenes stored without it); measures rank box volume, height, width, footprint aspect or flatness among the gated Instances. A failed parse reads no attributes. On the 588 ScanNet++ `gt-instances` Queries they lift the attribute group from 27.7 to 50.5 Acc@0.25.

## Relations

- A spatial Query scores `Relation × phrase(target)^α × Π phrase(Anchor)^β` (`TARGET_PHRASE_EXPONENT`, `ANCHOR_PHRASE_EXPONENT`), so Anchors are chosen by both. Relation scores stay in [0, 1] and relative to the Scene extent. Targets without a kind are cut by phrase score first; Anchors keep the per-object cap and candidate margins.
- A target with no candidate empties the answer. An Anchor with no candidate drops the Relations (`rank_by_relations` returns None) and the target is answered as a plain Query, as is a best score of 0. This fallback is worth 7.4 points of ScanRefer top-1 and leaves absent-object rejection at 78%.
- left/right/in front of/behind and leftmost/rightmost/middle use `QueryIn.viewer` (the viewer camera's position and forward, in Reconstruction coordinates, up is −y). Without one, `QueryAnswerer` takes the capture cameras (`SearchableScene.capture_viewers`, which `load_viewers` reads from `cameras.npz`) and `relation_solver.default_viewer` picks, per Anchor, the camera whose optical axis points most directly at it (the centre of the subject's candidates for Relations without Anchors), the same rule `prepare.py` uses for its Queries; only a Scene without cameras drops them into `unsupported`.
- `inside` is the share of the subject's box inside the Anchor's box. Size orderings use box volume, then point count; nearest/farthest break box-gap ties by centre distance.
- `Constraint.ordinal` (1 to `MAX_ORDINAL`) picks the nth of an ordering (`Relation.takes_ordinal`); `ordering_score` gives 1 at that position and falls off linearly.

## Reranking

- `reranker.VLMReranker` (`QueryModels.reranker`) runs when `wants_rerank` (a failed parse, several objects, a Relation, `unsupported` parts or attribute words): up to `RERANK_COUNT` top matches with a stored crop (`crops/<id>.jpg`, `instance_crops.marked_crops`) go to Qwen3-VL with the Query; an enum reply moves its pick first, "none" or a bad reply keeps the order. `replay.py` cannot rerank, so only a GPU run measures it.

## Tuning

- The ranking and spatial constants (score ratio, phrase exponents, label factor, Relation score ratio, falloff and margins) are empirical: measure a change with `scripts/scannetpp_eval/replay.py` before keeping it.
