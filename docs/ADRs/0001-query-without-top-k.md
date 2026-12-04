# 0001: Queries return every relevant Instance, with no top_k

Date: 2026-12-04

## Cause

Every Query was cut to `top_k = 5`. A count says nothing about relevance, so:

- Plain Query: with 10 matching chairs, 5 passed every relevance check but were dropped, and the heatmap showed only 5.
- Spatial Query: only the top 5 target candidates by phrase score were tested against the Relations, so a target that fit the Relation could be dropped before it was scored. The answer was then filled up to 5, including targets whose Relation score was about 0.

## Fix

- Remove `top_k` from the Query API, `answer_query` and `run_spatial_query`.
- Plain Query: keep only the name filter and the score ratio (0.5 of the best score).
- Spatial Query: every target candidate kept by the name filter is scored, with no cap and no margin. Anchors keep their cap of 5 and their margins. Keep an answer only if its Relation score is at least `_RELATION_SCORE_RATIO` (0.5, separate from the score ratio) of the best. If the best Relation score is 0, answer as a plain Query.
- No upper limit on the number of results: the filters above bound it.

## Before and after

| Query | Before | After |
|---|---|---|
| "chair", 10 chairs, 9 above the score ratio | 5 chairs | 9 chairs |
| "the lamp near the sofa", 8 lamps | 5 lamps by phrase score, 3 of them far from the sofa | Every lamp is scored; only lamps near a sofa are returned |
| Number of results | 0 to 5, often 5 even when only 1 fits | 0 to every relevant Instance |
