# Referring benchmarks: ScanRefer and Nr3D

Read [Evaluation](evaluation.md) first: these reuse its runs and scripts. The code is `prepare_referit.py`, `scenetiq.evaluation.referit` and `eval_referit.py`, wired into `score.py`; a bundle of only these Queries skips the layer sections.

```bash
uv run python scripts/scannetpp_eval/prepare_referit.py --scannet <ScanNet> --scanrefer ScanRefer_filtered_val.json --nr3d nr3d.csv --val-list scannetv2_val.txt --scenes $(cat datasets/scannet/scenes.txt) --max-per-scene 50 --out datasets/scannet/eval
```

## Bundle

- Both benchmarks share one `scannet` bundle (`benchmark` in `manifest.json`): the 5 val scenes of `datasets/scannet/scenes.txt` (each with at least 50 Queries of both), 50 Queries per benchmark and Scene, 250 per benchmark as in VLM-Grounder. Answering costs about as much as the per-scene pipeline, so each Scene is packed and run once.
- Inputs: `<ScanNet>/scans/<scene>/` (`.sens`, `_vh_clean_2.ply`, `.aggregation.json`, `_vh_clean_2.0.010000.segs.json`, `.txt`) and `scannetv2-labels.combined.tsv`; an extracted `color/depth/pose/intrinsic` folder (`<ScanNet>/extracted/<scene>`) is used instead of the `.sens` when present. `--allow-any-scene` lifts the val-list check (smoke tests).
- Bundle and truth match `prepare.py`; vertices and poses are moved by the `axisAlignment` of `<scene>.txt` so the frame is z up, and Instance ids are the aggregation `objectId`, which ScanRefer `object_id` and Nr3D target ids use. The bundle depth is the raw ScanNet depth: the ScanNet mesh is too sparse for `mesh_consistent_depth`.
- They are `QueryGroup.REFERRING` Queries (kind `scanrefer` or `nr3d`, one target object id, `EvalQuery.tags` hold the splits, no viewer); `eval_grounding` and `SCENE_GROUPS` leave them out.

## Runs

- `gt-instances`: Nr3D (the standard setting: ground-truth objects, no class labels given) and ScanRefer with GT proposals. Nr3D is scored only here, where an Instance id is a ground-truth object id, so `run_gpu.py` answers Nr3D Queries only in this run.
- `gt-mesh`: ScanRefer with predicted proposals.
- `photos`: ScanRefer from photos only, after the usual Umeyama + ICP into the ground-truth frame.

## Scoring

- The prediction is the top-1 of the stored Answer; an empty or missing one is wrong. An object no chosen View sees is dropped by Grounding and counts as wrong; the report lists that share.
- ScanRefer: axis-aligned min/max box of the Instance's points against the object's full-mesh box, Acc@0.25 and 0.5. Unique means exactly one object of the scene has the target's class after mapping the raw label through the `nyu40id` of the label map to the 18 ScanRefer classes (everything else is "others").
- Nr3D drops utterances without a same-class distractor (`n_objects` < 2 in `stimulus_id`); easy is `n_objects` <= 2; view-dependent means any of front, behind, back, right, left, facing, leftmost, rightmost, looking, across in `tokens`; the test set is the `scannetv2_val` scenes.
- The published zero-shot reference rows are constants in `eval_referit.py`.
