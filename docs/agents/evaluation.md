# Evaluation

ScanNet++ val in the Open3DIS layout (`Scannetpp_2D_5interval`, `Scannetpp_3D`) is scored in three steps (the owner's step-by-step Colab guide: [docs/guides/scannetpp-evaluation-colab.md](../guides/scannetpp-evaluation-colab.md)):

```bash
uv run --with torch python scripts/scannetpp_eval/prepare.py --dataset <Scannetpp> --out datasets/scannetpp/eval --count 10 --views 80
# upload datasets/scannetpp/eval/bundle, run notebooks/scannetpp_eval.ipynb, download its results
uv run python scripts/scannetpp_eval/score.py --truth datasets/scannetpp/eval/truth --results da3=<results>/da3 gt=<results>/gt --out datasets/scannetpp/eval/report
# after a change to Query ranking, answer again on the CPU and score the copy
uv run python scripts/scannetpp_eval/replay.py --results <results>/da3 --out <replayed>/da3
```

- `src/scenetiq/evaluation/` is pure numpy and scipy, so its tests live in `tests/unit/evaluation/`. Only `prepare.py` needs `torch`, to read the `.pth` ground truth; `run_gpu.py` needs the `gpu` extra.
- `datasets/scannetpp/open3dis_classes.json` maps label ids to names. `groundtruth/*.pth` labels index `SEMANTIC_INSTANCE_CAT_SCANNET_PP` (its first 105 are stuff, 1570 is unlabeled). The local data has no `groundtruth_benchmark_instance`, so Query classes are ScanNet++ names joined only by spelling (`normalize_name`: "book shelf" is "bookshelf", "books" is "book"); true synonyms stay separate. Semantic AP and the head/common/tail bands use the 84 `INSTANCE_BENCHMARK84_SCANNET_PP` names.
- Only ground-truth points that the chosen frames see (GT depth and pose) are scored, and only instances with at least 30% of their points seen; everything else is ignored, for SceneTIQ and ISBNet alike.
- A Reconstruction is brought into the ground-truth frame by Umeyama Sim(3) on the camera centres, refined by rigid ICP; its labels reach the ground-truth points by nearest neighbour within 5 cm.
- AP follows the ScanNet benchmark code (IoU 0.5:0.95, 0.5, 0.25; a prediction mostly on ignored points is skipped). SceneTIQ Instances have no confidence, so class-agnostic AP gives each 1.0, as Open3DIS does.
- Queries follow four groups (`QueryGroup`), each split into kinds (`KINDS`): A semantic (benchmark name, other ScanNet++ name, synonym, absent object), B attribute (colour, size, shape, colour+size; material and appearance come only from a manual file), C spatial (14 relations in 6 families, `RELATION_FAMILIES`) and D compositional (attribute+spatial, spatial+spatial, attribute-qualified anchor). `build_queries` generates them from ground-truth boxes with z up; every spatial Query must need its relation (some objects of its class fail it), and every compositional Query must need both parts.
- left, right, in front of and behind are judged from the frame that sees the anchor nearest its image centre. That frame's centre and optical axis are stored as the Query's `viewer` (ground-truth frame); `run_gpu.py` moves it into the Reconstruction's frame with the inverse of the camera-centre Umeyama and passes it to `answer_query`, as the viewer's camera does in the app.
- `run_gpu.py` records every parse, label match and phrase embedding it asked for (`replay.json`, `replay_embeddings.npz`). `replay.py` answers the same Queries again with the current ranking, label gate and spatial code on the CPU and writes a results copy that `score.py` reads. Recorded parses stay as they were: a change to the parser prompt, the label matcher or an encoder needs a new GPU run, and a Query that asks for a string never recorded is listed in `replay_misses.json` and left out.
- Anchors must be at least 20 litres and named unambiguously (their class appears once, or their colour is unique within it). on/on top of need a surface class, under a covering class, inside a container (`SURFACES`, `COVERS`, `CONTAINERS`); fixtures such as windows are never targets of those.
- Hand-written Queries (`prepare.py --manual`, format in `datasets/scannetpp/manual_queries.example.json`, optional `viewer` with `position` and `forward` in the ground-truth frame) use object ids from `truth/<scene>.json`; targets that are not kept are dropped with a note, and a Query left without targets is skipped. `datasets/scannetpp/manual_queries.0d2ee665be.json` holds 100 hand-checked Queries for scene `0d2ee665be` (A 25, B 20, C 35, D 20); it needs `--views 80` or more so every target is kept. Colours, synonyms and the automatic relations are noisy: spot-check a sample before quoting numbers.
- Semantic AP is computed only over the scenes that hold the class; absent-object Queries measure the rest.
- `run_gpu.py --geometry gt` swaps DA3 for the ScanNet++ depth and poses, an upper bound that separates geometry error from segmentation error.
