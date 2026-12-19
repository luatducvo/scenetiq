# Evaluation

ScanNet++ val in the Open3DIS layout (`Scannetpp_2D_5interval`, `Scannetpp_3D`) scores each layer on its own. The owner's step-by-step guide for both benchmarks: [docs/guides/evaluation.md](../guides/evaluation.md); update it when a command, parameter or output file changes. ScanRefer and Nr3D on ScanNet: [Referring benchmarks](evaluation-referit.md).

```bash
uv run --with torch python scripts/scannetpp_eval/prepare.py --dataset <Scannetpp> --out datasets/scannetpp/eval --views 80 --scenes 0d2ee665be 25f3b7a318 3db0a1c8f3 5748ce6f01 6115eddb86 9071e139d9 acd95847c5 c4c04e6d6c e7af285f7d fb5a96b1a2
# zip datasets/scannetpp/eval/bundle, run notebooks/gpu_server.ipynb with MODE = "evaluation" (run_gpu.py --out <results> --runs photos gt-mesh gt-instances), download its results
uv run --with sentence-transformers python scripts/scannetpp_eval/score.py --truth datasets/scannetpp/eval/truth --bundle datasets/scannetpp/eval/bundle --results photos=<results>/photos gt-mesh=<results>/gt-mesh gt-instances=<results>/gt-instances --out datasets/scannetpp/eval/report
# one layer only: eval_reconstruction.py (takes --bundle), eval_perception.py, eval_grounding.py, same arguments
# after a change to Query ranking, answer again on the CPU and score the copy
uv run python scripts/scannetpp_eval/replay.py --results <results>/gt-instances --out <replayed>/gt-instances
# after a change to the point cloud or to clustering, run Perception again on the recorded SAM2 masks
uv run python scripts/scannetpp_eval/resegment.py --results <results>/photos --truth datasets/scannetpp/eval/truth --variant base: --variant views40:mask_views=40 --variant strict:mc_consensus=0.5
```

## Runs

`run_gpu.py --runs` picks the inputs, each run a pair of layer implementations (`scenetiq_eval.layer_factory`; a new run is one more entry in its table), all followed by the one `GroundingLayer`. Run names, like the architecture names, name the input, never a model.

| Run | Reconstruction | Perception | Scores |
|---|---|---|---|
| `photos` | `ReconstructionLayer`: DA3 from the photos, 1.5 cm point cloud | `PerceptionLayer` | Reconstruction, Perception end to end, the whole system |
| `gt` | `ReconstructionLayer` on the ScanNet++ depth and poses | `PerceptionLayer` | Perception with perfect depth and poses |
| `gt-mesh` | `TruthReconstruction`: the ScanNet++ mesh, depth and poses | `PerceptionLayer` | Perception on the same mesh as Open3DIS and ISBNet |
| `gt-instances` | `TruthReconstruction` | `TruthPerception`: the ScanNet++ Instances | Grounding without segmentation error |

- `run_gpu.py` runs every `--runs` entry in one process, writing `<out>/<run>/<scene>` scene by scene so later runs reuse the first one's parses; it parses a Scene's Queries in batches before answering them (`parse_seconds` in `timings.json`). Answering costs about 1.5 s per Query, as much as a Scene's pipeline. `--mask-views N` masks only N covering Views; `--no-rerank` turns the reranker off.
- Per Scene it writes each layer's output: `views.npz` (`pack_views`), `masks.npz` (SAM2 masks bit-packed with their scores, `pack_masks`; not for `gt-instances`) and the stored Reconstruction, plus every parse, label match and phrase embedding it asked for (`replay.json`, `replay_embeddings.npz`).
- `score.py` writes one report with a section per layer (`eval_reconstruction.section`, `eval_perception.section`, `eval_grounding.section`) plus runtime, and one CSV per layer. Reconstruction is reported for `photos` and `gt`, Perception for every run but `gt-instances`, Grounding for all; `gt-instances` is the number that measures Grounding. A run's kind comes from `run` in `timings.json` (`geometry` in older results; `common.stored_run` reads the old name `da3` as `photos`).
- `src/scenetiq_eval/` is a package of its own beside the app: it imports `domain` and `application`, and the app never imports it. It is pure numpy and scipy, so its tests live in `tests/unit/evaluation/`. Only `prepare.py` needs `torch`, to read the `.pth` ground truth; `run_gpu.py` needs the `gpu` extra.

## Measuring on the CPU

- `replay.py` answers the recorded Queries again with the current ranking, label gate and spatial code and writes a results copy that `score.py` reads. It passes the stored capture cameras as default viewers and leaves the reranker out. Recorded parses stay as they were: a change to the parser prompt, the label matcher or an encoder needs a new GPU run, and a Query that asks for a string never recorded is listed in `replay_misses.json` and left out (21 of 250 ScanRefer descriptions).
- `resegment.py` rebuilds the geometry (the point cloud of `views.npz` at `voxel`, or the bundle mesh for `gt-mesh`, which needs `--bundle`) and reruns `cluster_masks` with each `--variant` (`voxel`, `mask_views`, and `mc_<field>` for any `ClusterSettings` field), then prints class-agnostic AP with every Instance at 1.0 and with its confidence.

## Data

- `prepare.py` writes `mesh.npz` per bundle Scene from `original_ply_files` (vertices, colours, triangles and the ScanNet++ Instance of every vertex, −1 for stuff and unlabelled); it fails if the mesh's vertices differ from the `groundtruth` points, so ground-truth runs score without label transfer error. The ScanNet++ mesh is z up; `mesh_scene` turns it to −y up with its cameras, and the camera-centre Umeyama turns it back for scoring.
- Bundle depth keeps only pixels within 5% of the ground-truth mesh's own rendered depth (grown by one pixel, `mesh_consistent_depth`): raw iPhone depth sees through doors and windows into space the mesh lacks, which puts 18% of the points over 20 cm off the mesh (0.4% after). Visibility still uses the raw depth.
- `datasets/scannetpp/open3dis_classes.json` maps label ids to names. `groundtruth/*.pth` labels index `SEMANTIC_INSTANCE_CAT_SCANNET_PP` (its first 105 are stuff, 1570 is unlabeled). The local data has no `groundtruth_benchmark_instance`, so Query classes are ScanNet++ names joined only by spelling (`normalize_name`: "book shelf" is "bookshelf", "books" is "book"); true synonyms stay separate. Semantic AP and the head/common/tail bands use the 84 `INSTANCE_BENCHMARK84_SCANNET_PP` names.
- The 10 scenes above are `0d2ee665be` and nine spread evenly over the 50 val scenes. The notebook writes results to `<benchmark>-results` (from `manifest.json`) and refuses to guess when several bundles are found (set `BUNDLE`).

## Scoring

- Only ground-truth points that the chosen frames see (GT depth and pose) are scored, and only instances with at least 30% of their points seen; everything else is ignored, for SceneTIQ and ISBNet alike.
- A Reconstruction is brought into the ground-truth frame by Umeyama Sim(3) on the camera centres, refined by rigid ICP; its labels reach the ground-truth points by nearest neighbour within 5 cm.
- Reconstruction: ATE of the camera centres after Umeyama Sim(3), AbsRel and δ<1.25 of each View's depth against the bundle depth after that scale (`depth_errors`, needs `views.npz` and `--bundle`), and accuracy, completeness, Chamfer and F-score at 5 cm against the mesh after ICP.
- Perception: class-agnostic AP following the ScanNet benchmark code (IoU 0.5:0.95, 0.5, 0.25; a prediction mostly on ignored points is skipped), ranked by `Instance.confidence` and with every Instance at 1.0 (results without confidence load it as 1.0); ISBNet's proposals as the 3D baseline; the share of kept objects whose best Instance reaches IoU 0.25 and 0.5. ISBNet's low numbers match the literature (the Open3DIS supplement reports 6.2 / 10.1 / 16.2 on ScanNet++), not a scoring bug.
- Grounding: Acc@0.25 / Acc@0.5 (`top1`) count an empty answer to a Query with targets as wrong (`evaluate_answer`). Semantic AP is computed only over the scenes that hold the class; absent-object Queries measure the rest.
- Open-ended naming follows OE-3DIS (arXiv 2408.11747): `eval_grounding.evaluate(..., encoder)` embeds every Instance's `caption.name` with `sentence-transformers/all-MiniLM-L6-v2`, reassigns it to the closest of the 100 most common kept ScanNet++ classes over the truth files (all of them if fewer), and scores AP, AP50, AP25, AR (IoU 0.5:0.95), RC50 and RC25 per class ranked by `Instance.confidence` (`scenetiq_eval.open_ended`). `score.py` and `eval_grounding.py` load the encoder, so run them with `uv run --with sentence-transformers`; `--no-open-ended` skips the table. sentence-transformers is not a package dependency.

## Query generation

- Queries follow four groups (`QueryGroup`), each split into kinds (`KINDS`): A semantic (benchmark name, other ScanNet++ name, synonym, absent object), B attribute (colour, size, shape, colour+size; material and appearance come only from a `--manual` file), C spatial (14 relations in 6 families, `RELATION_FAMILIES`) and D compositional (attribute+spatial, spatial+spatial, attribute-qualified anchor). `build_queries` generates them from ground-truth boxes with z up; every spatial Query must need its relation (some objects of its class fail it), and every compositional Query must need both parts.
- Generation keeps at most `MAX_PER_KIND = 3` Queries per kind and Scene (the owner wants a short set read per relation), which gives 638 Queries on the 10 scenes.
- Anchors must be at least 20 litres and named unambiguously (their class appears once, or their colour is unique within it). on/on top of need a surface class, under a covering class, inside a container (`SURFACES`, `COVERS`, `CONTAINERS`); fixtures such as windows are never targets of those.
- left, right, in front of and behind are judged from the frame that sees the anchor nearest its image centre. That frame's centre and optical axis are stored as the Query's `viewer` (ground-truth frame); `run_gpu.py` moves it into the Reconstruction's frame with the inverse of the camera-centre Umeyama and passes it to `QueryAnswerer.answer`, as the viewer's camera does in the app.
- The standard set has no hand-written Queries: the owner wants every Scene generated the same way. `prepare.py --manual` (format in `datasets/scannetpp/manual_queries.example.json`, object ids from `truth/<scene>.json`) still adds them for a spot check; `datasets/scannetpp/manual_queries.0d2ee665be.json` holds 100 for scene `0d2ee665be`. Colours, synonyms and the automatic relations are noisy: spot-check a sample before quoting numbers.
