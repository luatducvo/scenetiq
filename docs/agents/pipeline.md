# Model Pipeline and its layers

SceneTIQ is three layers, each a package with a `layer.py` that runs its Stages and returns a typed result:

| Layer | Package | Takes | Returns | Stages |
|---|---|---|---|---|
| Reconstruction | `scenetiq.reconstruction` | Views | `SceneGeometry` (points, colours, triangles, `ViewData`, point spacing, gravity flag) | Reconstructing, Fusing, Aligning |
| Perception | `scenetiq.perception` | `SceneGeometry` and the photos | `InstanceMap` (Instance id per point, confidence per Instance) | Superpoints, Masking, Merging |
| Grounding | `scenetiq.grounding` | `SceneGeometry`, `InstanceMap` and the photos | `GroundedScene` (described Instances); `grounding.query` answers Queries on them | Embedding, Captioning |

The first two layers are Protocols that implementations swap behind; `scenetiq.pipeline.ModelPipeline` takes the Protocols:

| Protocol | Implementations |
|---|---|
| `ReconstructionMethod.run(views, reporter) -> SceneGeometry` | `FusedReconstruction` (DA3, TSDF fusion, gravity alignment; the default), `CloudReconstruction` (DA3, depth point cloud at 1.5 cm, same alignment), `TruthReconstruction` (evaluation: the ScanNet++ mesh) |
| `PerceptionMethod.run(scene, image_paths, reporter) -> InstanceMap` | `SuperpointPerception` (superpoints, SAM2, MV3DIS; the default; a scene without triangles gets `cloud_superpoints`), `MaskClusteringPerception` (SAM2, `cluster_masks`; skips the Superpoints Stage), `TruthPerception` (evaluation: the ScanNet++ Instances) |

`GroundingLayer` is one concrete class, not swapped: it is the owner's contribution and what the evaluation focuses on. Reconstruction and Perception reuse published methods and exist to be swapped.

- `SCENETIQ_CONFIG` keys `reconstruction` (`fused` or `cloud`) and `perception` (`superpoint` or `maskclustering`) pick the implementations; `pipeline.choose_reconstruction` and `choose_perception` map the names and `main.build_models` calls them. The first of each is the default.
- `FusedReconstruction` and `CloudReconstruction` share `DepthReconstruction` and `align_scene`: a new method that ends in a mesh or cloud calls `align_scene`, so the gravity note and `gravity_aligned` stay the same.

- A layer imports only from the layers above it in the table, `scenetiq.domain` and `scenetiq.models`, never from a later one: the evaluation runs each layer on ground-truth input in place of the layer before it (see [Evaluation](evaluation.md)). A helper two layers need belongs to the earlier one (`project_visible` is in `reconstruction.cameras`).
- `scenetiq.pipeline.ModelPipeline` only chains the three layers and builds the `Reconstruction` the API stores; put Stage logic in a layer, not there. Rules for each layer: [Reconstruction](reconstruction.md), [Perception](perception.md), [Grounding](grounding.md), [Queries](queries.md).
- Points keep the TSDF mesh vertex order and count from fusion onward: the PLY, `instance_ids.bin` and the MV3DIS input rely on it. Never reorder or filter them.
- Cancelling is cooperative: the Pipeline stops only at the reporter's `stage()` or `checkpoint()`. A long loop added to a Stage takes a checkpoint callable. A cancelled job's Scene directory is deleted; its record and events stay.
- The `Stage` values and their order are part of the API (job events); a layer change keeps them.
