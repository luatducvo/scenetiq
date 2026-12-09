# Model Pipeline and its layers

SceneTIQ is three layers, each a package with a `layer.py` that runs its Stages and returns a typed result:

| Layer | Package | Takes | Returns | Stages |
|---|---|---|---|---|
| Reconstruction | `scenetiq.reconstruction` | Views | `SceneGeometry` (points, colours, triangles, `ViewData`, point spacing, gravity flag) | Reconstructing, Fusing, Aligning |
| Perception | `scenetiq.perception` | `SceneGeometry` and the photos | `InstanceMap` (Instance id per point, confidence per Instance) | Masking, Merging |
| Grounding | `scenetiq.grounding` | `SceneGeometry`, `InstanceMap` and the photos | `GroundedScene` (described Instances); `grounding.query` answers Queries on them | Embedding, Captioning |

The first two layers are Protocols; the app has one implementation of each and the evaluation swaps in ground truth behind them. `scenetiq.pipeline.ModelPipeline` takes the Protocols:

| Protocol | Implementations |
|---|---|
| `ReconstructionMethod.run(views, reporter) -> SceneGeometry` | `ReconstructionLayer` (DA3, depth point cloud at 1.5 cm, gravity alignment), `TruthReconstruction` (evaluation: the ScanNet++ mesh) |
| `PerceptionMethod.run(scene, image_paths, reporter) -> InstanceMap` | `PerceptionLayer` (SAM2, `cluster_masks`), `TruthPerception` (evaluation: the ScanNet++ Instances) |

`GroundingLayer` is one concrete class, not swapped: it is the owner's contribution and what the evaluation focuses on. Reconstruction and Perception reuse published methods and exist to be swapped.

- `main.build_models` wires `ReconstructionLayer` + `PerceptionLayer`. They replaced TSDF fusion + superpoints + MV3DIS (removed): on the four DA3 scenes of the 08/12 run AP50 went from 14.7 to 19.8 (`resegment.py`, recorded masks), and MV3DIS's superpoint matrices ran out of GPU memory. The pair has not yet run end to end on a GPU.
- A new Reconstruction that ends in a mesh or cloud calls `align_scene`, so the gravity note and `gravity_aligned` stay the same.

- A layer imports only from the layers above it in the table, `scenetiq.domain` and `scenetiq.models`, never from a later one: the evaluation runs each layer on ground-truth input in place of the layer before it (see [Evaluation](evaluation.md)). A helper two layers need belongs to the earlier one (`project_visible` is in `reconstruction.cameras`).
- `scenetiq.pipeline.ModelPipeline` only chains the three layers and builds the `Reconstruction` the API stores; put Stage logic in a layer, not there. Rules for each layer: [Reconstruction](reconstruction.md), [Perception](perception.md), [Grounding](grounding.md), [Queries](queries.md).
- Points keep the order and count of the Fusing output onward: the PLY and `instance_ids.bin` rely on it. Never reorder or filter them.
- Cancelling is cooperative: the Pipeline stops only at the reporter's `stage()` or `checkpoint()`. A long loop added to a Stage takes a checkpoint callable. A cancelled job's Scene directory is deleted; its record and events stay.
- Architecture names are fixed (see `CLAUDE.md`): a new technology goes behind the same layer, Stage and contract names as a new adapter.
- The `Stage` values and their order are part of the API (job events); a layer change keeps them.
