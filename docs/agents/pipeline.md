# Model Pipeline and its layers

SceneTIQ is three layers, each a package with a `layer.py` that runs its Stages and returns a typed result:

| Layer | Package | Takes | Returns | Stages |
|---|---|---|---|---|
| Reconstruction | `scenetiq.reconstruction` | Views | `SceneGeometry` (points, colours, triangles, `ViewData`, point spacing, gravity flag) | Reconstructing, Fusing, Aligning |
| Perception | `scenetiq.perception` | `SceneGeometry` and the photos | `InstanceMap` (Instance id per point, confidence per Instance) | Superpoints, Masking, Merging |
| Understanding | `scenetiq.understanding` | `SceneGeometry`, `InstanceMap` and the photos | `SceneUnderstanding` (described Instances); `understanding.query` answers Queries on them | Embedding, Captioning |

- A layer imports only from the layers above it in the table, `scenetiq.domain` and `scenetiq.models`, never from a later one: the evaluation runs each layer on ground-truth input in place of the layer before it (see [Evaluation](evaluation.md)). A helper two layers need belongs to the earlier one (`project_visible` is in `reconstruction.cameras`).
- `scenetiq.pipeline.ModelPipeline` only chains the three layers and builds the `Reconstruction` the API stores; put Stage logic in a layer, not there. Rules for each layer: [Reconstruction](reconstruction.md), [Perception](perception.md), [Understanding](understanding.md), [Queries](queries.md).
- Points keep the TSDF mesh vertex order and count from fusion onward: the PLY, `instance_ids.bin` and the MV3DIS input rely on it. Never reorder or filter them.
- Cancelling is cooperative: the Pipeline stops only at the reporter's `stage()` or `checkpoint()`. A long loop added to a Stage takes a checkpoint callable. A cancelled job's Scene directory is deleted; its record and events stay.
- The `Stage` values and their order are part of the API (job events); a layer change keeps them.
