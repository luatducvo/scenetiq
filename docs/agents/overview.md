# System overview

Read this first: it maps the whole codebase, then gives the rules every layer shares.

## Request flow

1. The viewer (`frontend/`) shrinks each photo in the browser (`features/upload/photos.ts`) and uploads a Capture one View per request (`presentation/api/routes/captures.py`).
2. `POST /scenes` runs the `CreateScene` use case, which hands the Capture to `application.jobs.JobRunner`: one job at a time, on a background thread, reporting Stages and notes to SQLite through `StoreJobReporter`; the viewer polls `/jobs/{id}`.
3. The job runs `application.jobs.ModelPipeline`: the three layers below, then builds the `Reconstruction` that `JobRunner` writes to the Scene directory through the `ReconstructionRepository`.
4. `POST /scenes/{id}/query` runs the `QueryScene` use case, which loads the stored Instances and calls `QueryAnswerer.answer` (`application.grounding.query`) with the shared model adapters; the viewer colours the matches.

## Packages

Paths are inside `src/scenetiq/` unless they start with another top-level folder.

| Path | Role |
|---|---|
| `domain/` | Plain types and the rules on them, one module per concept, also the types passed between layers (`SceneGeometry`, `ViewData`, `InstanceMap`, `ViewMasks`, `Match`, `Answer`); no framework imports |
| `application/reconstruction/`, `application/perception/`, `application/grounding/` | The three layers, each with its `<layer>_layer.py` and the Protocols it needs in `ports.py` |
| `application/grounding/query/` | Query answering: `QueryAnswerer`, parser, label gate, ranking, attributes, Relation solver, reranker |
| `infrastructure/models/` | Every wrapper of a GPU model or of Open3D (DA3, GeoCalib, plane finding, SAM2), the OpenRouter adapters (Qwen3-VL, both embedding models), GPU memory release |
| `application/jobs/` | `ModelPipeline` chains the layers, `JobRunner` runs it as a job |
| `application/use_cases/` | One class per action of the API that changes or combines state (`StartCapture`, `AddView`, `CreateScene`, `DeleteScene`, `CancelJob`, `QueryScene`) |
| `application/repositories.py` | The Protocols the use cases and the job store and load through: `SceneRepository` and `JobRepository` (both `SqliteSceneRepository`, since a job is a row of its Scene), `CaptureRepository`, `ReconstructionRepository` |
| `application/errors.py` | Errors the API turns into a status code (`presentation/api/error_handlers.py`) |
| `infrastructure/storage/` | `SqliteSceneRepository` (scenes and job events), `FileCaptureRepository` (uploaded Captures), `FileReconstructionRepository` over the Scene directory format (`scene_directory.py`, `ply_codec.py`, `viewer_cloud_codec.py`) |
| `infrastructure/logging_setup.py` | Logging |
| `presentation/api/` | FastAPI routes and Pydantic schemas; no rule of its own |
| `bootstrap.py` | The only place that builds the real models and stores and gives them to the code that uses them |
| `main.py`, `config.py` | App factory, owner settings |
| `src/scenetiq_eval/`, `scripts/scannetpp_eval/` | Metrics and ground-truth layers; the benchmark scripts |
| `notebooks/` | The GPU runtime: backend or evaluation |

## Layers and contracts

| Layer | Takes | Returns | Stages |
|---|---|---|---|
| `ReconstructionLayer` | Views | `SceneGeometry` (points, colours, triangles, `ViewData`, point spacing, gravity flag) | Reconstructing — DA3, Fusing — depth point cloud, Aligning — GeoCalib + RANSAC |
| `PerceptionLayer` | `SceneGeometry`, photos | `InstanceMap` (Instance id per point, confidence per Instance) | Masking — SAM2, Merging — MaskClustering |
| `GroundingLayer` | `SceneGeometry`, `InstanceMap`, photos | `GroundedScene` (Instances with image embedding, Caption, Aspect embeddings, crops) | Embedding — Embed 5 Pro, Captioning — Qwen3-VL |

`ModelPipeline` takes the first two through Protocols, so the evaluation swaps in ground truth behind them:

| Protocol | App | Evaluation |
|---|---|---|
| `ReconstructionMethod.run(views, reporter) -> SceneGeometry` | `ReconstructionLayer(DA3Reconstructor(), GeoCalibUpEstimator(), Open3DPlaneFinder())` | `TruthReconstruction`: the ScanNet++ mesh |
| `PerceptionMethod.run(scene, image_paths, reporter) -> InstanceMap` | `PerceptionLayer(SAM2Masker())` | `TruthPerception`: the ScanNet++ Instances |

`GroundingLayer` is one concrete class: it is the owner's contribution and what the evaluation measures first. Reconstruction and Perception reuse published methods and exist to be swapped.

## Patterns

| Pattern | Where | Rule |
|---|---|---|
| Adapter | `infrastructure/models/`: one class per model or library behind a Protocol of the code that uses it | a library's own types stay inside its adapter |
| Strategy | `ReconstructionMethod` and `PerceptionMethod`; `RELATION_SCORES`, one scoring function per Relation | a new variant is a new implementation or table entry, not an `if` in the caller; a function is enough when it has no state |
| Repository | `application/repositories.py`, implemented in `infrastructure/storage/` | use cases never see SQL or file names |
| Factory | `bootstrap.build_models` and `build_backend`; `scenetiq_eval.layer_factory` for the evaluation runs | nothing else creates the real models |

## Scene directory

| File | Content | Contract |
|---|---|---|
| `points.ply` | binary little-endian xyz float32 + rgb uint8 | point order and count fixed from Fusing on |
| `instance_ids.bin` | int32 per point, −1 for none | same order as `points.ply` |
| `viewer_cloud.bin.gz` | what the viewer downloads: 16-bit grid positions, colours and Instance ids, gzip | made from the two files above, on first request for a Scene stored without it; layout shared with `frontend/src/features/viewer/viewerCloud.ts` |
| `instances.json` | id, point count, centroid, box, confidence, colour, Caption | |
| `embeddings.npy` | image embedding per Instance | |
| `caption_embeddings.npy` | one row per `Aspect`, in enum order, zeros for an empty Aspect | `Aspect` member names and order fixed |
| `cameras.npz`, `crops/<id>.jpg` | capture cameras (default viewers); marked crop per Instance (reranker) | |

## Rules

- `domain` imports nothing else from the project; `application` imports only `domain`; `infrastructure` imports `domain` and the `ports.py` and `errors.py` of `application`; `presentation` imports `application`, `domain` and `config`. `tests/architecture/` checks this, and that `domain` and `application` import no web, database or GPU library.
- A layer imports only from `scenetiq.domain`, `application.errors` and itself, never from another layer or from `infrastructure`; it reaches models through the Protocols in its `ports.py`: the evaluation runs each layer on ground-truth input in place of the layer before it (see [Evaluation](evaluation.md)). A type or helper two layers need belongs to `domain` (`project_visible` is in `domain.camera`).
- A use case raises an `ApplicationError`, never an `HTTPException`; a new kind of failure gets its own subclass, so `presentation/api/error_handlers.py` stays the only place with status codes.
- `ModelPipeline` only chains the layers and builds the `Reconstruction`; Stage logic lives in a layer.
- Points keep the order and count of the Fusing output to the end; never reorder or filter them.
- A new Reconstruction that ends in a mesh or cloud calls `align_scene`, so the gravity note and `gravity_aligned` stay the same.
- Cancelling is cooperative: the job stops only at the reporter's `stage()`, `checkpoint()` or a `progress()` tick, so a long loop in a Stage takes one. A cancelled job's Scene directory is deleted; its record and events stay.
- The `Stage` values and their order are part of the API (job events, `JobProgress.tsx`); a layer change keeps them.
- Rules for each layer: [Reconstruction](reconstruction.md), [Perception](perception.md), [Grounding](grounding.md), [Queries](queries.md).
