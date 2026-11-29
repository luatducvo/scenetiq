# Model Pipeline

- Points keep the TSDF mesh vertex order and count from fusion onward (ADR 0002): never reorder or filter them.
- Fusion uses Open3D's tensor `VoxelBlockGrid`: the legacy `ScalableTSDFVolume` keeps almost nothing with metric depth in 0.20.0 ([Open3D#7592](https://github.com/isl-org/Open3D/issues/7592)).
- GeoCalib's `gravity.vec3d` points up despite its name.
- Always pass MV3DIS primitive ids; `point_level=True` is broken upstream.
- `plan_views` needs the fusion voxel size to give splat radii; without it the Embedding and Captioning stages silently fall back to box crops. A stage that changes the point spacing must pass the new one.
- `Aspect` order is a storage contract: `caption_embeddings.npy` keeps one row per Aspect in that order. Keep its members' names and order as they are.
- Cancelling is cooperative: the Pipeline stops only at the reporter's `stage()` or `checkpoint()`. A long loop added to a stage takes a checkpoint callable. A cancelled job's Scene directory is deleted; its record and events stay.

Captioning's generation rules: [Models](models.md#schema-forced-generation).
