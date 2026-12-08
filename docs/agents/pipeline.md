# Model Pipeline

- Points keep the TSDF mesh vertex order and count from fusion onward: the PLY, `instance_ids.bin` and the MV3DIS input rely on it. Never reorder or filter them.
- Fusion uses Open3D's tensor `VoxelBlockGrid`: the legacy `ScalableTSDFVolume` keeps almost nothing with metric depth in 0.20.0 ([Open3D#7592](https://github.com/isl-org/Open3D/issues/7592)).
- GeoCalib's `gravity.vec3d` points up despite its name.
- Always pass MV3DIS primitive ids; `point_level=True` is broken upstream.
- Superpoints cap segmentation quality: giving every superpoint its majority ground-truth label scores only AP 8 / AP50 26 / AP25 56 with `MIN_VERTS = 20` on a 2 cm TSDF mesh (scene `0d2ee665be`), and MV3DIS with perfect 2D masks lands on the same numbers. `MIN_VERTS = 5` raises that ceiling to 21 / 46 / 73 and perfect-mask merging to 10.5 / 34 / 61; lowering `K_THRESH` instead makes it worse. Measure a superpoint or voxel change with `resegment.py` (see [Evaluation](evaluation.md)).
- Masking runs SAM2 on the original photo shrunk to at most `_MASK_LONG_SIDE` px, not on the 504 px DA3 image, then box-downsamples each mask to depth resolution (a pixel is in when at least half of it is); MV3DIS needs masks and depth at the same size.
- `instance_confidence` scores each Instance by the SAM2 mask that best covers and stays inside its visible points, times that mask's predicted IoU, averaged over Views that see at least 20 of its points. It is `Instance.confidence`, stored in `instances.json` (1.0 when missing) and used as the AP score.
- `MergeSettings.split_radius` (splitting an Instance into parts farther apart than the radius) is off: on perfect masks it lowered AP50.
- `plan_views` takes the fusion voxel size as the point spacing for splat radii; a stage that changes the point spacing must pass the new one.
- `Aspect` order is a storage contract: `caption_embeddings.npy` keeps one row per Aspect in that order. Keep its members' names and order as they are.
- Every Instance has a Caption with at least one Caption embedding; `Instance`, `build_instances` and storage refuse one without. An unusable Caption reply is a bug and fails the job, never a skipped Instance.
- Cancelling is cooperative: the Pipeline stops only at the reporter's `stage()` or `checkpoint()`. A long loop added to a stage takes a checkpoint callable. A cancelled job's Scene directory is deleted; its record and events stay.

Captioning's generation rules: [Models](models.md#schema-forced-generation).
