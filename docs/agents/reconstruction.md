# Reconstruction Layer

- `ReconstructionLayer` builds the Scene with `point_cloud_fusion.depth_point_cloud`: every valid depth pixel back-projected and averaged per voxel (`VOXEL_SIZE` 1.5 cm: 1.16M points for scene `0d2ee665be`, 80 Views). Its `triangles` are empty; only the evaluation's ground-truth mesh has triangles.
- GeoCalib's `gravity.vec3d` points up despite its name. Plane finding in Aligning goes through the `PlaneFinder` port; `Open3DPlaneFinder` uses Open3D's RANSAC.
- `SceneGeometry.point_spacing` is the voxel size; any other source of geometry sets its own (the evaluation's ScanNet++ mesh uses its median edge length, `mesh_point_spacing`). Up is −y (`CONVENTIONAL_UP`) in every `SceneGeometry`: geometry from elsewhere is rotated into it with its cameras (`mesh_scene`).
- `pack_views` stores `ViewData` without images (depth as float16): it is what the evaluation scores depth on and replays Perception from.
