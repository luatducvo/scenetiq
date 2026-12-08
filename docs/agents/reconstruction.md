# Reconstruction Layer

- Fusion uses Open3D's tensor `VoxelBlockGrid`: the legacy `ScalableTSDFVolume` keeps almost nothing with metric depth in 0.20.0 ([Open3D#7592](https://github.com/isl-org/Open3D/issues/7592)).
- GeoCalib's `gravity.vec3d` points up despite its name.
- `SceneGeometry.point_spacing` is the fusion voxel size; any other source of geometry sets its own (the evaluation's ScanNet++ mesh uses its median edge length, `mesh_point_spacing`). Up is −y (`CONVENTIONAL_UP`) in every `SceneGeometry`: geometry from elsewhere is rotated into it with its cameras (`mesh_scene`).
- `pack_views` stores `ViewData` without images (depth as float16): it is what the evaluation scores depth on and replays Perception from.
- `point_cloud.depth_point_cloud` back-projects every valid depth pixel and averages them per voxel (1.5 cm: 1.16M points for scene `0d2ee665be`, 80 Views); `CloudReconstruction` uses it instead of fusion (default voxel 1.5 cm, off by default); its `triangles` are empty, so Perception takes `cloud_superpoints`. See [Perception](perception.md) for how it scored against the 2 cm TSDF mesh.
