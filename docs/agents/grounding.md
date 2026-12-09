# Grounding Layer

- `plan_views` takes `SceneGeometry.point_spacing` for splat radii, so it works on the depth point cloud and ground-truth meshes alike.
- `Aspect` order is a storage contract: `caption_embeddings.npy` keeps one row per Aspect in that order. Keep its members' names and order as they are.
- `GroundedScene.crops` holds one JPEG per kept Instance (`marked_crops`: its best View with a red box) for the reranker; `save_reconstruction` writes them to `crops/` and the capture cameras to `cameras.npz`. `Instance.color` is the median colour of its points (`median_color`).
- Every Instance has a Caption with at least one Caption embedding; `Instance`, `build_instances` and storage refuse one without. An unusable Caption reply is a bug and fails the job, never a skipped Instance.
- An Instance that no View sees well enough gets no image embedding and is dropped (its points go to −1), also on ground-truth Instances.
- Captioning's generation rules: [Models](models.md#schema-forced-generation). Query rules: [Queries](queries.md).
