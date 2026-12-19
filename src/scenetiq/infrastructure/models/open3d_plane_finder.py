import math

import numpy as np

from scenetiq.application.reconstruction.ports import PlaneCandidate
from scenetiq.domain.arrays import FloatArray

_PLANE_DISTANCE = 0.03
_MAX_PLANES = 5
_PLANE_MAX_POINTS = 200_000
_PLANE_ITERATIONS = 1000


class Open3DPlaneFinder:
    def find(self, points: FloatArray, min_fraction: float) -> list[PlaneCandidate]:
        import open3d as o3d

        remaining = np.asarray(points, dtype=np.float64)
        if len(remaining) > _PLANE_MAX_POINTS:
            rng = np.random.default_rng(0)
            remaining = rng.choice(remaining, _PLANE_MAX_POINTS, replace=False, axis=0)
        total = len(remaining)
        smallest = max(3, math.ceil(min_fraction * total))
        candidates: list[PlaneCandidate] = []
        for _ in range(_MAX_PLANES):
            if len(remaining) < smallest:
                break
            cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(remaining))
            plane, inliers = cloud.segment_plane(
                distance_threshold=_PLANE_DISTANCE,
                ransac_n=3,
                num_iterations=_PLANE_ITERATIONS,
            )
            normal = np.asarray(plane, dtype=np.float64)[:3]
            candidates.append(
                PlaneCandidate(
                    normal=normal / np.linalg.norm(normal), fraction=len(inliers) / total
                )
            )
            remaining = np.delete(remaining, inliers, axis=0)
        return candidates
