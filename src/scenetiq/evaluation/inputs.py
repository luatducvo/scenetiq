import numpy as np
import numpy.typing as npt

from scenetiq.perception.instance_map import InstanceMap
from scenetiq.reconstruction.alignment import CONVENTIONAL_UP, apply_rotation, rotation_between
from scenetiq.reconstruction.scene_geometry import SceneGeometry
from scenetiq.reconstruction.view_data import FusedGeometry, ViewData

TRUTH_UP = (0.0, 0.0, 1.0)


def mesh_point_spacing(vertices: npt.ArrayLike, triangles: npt.ArrayLike) -> float:
    points = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(triangles, dtype=np.int64)
    edges = points[faces] - points[np.roll(faces, 1, axis=1)]
    return float(np.median(np.linalg.norm(edges, axis=2)))


def mesh_scene(
    vertices: npt.ArrayLike,
    colors: npt.ArrayLike,
    triangles: npt.ArrayLike,
    views: ViewData,
    up: npt.ArrayLike = TRUTH_UP,
    views_aligned: bool = False,
) -> SceneGeometry:
    geometry = FusedGeometry(
        vertices=np.asarray(vertices, dtype=np.float32),
        colors=np.asarray(colors, dtype=np.uint8),
        triangles=np.asarray(triangles, dtype=np.int32),
    )
    rotated, rotated_views = apply_rotation(geometry, views, rotation_between(up, CONVENTIONAL_UP))
    return SceneGeometry(
        points=rotated.vertices,
        colors=rotated.colors,
        triangles=rotated.triangles,
        views=views if views_aligned else rotated_views,
        point_spacing=mesh_point_spacing(rotated.vertices, rotated.triangles),
        gravity_aligned=True,
    )


def truth_instance_map(instance: npt.ArrayLike) -> InstanceMap:
    ids = np.asarray(instance, dtype=np.int32)
    return InstanceMap(ids, {int(i): 1.0 for i in np.unique(ids[ids >= 0])})
