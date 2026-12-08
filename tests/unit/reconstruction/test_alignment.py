import numpy as np
import pytest

from scenetiq.domain.scene import Camera
from scenetiq.reconstruction import alignment
from scenetiq.reconstruction.alignment import (
    CONVENTIONAL_UP,
    PlaneCandidate,
    apply_rotation,
    evenly_spaced_views,
    find_up_consensus,
    gravity_align,
    rotation_between,
    select_plane,
)
from scenetiq.reconstruction.view_data import FusedGeometry, ViewData
from tests.support.fakes import FakeUpEstimator

QUARTER_TURN_Z = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])


@pytest.mark.parametrize(
    ("source", "target"),
    [
        ((0.0, 1.0, 0.0), (0.0, -1.0, 0.0)),
        ((1.0, 0.0, 0.0), (1.0, 0.0, 0.0)),
        ((1.0, 2.0, 3.0), (0.0, -1.0, 0.0)),
        ((0.0, 0.0, 2.0), (1.0, 1.0, 0.0)),
    ],
)
def test_rotation_between_is_a_rotation_onto_the_target(
    source: tuple[float, ...], target: tuple[float, ...]
) -> None:
    rot = rotation_between(source, target)
    np.testing.assert_allclose(rot @ rot.T, np.eye(3), atol=1e-9)
    assert np.linalg.det(rot) == pytest.approx(1.0)
    unit = np.asarray(target) / np.linalg.norm(target)
    np.testing.assert_allclose(
        rot @ (np.asarray(source) / np.linalg.norm(source)), unit, atol=1e-12
    )


def test_up_consensus_of_agreeing_views() -> None:
    ups = [[0.0, -1.0, 0.0], [0.05, -1.0, 0.0], [0.0, -1.0, 0.05], [0.0, -1.0, 0.0]]
    consensus = find_up_consensus([*ups, [1.0, 0.0, 0.0]], 10.0, 0.5)
    assert consensus.fraction == pytest.approx(0.8)
    assert consensus.direction is not None
    np.testing.assert_allclose(consensus.direction, [0.0, -1.0, 0.0], atol=0.03)


def test_up_consensus_needs_more_than_the_fraction() -> None:
    split = find_up_consensus([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], 10.0, 0.5)
    assert split.direction is None
    assert split.fraction == 0.5
    assert find_up_consensus(np.zeros((0, 3)), 10.0, 0.5).direction is None


def test_select_plane_turns_the_normal_to_up() -> None:
    floor = PlaneCandidate(normal=np.array([0.0, 1.0, 0.0]), fraction=0.4)
    chosen = select_plane([floor], (0.0, -1.0, 0.0), 10.0, 0.05)
    assert chosen is not None
    np.testing.assert_allclose(chosen.normal, [0.0, -1.0, 0.0])


def test_select_plane_skips_tilted_and_small_planes() -> None:
    tilted = PlaneCandidate(normal=np.array([1.0, 1.0, 0.0]) / np.sqrt(2.0), fraction=0.6)
    small = PlaneCandidate(normal=np.array([0.0, -1.0, 0.0]), fraction=0.01)
    wall = PlaneCandidate(normal=np.array([1.0, 0.0, 0.0]), fraction=0.5)
    floor = PlaneCandidate(normal=np.array([0.0, -1.0, 0.0]), fraction=0.2)
    assert select_plane([tilted, small, wall], (0.0, -1.0, 0.0), 10.0, 0.05) is None
    chosen = select_plane([tilted, small, wall, floor], (0.0, -1.0, 0.0), 10.0, 0.05)
    assert chosen is not None
    assert chosen.fraction == floor.fraction
    np.testing.assert_allclose(chosen.normal, floor.normal)


def test_evenly_spaced_views() -> None:
    assert evenly_spaced_views(5, 12) == [0, 1, 2, 3, 4]
    assert evenly_spaced_views(10, 4) == [0, 3, 6, 9]


def camera(c2w: np.ndarray | None = None) -> Camera:
    intrinsics = np.array([[100.0, 0.0, 2.0], [0.0, 120.0, 2.0], [0.0, 0.0, 1.0]], np.float32)
    pose = np.eye(4, dtype=np.float32) if c2w is None else c2w.astype(np.float32)
    return Camera(cam_to_world=pose, intrinsics=intrinsics, width=4, height=4)


def scene(view_count: int) -> tuple[FusedGeometry, ViewData]:
    geometry = FusedGeometry(
        vertices=np.array([[1.0, 0.0, 0.0]], np.float32),
        colors=np.zeros((1, 3), np.uint8),
        triangles=np.zeros((0, 3), np.int32),
    )
    view_data = ViewData(
        images=np.zeros((view_count, 4, 4, 3), np.uint8),
        depth=np.zeros((view_count, 4, 4), np.float32),
        cameras=[camera() for _ in range(view_count)],
    )
    return geometry, view_data


def test_apply_rotation_moves_points_and_cameras() -> None:
    geometry, view_data = scene(1)
    rotated, moved = apply_rotation(geometry, view_data, QUARTER_TURN_Z)
    np.testing.assert_allclose(rotated.vertices, [[0.0, 1.0, 0.0]], atol=1e-6)
    np.testing.assert_allclose(moved.cameras[0].cam_to_world[:3, :3], QUARTER_TURN_Z)
    assert moved.depth is view_data.depth


def test_gravity_align_rotates_the_agreed_up_to_conventional_up(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(alignment, "find_planes", lambda _: [])
    geometry, view_data = scene(2)
    estimator = FakeUpEstimator([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    aligned_geometry, _, aligned = gravity_align(geometry, view_data, estimator)
    assert aligned
    np.testing.assert_allclose(aligned_geometry.vertices, [CONVENTIONAL_UP], atol=1e-6)
    ((_, focals),) = estimator.calls
    np.testing.assert_allclose(focals, [110.0, 110.0])


def test_gravity_align_leaves_a_scene_without_consensus(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(alignment, "find_planes", lambda _: [])
    geometry, view_data = scene(2)
    estimator = FakeUpEstimator([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    same_geometry, same_views, aligned = gravity_align(geometry, view_data, estimator)
    assert not aligned
    assert same_geometry is geometry
    assert same_views is view_data
