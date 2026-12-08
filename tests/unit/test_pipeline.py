import pytest

from scenetiq.perception.layer import MaskClusteringPerception, SuperpointPerception
from scenetiq.pipeline import choose_perception, choose_reconstruction
from scenetiq.reconstruction.fusion import VOXEL_SIZE
from scenetiq.reconstruction.layer import (
    CLOUD_VOXEL_SIZE,
    CloudReconstruction,
    FusedReconstruction,
)
from tests.support.fakes import FakeUpEstimator


class FakeMasker:
    def masks_for(self, view_data, image_paths, checkpoint):
        return []


class FakeReconstructor:
    def reconstruct(self, views):
        raise NotImplementedError


def test_fused_reconstruction_is_the_default_choice() -> None:
    method = choose_reconstruction("fused", FakeReconstructor(), FakeUpEstimator([]))
    assert isinstance(method, FusedReconstruction)
    assert method.voxel_size == VOXEL_SIZE


def test_cloud_reconstruction_uses_its_own_voxel() -> None:
    method = choose_reconstruction("cloud", FakeReconstructor(), FakeUpEstimator([]))
    assert isinstance(method, CloudReconstruction)
    assert method.voxel_size == CLOUD_VOXEL_SIZE


def test_perception_choices() -> None:
    assert isinstance(choose_perception("superpoint", FakeMasker()), SuperpointPerception)
    assert isinstance(choose_perception("maskclustering", FakeMasker()), MaskClusteringPerception)


def test_unknown_methods_are_refused() -> None:
    with pytest.raises(ValueError, match="reconstruction must be one of"):
        choose_reconstruction("mesh", FakeReconstructor(), FakeUpEstimator([]))
    with pytest.raises(ValueError, match="perception must be one of"):
        choose_perception("sam", FakeMasker())
