from collections.abc import Callable

import numpy as np
import pytest

from scenetiq.application.perception.perception_layer import PerceptionLayer
from scenetiq.application.reconstruction.reconstruction_layer import ReconstructionLayer
from scenetiq.domain.capture import View
from scenetiq.domain.scene_geometry import ViewData
from scenetiq_eval.layer_factory import RUNS, Mesh, RunInputs, create_layer_methods
from scenetiq_eval.truth_layers import TruthPerception, TruthReconstruction
from tests.support.fakes import FakePlaneFinder, FakeUpEstimator


class UnusedReconstructor:
    def reconstruct(self, views: list[View]) -> ViewData:
        raise AssertionError("creating the layers runs no model")


class UnusedMasker:
    def masks_for(self, view_data, image_paths, checkpoint):
        raise AssertionError("creating the layers runs no model")


MESH: Mesh = {
    "vertices": np.zeros((3, 3)),
    "colors": np.zeros((3, 3), np.uint8),
    "triangles": np.array([[0, 1, 2]]),
    "instance": np.array([0, 0, 1]),
}


def no_mesh() -> Mesh:
    raise AssertionError("this run needs no mesh")


def run_inputs(load_mesh: Callable[[], Mesh]) -> RunInputs:
    return RunInputs(
        reconstructor=UnusedReconstructor(),
        truth_reconstructor=UnusedReconstructor(),
        up_estimator=FakeUpEstimator([[0.0, -1.0, 0.0]]),
        plane_finder=FakePlaneFinder(),
        masker=UnusedMasker(),
        load_mesh=load_mesh,
        mask_views=7,
    )


def test_the_run_names_are_fixed() -> None:
    assert RUNS == ("photos", "gt", "gt-mesh", "gt-instances")


@pytest.mark.parametrize(("run", "uses_truth"), [("photos", False), ("gt", True)])
def test_runs_without_a_mesh_differ_in_their_views(run: str, uses_truth: bool) -> None:
    inputs = run_inputs(no_mesh)
    methods = create_layer_methods(run, inputs)
    assert isinstance(methods.reconstruction, ReconstructionLayer)
    expected = inputs.truth_reconstructor if uses_truth else inputs.reconstructor
    assert methods.reconstruction.reconstructor is expected
    assert methods.reconstruction.up_estimator is inputs.up_estimator
    assert methods.reconstruction.plane_finder is inputs.plane_finder


@pytest.mark.parametrize("run", ["photos", "gt", "gt-mesh"])
def test_segmenting_runs_use_the_masker_and_its_view_limit(run: str) -> None:
    inputs = run_inputs(lambda: MESH)
    methods = create_layer_methods(run, inputs)
    assert isinstance(methods.perception, PerceptionLayer)
    assert methods.perception.masker is inputs.masker
    assert methods.perception.mask_views == 7


@pytest.mark.parametrize("run", ["gt-mesh", "gt-instances"])
def test_mesh_runs_reconstruct_from_the_mesh_and_the_true_views(run: str) -> None:
    inputs = run_inputs(lambda: MESH)
    methods = create_layer_methods(run, inputs)
    assert isinstance(methods.reconstruction, TruthReconstruction)
    assert methods.reconstruction.reconstructor is inputs.truth_reconstructor
    assert methods.reconstruction.vertices is MESH["vertices"]
    assert methods.reconstruction.colors is MESH["colors"]
    assert methods.reconstruction.triangles is MESH["triangles"]


def test_gt_instances_takes_the_instances_from_the_mesh() -> None:
    methods = create_layer_methods("gt-instances", run_inputs(lambda: MESH))
    assert isinstance(methods.perception, TruthPerception)
    assert methods.perception.instance is MESH["instance"]
