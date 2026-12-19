from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import NamedTuple

import numpy.typing as npt

from scenetiq.application.perception.perception_layer import PerceptionLayer
from scenetiq.application.perception.ports import Masker, PerceptionMethod
from scenetiq.application.reconstruction.ports import (
    PlaneFinder,
    ReconstructionMethod,
    Reconstructor,
    UpEstimator,
)
from scenetiq.application.reconstruction.reconstruction_layer import ReconstructionLayer
from scenetiq_eval.truth_layers import TruthPerception, TruthReconstruction

Mesh = Mapping[str, npt.ArrayLike]


@dataclass(frozen=True)
class RunInputs:
    reconstructor: Reconstructor
    truth_reconstructor: Reconstructor
    up_estimator: UpEstimator
    plane_finder: PlaneFinder
    masker: Masker
    load_mesh: Callable[[], Mesh]
    mask_views: int | None = None


class LayerMethods(NamedTuple):
    reconstruction: ReconstructionMethod
    perception: PerceptionMethod


def _photos(inputs: RunInputs) -> LayerMethods:
    return LayerMethods(
        ReconstructionLayer(inputs.reconstructor, inputs.up_estimator, inputs.plane_finder),
        _segmenting(inputs),
    )


def _truth_views(inputs: RunInputs) -> LayerMethods:
    return LayerMethods(
        ReconstructionLayer(inputs.truth_reconstructor, inputs.up_estimator, inputs.plane_finder),
        _segmenting(inputs),
    )


def _truth_mesh(inputs: RunInputs) -> LayerMethods:
    return LayerMethods(_mesh_reconstruction(inputs, inputs.load_mesh()), _segmenting(inputs))


def _truth_instances(inputs: RunInputs) -> LayerMethods:
    mesh = inputs.load_mesh()
    return LayerMethods(_mesh_reconstruction(inputs, mesh), TruthPerception(mesh["instance"]))


def _segmenting(inputs: RunInputs) -> PerceptionLayer:
    return PerceptionLayer(inputs.masker, mask_views=inputs.mask_views)


def _mesh_reconstruction(inputs: RunInputs, mesh: Mesh) -> TruthReconstruction:
    return TruthReconstruction(
        inputs.truth_reconstructor, mesh["vertices"], mesh["colors"], mesh["triangles"]
    )


_FACTORIES: dict[str, Callable[[RunInputs], LayerMethods]] = {
    "photos": _photos,
    "gt": _truth_views,
    "gt-mesh": _truth_mesh,
    "gt-instances": _truth_instances,
}

RUNS = tuple(_FACTORIES)


def create_layer_methods(run: str, inputs: RunInputs) -> LayerMethods:
    return _FACTORIES[run](inputs)
