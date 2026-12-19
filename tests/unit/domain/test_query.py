import numpy as np
import pytest

from scenetiq.domain.camera import Viewer, camera_viewer
from scenetiq.domain.query import (
    MAX_CONSTRAINTS,
    MAX_QUERY_OBJECTS,
    Constraint,
    ParsedQuery,
    QueryObject,
    Relation,
)

CHAIR = QueryObject("a", "chair")
WINDOW = QueryObject("b", "window")
DOOR = QueryObject("c", "door")


def test_a_valid_query_keeps_its_parts() -> None:
    near = Constraint(Relation.NEAR, "a", ("b",))
    parsed = ParsedQuery((CHAIR, WINDOW), "a", (near,), ("left of",))
    assert parsed.constraints == (near,)
    assert parsed.unsupported == ("left of",)


@pytest.mark.parametrize(
    ("objects", "target", "constraints", "message"),
    [
        ((), "a", (), "at least one object"),
        (
            tuple(QueryObject(str(i), "x") for i in range(MAX_QUERY_OBJECTS + 1)),
            "0",
            (),
            f"at most {MAX_QUERY_OBJECTS} objects",
        ),
        (
            (CHAIR, WINDOW),
            "a",
            (Constraint(Relation.NEAR, "a", ("b",)),) * (MAX_CONSTRAINTS + 1),
            f"at most {MAX_CONSTRAINTS} constraints",
        ),
        ((CHAIR, QueryObject("a", "table")), "a", (), "repeats an object id"),
        ((CHAIR,), "z", (), "is not one of the objects"),
        ((CHAIR,), "a", (Constraint(Relation.NEAR, "a", ("z",)),), "which is not listed"),
        ((CHAIR, WINDOW), "a", (Constraint(Relation.NEAR, "a", ()),), "takes 1 Anchor"),
        ((CHAIR,), "a", (Constraint(Relation.LARGEST, "a", ("a",)),), "takes 0 Anchor"),
        ((CHAIR, WINDOW), "a", (Constraint(Relation.NEAR, "a", ("a",)),), "its own Anchor"),
        (
            (CHAIR, WINDOW, DOOR),
            "a",
            (Constraint(Relation.BETWEEN, "a", ("b", "b")),),
            "names one Anchor twice",
        ),
    ],
)
def test_invalid_queries_are_refused(
    objects: tuple[QueryObject, ...],
    target: str,
    constraints: tuple[Constraint, ...],
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        ParsedQuery(objects, target, constraints)


@pytest.mark.parametrize("relation", list(Relation))
def test_anchor_count(relation: Relation) -> None:
    expected = {
        Relation.BETWEEN: 2,
        Relation.LARGEST: 0,
        Relation.SMALLEST: 0,
        Relation.TALLEST: 0,
        Relation.LOWEST: 0,
        Relation.LEFTMOST: 0,
        Relation.RIGHTMOST: 0,
        Relation.MIDDLE: 0,
    }.get(relation, 1)
    assert relation.anchor_count == expected


def test_an_ordinal_needs_a_relation_that_picks_one_of_a_kind() -> None:
    assert Constraint(Relation.RIGHTMOST, "a", (), 2).ordinal == 2
    with pytest.raises(ValueError, match="takes no ordinal"):
        Constraint(Relation.NEAR, "a", ("b",), 2)
    with pytest.raises(ValueError, match="an ordinal runs from 1"):
        Constraint(Relation.LARGEST, "a", (), 0)


def test_a_camera_pose_gives_a_viewer_looking_along_its_optical_axis() -> None:
    pose = np.eye(4, dtype=np.float32)
    pose[:3, 3] = (1.0, 2.0, 3.0)
    assert camera_viewer(pose) == Viewer((1.0, 2.0, 3.0), (0.0, 0.0, 1.0))
