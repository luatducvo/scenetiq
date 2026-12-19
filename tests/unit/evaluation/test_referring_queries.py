from scenetiq.evaluation.eval_query import EvalQuery
from scenetiq.evaluation.query_vocabulary import KINDS, SCENE_GROUPS, QueryGroup


def test_a_referring_query_round_trips_its_tags() -> None:
    query = EvalQuery(
        query_id="nr3d:scene0000_00:1",
        text="the stool on the left",
        group=QueryGroup.REFERRING,
        kind="nr3d",
        targets=(28,),
        class_names=("stool",),
        tags=("hard", "view_dep"),
    )
    again = EvalQuery.from_json(query.to_json())
    assert again == query
    assert again.viewer is None


def test_stored_queries_without_tags_still_load() -> None:
    raw = {
        "query_id": "semantic:name:cup",
        "text": "cup",
        "group": "semantic",
        "kind": "name",
        "targets": [1],
    }
    assert EvalQuery.from_json(raw).tags == ()


def test_referring_is_not_a_scene_group() -> None:
    assert QueryGroup.REFERRING not in SCENE_GROUPS
    assert KINDS[QueryGroup.REFERRING] == ("scanrefer", "nr3d")
