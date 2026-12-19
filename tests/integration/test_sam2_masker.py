import threading
from pathlib import Path

import pytest

from scenetiq.infrastructure.models.sam2_masker import segment_photos

PATHS = [Path(str(number)) for number in range(6)]


def test_photos_keep_their_order_and_are_segmented_on_the_calling_thread() -> None:
    threads: set[int] = set()
    ticks: list[int] = []

    def segment(photo: int) -> int:
        threads.add(threading.get_ident())
        return photo * 10

    result = segment_photos(
        PATHS,
        lambda path: int(path.name),
        segment,
        lambda found: found + 1,
        lambda: ticks.append(1),
    )
    assert result == [1, 11, 21, 31, 41, 51]
    assert threads == {threading.get_ident()}
    assert len(ticks) == len(PATHS)


def test_no_photos_give_no_masks() -> None:
    assert segment_photos([], str, str, str) == []


def test_a_cancel_stops_before_the_next_photo() -> None:
    segmented: list[str] = []
    ticks = iter([None, None])

    def segment(photo: str) -> str:
        segmented.append(photo)
        return photo

    with pytest.raises(StopIteration):
        segment_photos(PATHS, lambda path: path.name, segment, str, lambda: next(ticks))
    assert segmented == ["0", "1"]


def test_a_failure_while_finishing_is_raised() -> None:
    def finish(photo: str) -> str:
        raise ValueError(f"photo {photo}")

    with pytest.raises(ValueError, match="photo 0"):
        segment_photos(PATHS, lambda path: path.name, str, finish)
