from scenetiq.infrastructure.models.resident_model import ResidentModel


def test_loads_once_and_shares_the_model() -> None:
    loads: list[object] = []

    def load() -> object:
        loads.append(object())
        return loads[-1]

    resident = ResidentModel(load)
    with resident.use() as first:
        pass
    with resident.use() as second:
        pass
    assert len(loads) == 1
    assert first is second is loads[0]


def test_parked_moves_a_loaded_model_away_and_back() -> None:
    moves: list[tuple[object, str]] = []
    resident = ResidentModel(object, lambda model, device: moves.append((model, device)))
    with resident.parked():
        pass
    assert moves == []
    with resident.use() as model:
        pass
    with resident.parked():
        assert moves == [(model, "cpu")]
    assert moves == [(model, "cpu"), (model, "cuda")]


def test_parked_returns_the_model_when_the_work_fails() -> None:
    moves: list[str] = []
    resident = ResidentModel(object, lambda model, device: moves.append(device))
    with resident.use():
        pass
    try:
        with resident.parked():
            raise RuntimeError("out of memory")
    except RuntimeError:
        pass
    assert moves == ["cpu", "cuda"]
