from scenetiq.pipeline.models.resident_model import ResidentModel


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
