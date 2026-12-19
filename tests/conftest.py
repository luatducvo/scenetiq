from pathlib import Path

import pytest

LAYERS = ("unit", "integration", "architecture")

_TESTS_ROOT = Path(__file__).parent


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    for item in items:
        layer = item.path.relative_to(_TESTS_ROOT).parts[0]
        if layer in LAYERS:
            item.add_marker(layer)
