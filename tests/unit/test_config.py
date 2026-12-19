from pathlib import Path

import pytest

from scenetiq.config import DEFAULT_STORAGE_ROOT, Settings, overrides_from_json


def test_from_overrides_uses_defaults() -> None:
    settings = Settings.from_overrides("secret", {})
    assert settings.token == "secret"
    assert settings.storage_root == DEFAULT_STORAGE_ROOT
    assert settings.view_stride == 1


def test_from_overrides_converts_paths_and_lists() -> None:
    settings = Settings.from_overrides(
        "t", {"storage_root": "/srv/scenes", "cors_origins": ["https://viewer.example"]}
    )
    assert settings.storage_root == Path("/srv/scenes")
    assert settings.cors_origins == ["https://viewer.example"]


def test_from_overrides_refuses_the_token() -> None:
    with pytest.raises(ValueError, match="token must not be in the config"):
        Settings.from_overrides("t", {"token": "leaked"})


def test_the_openrouter_key_comes_only_from_the_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(ValueError, match="openrouter_api_key must not be in the config"):
        Settings.from_overrides("t", {"openrouter_api_key": "leaked"})
    monkeypatch.setenv("SCENETIQ_TOKEN", "t")
    monkeypatch.setenv("OPENROUTER_API_KEY", "private-key")
    settings = Settings.from_env()
    assert settings.openrouter_api_key == "private-key"
    assert "private-key" not in repr(settings)


def test_from_overrides_refuses_unknown_keys() -> None:
    with pytest.raises(ValueError, match="unknown config key: colour, size"):
        Settings.from_overrides("t", {"colour": 1, "size": 2})


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("max_views", "10"),
        ("max_views", True),
        ("max_views", 10.0),
        ("storage_root", 5),
        ("cors_origins", "https://viewer.example"),
        ("cors_origins", [1]),
    ],
)
def test_from_overrides_refuses_wrong_types(key: str, value: object) -> None:
    with pytest.raises(ValueError, match=f"config value {key} has the wrong type"):
        Settings.from_overrides("t", {key: value})


@pytest.mark.parametrize(
    ("values", "message"),
    [
        ({"min_views": 0}, "min_views must be at least 1"),
        ({"min_views": 5, "max_views": 4}, "must not exceed max_views"),
        ({"view_stride": 0}, "view_stride must be at least 1"),
    ],
)
def test_settings_checks_its_limits(values: dict[str, object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        Settings.from_overrides("t", values)


@pytest.mark.parametrize("raw", [None, ""])
def test_overrides_from_json_without_config(raw: str | None) -> None:
    assert overrides_from_json(raw) == {}


def test_overrides_from_json_reads_an_object() -> None:
    assert overrides_from_json('{"view_stride": 3}') == {"view_stride": 3}


def test_overrides_from_json_refuses_broken_json() -> None:
    with pytest.raises(ValueError, match="not valid JSON"):
        overrides_from_json("{")


def test_overrides_from_json_refuses_a_non_object() -> None:
    with pytest.raises(ValueError, match="must be a JSON object"):
        overrides_from_json("[1, 2]")


def test_from_env_needs_a_token(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SCENETIQ_TOKEN", raising=False)
    with pytest.raises(RuntimeError, match="SCENETIQ_TOKEN must be set"):
        Settings.from_env()


def test_from_env_needs_the_openrouter_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SCENETIQ_TOKEN", "secret")
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="OPENROUTER_API_KEY must be set"):
        Settings.from_env()


def test_from_env_reads_token_and_config(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SCENETIQ_TOKEN", "secret")
    monkeypatch.setenv("OPENROUTER_API_KEY", "private-key")
    monkeypatch.setenv("SCENETIQ_CONFIG", '{"view_stride": 2}')
    settings = Settings.from_env()
    assert settings.token == "secret"
    assert settings.view_stride == 2
