from __future__ import annotations

import json
import os
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, get_args, get_origin, get_type_hints

DEFAULT_STORAGE_ROOT = Path("./database")
VLM_BACKENDS = ("local", "openrouter")


@dataclass(frozen=True)
class Settings:
    storage_root: Path
    token: str = field(repr=False)
    min_views: int = 1
    max_views: int = 2000
    view_stride: int = 1
    vlm_backend: str = "local"
    openrouter_api_key: str = field(default="", repr=False)
    cors_origins: list[str] = field(
        default_factory=lambda: ["http://localhost:3000", "http://127.0.0.1:3000"]
    )

    def __post_init__(self) -> None:
        if self.min_views < 1:
            raise ValueError(f"min_views must be at least 1, got {self.min_views}")
        if self.min_views > self.max_views:
            raise ValueError(
                f"min_views ({self.min_views}) must not exceed max_views ({self.max_views})"
            )
        if self.view_stride < 1:
            raise ValueError(f"view_stride must be at least 1, got {self.view_stride}")
        if self.vlm_backend not in VLM_BACKENDS:
            raise ValueError(f"vlm_backend must be one of {VLM_BACKENDS}, got {self.vlm_backend!r}")

    @classmethod
    def from_overrides(cls, token: str, overrides: Mapping[str, Any]) -> Settings:
        for secret in ("token", "openrouter_api_key"):
            if secret in overrides:
                raise ValueError(f"{secret} must not be in the config; it is a secret")
        values = _field_values(cls, overrides)
        values.setdefault("storage_root", DEFAULT_STORAGE_ROOT)
        return cls(token=token, **values)

    @classmethod
    def from_env(cls) -> Settings:
        token = os.environ.get("SCENETIQ_TOKEN")
        if not token:
            raise RuntimeError("SCENETIQ_TOKEN must be set")
        settings = cls.from_overrides(token, overrides_from_json(os.environ.get("SCENETIQ_CONFIG")))
        return replace(settings, openrouter_api_key=os.environ.get("OPENROUTER_API_KEY", ""))


def overrides_from_json(raw: str | None) -> dict[str, Any]:
    if not raw:
        return {}
    try:
        overrides = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"SCENETIQ_CONFIG is not valid JSON: {exc}") from exc
    if not isinstance(overrides, dict):
        raise ValueError(f"SCENETIQ_CONFIG must be a JSON object, got {raw!r}")
    return overrides


def _field_values(cls: type, overrides: Mapping[str, Any]) -> dict[str, Any]:
    hints = get_type_hints(cls)
    unknown = [key for key in overrides if key not in hints]
    if unknown:
        raise ValueError(f"unknown config key: {', '.join(unknown)}")
    return {key: _typed_value(hints[key], value, key) for key, value in overrides.items()}


def _typed_value(hint: Any, value: Any, name: str) -> Any:
    if hint is Path:
        if isinstance(value, str):
            return Path(value)
    elif get_origin(hint) is list:
        if isinstance(value, list):
            element = get_args(hint)[0]
            return [_typed_value(element, item, name) for item in value]
    elif type(value) is hint:
        return value
    raise ValueError(f"config value {name} has the wrong type: {value!r}")
