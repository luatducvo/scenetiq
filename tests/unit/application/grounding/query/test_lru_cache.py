import pytest

from scenetiq.application.grounding.query.lru_cache import LruCache


def test_lru_cache_makes_each_key_once_and_drops_the_oldest() -> None:
    made: list[str] = []
    cache: LruCache[str, str] = LruCache(2)

    def make(key: str) -> str:
        made.append(key)
        return key.upper()

    assert cache.get_or_make("a", lambda: make("a")) == "A"
    assert cache.get_or_make("a", lambda: make("a")) == "A"
    cache.get_or_make("b", lambda: make("b"))
    cache.get_or_make("a", lambda: make("a"))
    cache.get_or_make("c", lambda: make("c"))
    cache.get_or_make("b", lambda: make("b"))
    assert made == ["a", "b", "c", "b"]


def test_lru_cache_keeps_nothing_when_making_fails() -> None:
    cache: LruCache[str, str] = LruCache(2)

    def fail() -> str:
        raise ValueError("no")

    for _ in range(2):
        with pytest.raises(ValueError, match="no"):
            cache.get_or_make("a", fail)
    assert cache.get_or_make("a", lambda: "A") == "A"


def test_lru_cache_put_stores_and_contains_reports() -> None:
    cache: LruCache[str, str] = LruCache(1)
    cache.put("a", "A")
    assert "a" in cache
    assert cache.get_or_make("a", lambda: "other") == "A"
    cache.put("b", "B")
    assert "a" not in cache
    assert "b" in cache
