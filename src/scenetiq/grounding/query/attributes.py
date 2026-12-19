import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from scenetiq.domain.instance import Instance

ATTRIBUTE_WEIGHT = 0.5

_COLOR_SPREAD = 20.0

_UNKNOWN_COLOR_SCORE = 0.5

PALETTE: dict[str, tuple[int, int, int]] = {
    "black": (25, 25, 25),
    "white": (235, 235, 235),
    "gray": (128, 128, 128),
    "red": (190, 35, 35),
    "orange": (235, 135, 40),
    "yellow": (230, 210, 60),
    "green": (60, 140, 70),
    "blue": (45, 85, 190),
    "purple": (115, 60, 150),
    "pink": (235, 150, 185),
    "brown": (115, 75, 45),
    "beige": (215, 195, 160),
}

_COLOR_WORDS = {name: name for name in PALETTE} | {
    "grey": "gray",
    "silver": "gray",
    "tan": "beige",
    "cream": "beige",
    "navy": "blue",
    "violet": "purple",
    "gold": "yellow",
    "golden": "yellow",
}

_UP = 1

_FOOTPRINT = [0, 2]


def _sides(inst: Instance) -> np.ndarray:
    return np.maximum(np.asarray(inst.bbox_max - inst.bbox_min, dtype=np.float64), 1e-6)


def _volume(inst: Instance) -> float:
    return float(np.prod(_sides(inst)))


def _height(inst: Instance) -> float:
    return float(_sides(inst)[_UP])


def _width(inst: Instance) -> float:
    return float(_sides(inst)[_FOOTPRINT].max())


def _length(inst: Instance) -> float:
    footprint = _sides(inst)[_FOOTPRINT]
    return float(footprint.max() / footprint.min())


def _flatness(inst: Instance) -> float:
    return _width(inst) / _height(inst)


_MEASURE_WORDS: dict[str, tuple[Callable[[Instance], float], bool]] = {
    "large": (_volume, True),
    "big": (_volume, True),
    "huge": (_volume, True),
    "small": (_volume, False),
    "little": (_volume, False),
    "tiny": (_volume, False),
    "tall": (_height, True),
    "short": (_height, False),
    "wide": (_width, True),
    "narrow": (_width, False),
    "long": (_length, True),
    "flat": (_flatness, True),
}


@dataclass(frozen=True)
class PhraseAttributes:
    colors: tuple[str, ...] = ()
    measures: tuple[str, ...] = ()

    def __bool__(self) -> bool:
        return bool(self.colors or self.measures)


def phrase_attributes(phrase: str, categories: Sequence[str] = ()) -> PhraseAttributes:
    named = {w for kind in categories for w in re.findall(r"[a-z]+", kind.lower())}
    words = [w for w in re.findall(r"[a-z]+", phrase.lower()) if w not in named]
    colors = tuple(dict.fromkeys(_COLOR_WORDS[w] for w in words if w in _COLOR_WORDS))
    measures = tuple(dict.fromkeys(w for w in words if w in _MEASURE_WORDS))
    return PhraseAttributes(colors, measures)


def srgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    c = np.asarray(rgb, dtype=np.float64) / 255.0
    linear = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    xyz = linear @ np.array(
        [[0.4124, 0.2126, 0.0193], [0.3576, 0.7152, 0.1192], [0.1805, 0.0722, 0.9505]]
    )
    xyz = xyz / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > (6 / 29) ** 3, np.cbrt(xyz), xyz / (3 * (6 / 29) ** 2) + 4 / 29)
    return np.stack(
        [116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])],
        axis=-1,
    )


_PALETTE_NAMES = list(PALETTE)
_PALETTE_LAB = srgb_to_lab(np.array([PALETTE[n] for n in _PALETTE_NAMES]))


def color_likelihoods(rgb: Sequence[int]) -> dict[str, float]:
    lab = srgb_to_lab(np.asarray(rgb, dtype=np.float64))
    distance = np.linalg.norm(_PALETTE_LAB - lab, axis=1)
    weight = np.exp(-(distance**2) / (2 * _COLOR_SPREAD**2))
    total = float(weight.sum())
    if total <= 0.0:
        weight = (distance == distance.min()).astype(np.float64)
        total = float(weight.sum())
    return {n: float(w) / total for n, w in zip(_PALETTE_NAMES, weight, strict=True)}


def _rank_scores(values: Sequence[float], highest_first: bool) -> list[float]:
    if len(values) < 2:
        return [1.0] * len(values)
    array = np.asarray(values, dtype=np.float64)
    order = array if highest_first else -array
    ranks = np.array([float((order < v).sum() + ((order == v).sum() - 1) / 2) for v in order])
    return (ranks / (len(values) - 1)).tolist()


def _color_scores(candidates: Sequence[Instance], colors: Sequence[str]) -> list[float]:
    raw = [
        _UNKNOWN_COLOR_SCORE
        if inst.color is None
        else sum(color_likelihoods(inst.color)[c] for c in colors)
        for inst in candidates
    ]
    top = max(raw)
    return [r / top if top > 0.0 else 1.0 for r in raw]


def attribute_factors(
    attributes: PhraseAttributes, candidates: Sequence[Instance], weight: float = ATTRIBUTE_WEIGHT
) -> dict[int, float]:
    if not attributes or not candidates:
        return {}
    scores = [np.ones(len(candidates))]
    if attributes.colors:
        scores.append(np.asarray(_color_scores(candidates, attributes.colors)))
    for word in attributes.measures:
        measure, highest_first = _MEASURE_WORDS[word]
        scores.append(np.asarray(_rank_scores([measure(c) for c in candidates], highest_first)))
    factors = np.prod([(1.0 - weight) + weight * s for s in scores], axis=0)
    return {inst.instance_id: float(f) for inst, f in zip(candidates, factors, strict=True)}
