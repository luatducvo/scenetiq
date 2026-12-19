from __future__ import annotations

import colorsys
from collections.abc import Sequence
from enum import StrEnum

import numpy as np
import numpy.typing as npt


class QueryGroup(StrEnum):
    SEMANTIC = "semantic"
    ATTRIBUTE = "attribute"
    SPATIAL = "spatial"
    COMPOSITIONAL = "compositional"
    REFERRING = "referring"


GROUP_TITLES: dict[QueryGroup, str] = {
    QueryGroup.SEMANTIC: "A. Semantic / Category-based Grounding",
    QueryGroup.ATTRIBUTE: "B. Attribute-based Grounding",
    QueryGroup.SPATIAL: "C. Spatial Relationship Grounding",
    QueryGroup.COMPOSITIONAL: "D. Compositional Grounding",
    QueryGroup.REFERRING: "E. Referring expressions (ScanRefer, Nr3D)",
}

KINDS: dict[QueryGroup, tuple[str, ...]] = {
    QueryGroup.SEMANTIC: ("name", "long_tail", "synonym", "absent"),
    QueryGroup.ATTRIBUTE: ("color", "size", "shape", "material", "appearance", "color+size"),
    QueryGroup.SPATIAL: (
        "above",
        "below",
        "on",
        "under",
        "left",
        "right",
        "next_to",
        "near",
        "far_from",
        "in_front_of",
        "behind",
        "inside",
        "on_top_of",
        "between",
    ),
    QueryGroup.COMPOSITIONAL: ("attribute+spatial", "spatial+spatial", "attribute_anchor"),
    QueryGroup.REFERRING: ("scanrefer", "nr3d"),
}

SCENE_GROUPS: tuple[QueryGroup, ...] = tuple(g for g in QueryGroup if g is not QueryGroup.REFERRING)

RELATION_FAMILIES: dict[str, str] = {
    "above": "vertical",
    "below": "vertical",
    "on": "vertical",
    "under": "vertical",
    "left": "horizontal",
    "right": "horizontal",
    "next_to": "proximity",
    "near": "proximity",
    "far_from": "proximity",
    "in_front_of": "depth",
    "behind": "depth",
    "inside": "containment",
    "on_top_of": "containment",
    "between": "multi-reference",
}

SYNONYMS: dict[str, tuple[str, ...]] = {
    "trash can": ("garbage bin", "waste basket"),
    "sofa": ("couch",),
    "tv": ("television",),
    "refrigerator": ("fridge",),
    "monitor": ("computer screen",),
    "computer tower": ("desktop computer case",),
    "office chair": ("swivel chair",),
    "bookshelf": ("bookcase",),
    "ceiling lamp": ("ceiling light",),
    "table lamp": ("desk lamp",),
    "backpack": ("rucksack",),
    "plant": ("houseplant",),
    "plant pot": ("flower pot",),
    "cup": ("mug",),
    "tap": ("faucet",),
    "socket": ("power outlet",),
    "light switch": ("wall switch",),
    "telephone": ("phone",),
    "laptop": ("notebook computer",),
    "shoes": ("sneakers",),
    "jacket": ("coat",),
    "picture": ("photo frame",),
    "painting": ("artwork",),
    "whiteboard": ("dry erase board",),
    "heater": ("radiator",),
    "blinds": ("window blinds",),
    "curtain": ("drapes",),
    "kitchen cabinet": ("kitchen cupboard",),
    "storage cabinet": ("cupboard",),
    "suitcase": ("luggage",),
    "toilet paper": ("toilet roll",),
    "paper towel": ("kitchen roll",),
    "headphones": ("headset",),
    "speaker": ("loudspeaker",),
    "keyboard": ("computer keyboard",),
    "mouse": ("computer mouse",),
    "exhaust fan": ("ventilation fan",),
    "smoke detector": ("smoke alarm",),
    "kettle": ("electric kettle",),
    "microwave": ("microwave oven",),
    "bucket": ("pail",),
    "coat hanger": ("clothes hanger",),
    "tissue box": ("box of tissues",),
    "binder": ("ring binder",),
    "bag": ("handbag",),
}

CONTAINERS = frozenset(
    {
        "cabinet",
        "kitchen cabinet",
        "storage cabinet",
        "shelf",
        "bookshelf",
        "refrigerator",
        "box",
        "basket",
        "trash can",
        "crate",
        "bucket",
        "sink",
        "rack",
        "shoe rack",
        "wardrobe",
        "drawer",
        "container",
    }
)

SURFACES = frozenset(
    {
        "table",
        "desk",
        "dining table",
        "coffee table",
        "side table",
        "bedside table",
        "nightstand",
        "counter",
        "kitchen counter",
        "shelf",
        "bookshelf",
        "cabinet",
        "kitchen cabinet",
        "storage cabinet",
        "bed",
        "sofa",
        "chair",
        "stool",
        "bench",
        "dresser",
        "refrigerator",
        "rack",
        "shoe rack",
        "windowsill",
        "tv stand",
        "ottoman",
        "washing machine",
    }
)

COVERS = frozenset(
    {
        "table",
        "desk",
        "dining table",
        "coffee table",
        "side table",
        "counter",
        "kitchen counter",
        "bed",
        "shelf",
        "sink",
        "bench",
        "chair",
        "stool",
        "sofa",
    }
)

FIXTURES = frozenset(
    {
        "window",
        "door",
        "doorframe",
        "door frame",
        "window frame",
        "windowsill",
        "curtain",
        "blinds",
        "carpet",
        "rug",
        "ceiling lamp",
        "ceiling light",
        "heater",
        "radiator",
        "whiteboard",
    }
)

RESTING_RELATIONS = frozenset({"on", "on_top_of", "under", "inside"})

ANCHOR_CLASSES: dict[str, frozenset[str]] = {
    "on": SURFACES,
    "on_top_of": SURFACES,
    "under": COVERS,
    "inside": CONTAINERS,
}

VAGUE_NAMES = frozenset(
    {"object", "objects", "item", "items", "stuff", "thing", "things", "structure", "unknown"}
)


def color_name(rgb: npt.ArrayLike) -> str:
    red, green, blue = (float(c) / 255.0 for c in np.asarray(rgb, dtype=np.float64)[:3])
    hue, saturation, value = colorsys.rgb_to_hsv(red, green, blue)
    if value < 0.2:
        return "black"
    if saturation < 0.2:
        if value > 0.75:
            return "white"
        return "gray" if value > 0.35 else "black"
    degrees = hue * 360.0
    if degrees < 15 or degrees >= 345:
        return "red"
    if degrees < 45:
        return "brown" if value < 0.6 else "orange"
    if degrees < 70:
        return "yellow"
    if degrees < 170:
        return "green"
    if degrees < 260:
        return "blue"
    if degrees < 300:
        return "purple"
    return "pink"


def frequency_band(name: str, benchmark: Sequence[str]) -> str:
    if name not in benchmark:
        return "other"
    third = len(benchmark) / 3
    position = list(benchmark).index(name)
    if position < third:
        return "head"
    return "common" if position < 2 * third else "tail"


def normalize_name(name: str) -> str:
    key = name.lower().replace("-", "").replace(" ", "").replace("_", "")
    return key[:-1] if key.endswith("s") and len(key) > 3 else key
