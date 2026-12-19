from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import numpy.typing as npt

from scenetiq.domain.arrays import FloatArray
from scenetiq.domain.camera import Camera
from scenetiq.domain.instance import Aspect, Caption, EmbeddedCaption
from scenetiq.grounding.embedding import ViewPlans, crop_box, photo_pixels

MAX_SYNONYMS = 3

CAPTION_BATCH_SIZE = 32

BOX_COLOR = (255, 0, 0)

_VIEWS_PER_INSTANCE = 3
_CONTEXT_EXPAND = 0.6
_BACKGROUND_DIM = 0.35

_ASPECT_PROMPTS = {
    Aspect.IDENTITY: "what the object is and what else people call it",
    Aspect.APPEARANCE: "its colour, shape and how large it is",
    Aspect.MATERIAL: "what it is made of and its visible parts",
    Aspect.USE: "what it is used for",
}

CAPTION_PROMPT = (
    "The images show one object from different viewpoints; it is the object inside the red "
    "box. Where parts of an image are darkened, the object is only the part shown at full "
    "brightness, and the darkened parts are other things, even inside the red box. If the "
    "bright part is a surface such as a floor, a wall or a ceiling, the object is that "
    "surface, not what stands on it or hangs on it. Describe that object only, never what "
    "surrounds it. Reply with a single JSON "
    'object and nothing else, with the keys "name" (a short common name) and "synonyms" '
    "(up to three other names people use for it), and one key per aspect below, each holding "
    "one plain English sentence of at most 25 words about that aspect, or an empty string "
    "if the images do not show it: "
    + "; ".join(f'"{a.value}" ({text})' for a, text in _ASPECT_PROMPTS.items())
    + "."
)


MAX_NAME_LENGTH = 40

MAX_DESCRIPTION_LENGTH = 200

CAPTION_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "name": {"type": "string", "minLength": 1, "maxLength": MAX_NAME_LENGTH},
        "synonyms": {
            "type": "array",
            "items": {"type": "string", "maxLength": MAX_NAME_LENGTH},
            "maxItems": MAX_SYNONYMS,
        },
        **{a.value: {"type": "string", "maxLength": MAX_DESCRIPTION_LENGTH} for a in Aspect},
    },
    "required": ["name", "synonyms", *(a.value for a in Aspect)],
    "additionalProperties": False,
}


_MAX_TOKENS_PER_CHARACTER = 12

CAPTION_MAX_NEW_TOKENS = len(
    json.dumps({"name": "", "synonyms": [""] * MAX_SYNONYMS, **{a.value: "" for a in Aspect}})
) + _MAX_TOKENS_PER_CHARACTER * (
    MAX_NAME_LENGTH * (1 + MAX_SYNONYMS) + MAX_DESCRIPTION_LENGTH * len(Aspect)
)


class UnusableReplyError(ValueError): ...


@dataclass(frozen=True)
class GenerationStats:
    replies: int = 0
    batches: int = 0
    prompt_tokens: int = 0
    new_tokens: int = 0
    prefill_seconds: float = 0.0
    seconds: float = 0.0

    def __add__(self, other: GenerationStats) -> GenerationStats:
        return GenerationStats(
            self.replies + other.replies,
            self.batches + other.batches,
            self.prompt_tokens + other.prompt_tokens,
            self.new_tokens + other.new_tokens,
            self.prefill_seconds + other.prefill_seconds,
            self.seconds + other.seconds,
        )

    def summary(self) -> str:
        decoding = self.seconds - self.prefill_seconds
        rate = self.new_tokens / decoding if decoding > 0 else 0.0
        return (
            f"{self.replies} replies in {self.batches} batches, {self.prompt_tokens} prompt "
            f"tokens, {self.new_tokens} new tokens, {self.seconds:.1f} s "
            f"({self.prefill_seconds:.1f} s prefill, {rate:.1f} new tokens/s)"
        )


@dataclass(frozen=True)
class Described:
    replies: list[str]
    stats: GenerationStats


class Captioner(Protocol):
    def describe_many(self, image_sets: list[list[Any]]) -> Described: ...


class DocumentEncoder(Protocol):
    def encode_documents(self, texts: list[str]) -> FloatArray: ...


def parse_caption(reply: str) -> Caption:
    start, end = reply.find("{"), reply.rfind("}")
    if start < 0 or end < start:
        raise UnusableReplyError("no JSON object (the reply may be cut off)")
    try:
        raw = json.loads(reply[start : end + 1])
    except json.JSONDecodeError as exc:
        raise UnusableReplyError(f"not valid JSON: {exc}") from exc
    if not isinstance(raw, dict):
        raise UnusableReplyError("no JSON object")
    name = _text(raw.get("name"))
    if not name:
        raise UnusableReplyError("no name")
    synonyms = _texts(raw.get("synonyms"))[:MAX_SYNONYMS]
    descriptions = {a.value: _text(raw.get(a.value)) for a in Aspect}
    if not descriptions[Aspect.IDENTITY.value]:
        descriptions[Aspect.IDENTITY.value] = _identity(name, synonyms)
    return Caption(name=name, synonyms=synonyms, **descriptions)


def _identity(name: str, synonyms: tuple[str, ...]) -> str:
    text = f"{_article(name).capitalize()} {name}"
    if synonyms:
        others = ", ".join(synonyms[:-1]) + " or " if len(synonyms) > 1 else ""
        text += f", also called {_article(synonyms[0])} {others}{synonyms[-1]}"
    return text + "."


def _article(word: str) -> str:
    return "an" if word[0].lower() in "aeiou" else "a"


def _text(value: object) -> str:
    return value.strip() if isinstance(value, str) else ""


def _texts(value: object) -> tuple[str, ...]:
    items = [value] if isinstance(value, str) else value if isinstance(value, list) else []
    return tuple(item.strip() for item in items if isinstance(item, str) and item.strip())


def boxed_crop(
    photo: Any,
    u: npt.NDArray[np.int64],
    v: npt.NDArray[np.int64],
    expand: float,
    color: Sequence[int],
    mask: Any = None,
    dim: float = 1.0,
) -> Any:
    from PIL import Image, ImageDraw

    left, top, right, bottom = crop_box(u, v, 0.0, photo.width, photo.height)
    c_left, c_top, c_right, c_bottom = crop_box(
        u, v, expand, photo.width, photo.height, min_size=16
    )
    crop = photo.crop((c_left, c_top, c_right, c_bottom))
    if mask is not None and dim < 1:
        dark = crop.point(lambda value: round(value * dim))
        crop = Image.composite(crop, dark, mask.crop((c_left, c_top, c_right, c_bottom)))
    width = max(2, round(max(crop.size) / 150))
    ImageDraw.Draw(crop).rectangle(
        (left - c_left, top - c_top, right - 1 - c_left, bottom - 1 - c_top),
        outline=tuple(color),
        width=width,
    )
    return crop


def caption_instances(
    plans: ViewPlans,
    image_paths: Sequence[Path],
    cameras: Sequence[Camera],
    captioner: Captioner,
    checkpoint: Callable[[], None],
) -> tuple[dict[int, Caption], GenerationStats]:
    chosen = {iid: plan[:_VIEWS_PER_INSTANCE] for iid, plan in plans.items() if plan}
    crops: dict[int, list[tuple[int, Any]]] = {iid: [] for iid in chosen}
    for seen in photo_pixels(chosen, image_paths, cameras):
        crop = boxed_crop(
            seen.photo,
            seen.u,
            seen.v,
            _CONTEXT_EXPAND,
            BOX_COLOR,
            seen.mask,
            _BACKGROUND_DIM,
        )
        crops[seen.instance_id].append((seen.rank, crop))

    ordered = {
        iid: [crop for _, crop in sorted(pairs, key=lambda pair: pair[0])]
        for iid, pairs in crops.items()
    }
    return caption_batches(ordered, captioner, CAPTION_BATCH_SIZE, checkpoint)


def caption_batches(
    images: Mapping[int, list[Any]],
    captioner: Captioner,
    batch_size: int,
    checkpoint: Callable[[], None],
) -> tuple[dict[int, Caption], GenerationStats]:
    ids = list(images)
    captions: dict[int, Caption] = {}
    stats = GenerationStats()
    for start in range(0, len(ids), batch_size):
        batch = ids[start : start + batch_size]
        described = captioner.describe_many([images[iid] for iid in batch])
        if len(described.replies) != len(batch):
            raise UnusableReplyError(
                f"asked for {len(batch)} Captions, got {len(described.replies)} replies"
            )
        for iid, reply in zip(batch, described.replies, strict=True):
            captions[iid] = read_caption(iid, reply)
            checkpoint()
        stats = stats + described.stats
    return captions, stats


def read_caption(instance_id: int, reply: str) -> Caption:
    try:
        return parse_caption(reply)
    except UnusableReplyError as exc:
        raise UnusableReplyError(f"Instance {instance_id} got no Caption: {exc}") from exc


def embed_descriptions(
    captions: dict[int, Caption], encoder: DocumentEncoder
) -> dict[int, EmbeddedCaption]:
    owners = [(iid, aspect) for iid, c in captions.items() for aspect in c.descriptions()]
    embeddings = encoder.encode_documents([captions[iid].description(a) for iid, a in owners])
    by_aspect: dict[int, dict[Aspect, FloatArray]] = {iid: {} for iid in captions}
    for row, (iid, aspect) in enumerate(owners):
        by_aspect[iid][aspect] = embeddings[row]
    return {iid: EmbeddedCaption(c, by_aspect[iid]) for iid, c in captions.items()}
