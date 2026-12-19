import argparse
import io
import json
import os
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

from scenetiq.application.errors import ModelServiceError
from scenetiq.application.grounding.captioning import VLMCaptioner, parse_caption
from scenetiq.application.grounding.ports import GenerationStats, SchemaGenerator
from scenetiq.application.grounding.query.label_gate import VLMLabelMatcher
from scenetiq.application.grounding.query.query_parser import VLMQueryParser
from scenetiq.application.grounding.query.reranker import VLMReranker
from scenetiq.domain.query import Relation
from scenetiq.infrastructure.models.openrouter_client import openrouter_client
from scenetiq.infrastructure.models.openrouter_embedders import (
    OpenRouterCaptionEmbedder,
    OpenRouterImageTextEmbedder,
)
from scenetiq.infrastructure.models.openrouter_generator import OpenRouterGenerator

SAMPLE = (
    Path(__file__).resolve().parent.parent / ".repos/Depth-Anything-3/assets/examples/SOH/010.png"
)
BOXES = {
    "opera house": (296, 211, 1027, 665),
    "tree": (42, 335, 178, 426),
    "tower": (690, 114, 738, 290),
    "bridge": (1060, 296, 1208, 345),
}
ACCEPTED_NAMES = {
    "opera house": ("opera", "theat", "building"),
    "tree": ("tree", "foliage", "vegetation"),
    "tower": ("tower", "skyscraper", "building"),
    "bridge": ("bridge",),
}
QUERIES = {
    "the red chair": None,
    "cái ghế gần cái bàn nhất": Relation.NEAREST_TO,
    "the lamp to the right of the window": Relation.RIGHT_OF,
}


def object_schema(**properties: Any) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }


class MeasuredGenerator:
    def __init__(self, inner: SchemaGenerator) -> None:
        self.inner = inner
        self.total = GenerationStats()
        self.seconds: list[float] = []

    def generate(
        self, content: list[dict[str, Any]], schema: dict[str, Any], max_new_tokens: int
    ) -> str:
        return self.generate_many([content], schema, max_new_tokens).replies[0]

    def generate_many(
        self, contents: list[list[dict[str, Any]]], schema: dict[str, Any], max_new_tokens: int
    ):
        result = self.inner.generate_many(contents, schema, max_new_tokens)
        self.total += result.stats
        self.seconds.append(result.stats.seconds)
        return result


def boxed(photo: Image.Image, box: tuple[int, int, int, int]) -> Image.Image:
    left, top, right, bottom = box
    marked = photo.copy()
    ImageDraw.Draw(marked).rectangle(box, outline=(255, 0, 0), width=3)
    return marked.crop((left - 60, top - 60, right + 60, bottom + 60))


def jpeg(image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=95)
    return buffer.getvalue()


def check_length_limit(model: SchemaGenerator) -> tuple[bool, str]:
    reply = model.generate(
        [{"type": "text", "text": 'Reply as JSON; "text" is a 50-word story about a chair.'}],
        object_schema(text={"type": "string", "maxLength": 20}),
        200,
    )
    return len(json.loads(reply)["text"]) <= 20, reply


def check_enum(model: SchemaGenerator) -> tuple[bool, str]:
    reply = model.generate(
        [{"type": "text", "text": 'Reply as JSON; "colour" is the colour of a clear sky.'}],
        object_schema(colour={"enum": ["red", "green"]}),
        50,
    )
    return json.loads(reply)["colour"] in ("red", "green"), reply


def check_captions(model: SchemaGenerator, crops: dict[str, Image.Image]) -> tuple[bool, str]:
    replies = VLMCaptioner(model).describe_many([[crop] for crop in crops.values()]).replies
    names = {wanted: parse_caption(r).name for wanted, r in zip(crops, replies, strict=True)}
    fits = all(
        any(word in name.lower() for word in ACCEPTED_NAMES[wanted])
        for wanted, name in names.items()
    )
    return fits, str(names)


def check_parses(model: SchemaGenerator) -> tuple[bool, str]:
    parser = VLMQueryParser(model)
    found = {}
    for text in QUERIES:
        found[text] = [c.relation for c in parser.parse(text).constraints]
    fits = all(
        relations == ([] if wanted is None else [wanted])
        for wanted, relations in zip(QUERIES.values(), found.values(), strict=True)
    )
    return fits, str({text: [r.value for r in relations] for text, relations in found.items()})


def check_labels(model: SchemaGenerator) -> tuple[bool, str]:
    labels = VLMLabelMatcher(model).matching_labels("sofa", ["bookshelf", "couch", "lamp"])
    return labels == {"couch"}, str(sorted(labels))


def check_rerank(model: SchemaGenerator, crops: dict[str, Image.Image]) -> tuple[bool, str]:
    choice = VLMReranker(model).choose("the green trees", [jpeg(c) for c in crops.values()])
    return choice == list(crops).index("tree"), str(choice)


def check_image_embeddings(
    embedder: OpenRouterImageTextEmbedder, crops: dict[str, Image.Image]
) -> tuple[bool, str]:
    images = embedder.encode_images(list(crops.values()))
    names = list(crops)
    found = {name: names[int((images @ embedder.encode_text(name)).argmax())] for name in names}
    return all(name == best for name, best in found.items()), f"{found}, {images.shape[1]} values"


def check_caption_embeddings(embedder: OpenRouterCaptionEmbedder) -> tuple[bool, str]:
    documents = ["A wooden chair to sit on.", "A lamp that lights the room.", "A green plant."]
    vectors = embedder.encode_documents(documents)
    best = int((vectors @ embedder.encode_query("something that gives light")).argmax())
    return best == 1, f"{documents[best]!r}, {vectors.shape[1]} values"


def main() -> None:
    argparse.ArgumentParser(
        description="Try the OpenRouter models on a public sample photo"
    ).parse_args()
    key = os.environ.get("OPENROUTER_API_KEY", "")
    if not key:
        sys.exit("OPENROUTER_API_KEY is not set")
    client = openrouter_client(key)
    model = MeasuredGenerator(OpenRouterGenerator(client))
    photo = Image.open(SAMPLE).convert("RGB")
    crops = {name: boxed(photo, box) for name, box in BOXES.items()}
    checks: dict[str, Callable[[], tuple[bool, str]]] = {
        "maxLength is enforced": lambda: check_length_limit(model),
        "enum is enforced": lambda: check_enum(model),
        "Captions name the objects": lambda: check_captions(model, crops),
        "Queries are parsed": lambda: check_parses(model),
        "labels are matched": lambda: check_labels(model),
        "the reranker picks the trees": lambda: check_rerank(model, crops),
        "text finds its crop": lambda: check_image_embeddings(
            OpenRouterImageTextEmbedder(client),
            {name: photo.crop(box) for name, box in BOXES.items()},
        ),
        "a Query finds its Caption": lambda: check_caption_embeddings(
            OpenRouterCaptionEmbedder(client)
        ),
    }
    failed = 0
    for name, check in checks.items():
        started = time.perf_counter()
        try:
            passed, detail = check()
        except (ModelServiceError, ValueError, KeyError) as exc:
            passed, detail = False, f"{type(exc).__name__}: {exc}"
        failed += not passed
        print(f"{'ok  ' if passed else 'FAIL'} {name} ({time.perf_counter() - started:.1f} s)")
        print(f"     {detail}")
    print(
        f"generation: {model.total.summary()}; slowest call {max(model.seconds, default=0.0):.1f} s"
    )
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
