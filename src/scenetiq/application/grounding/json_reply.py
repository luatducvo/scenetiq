import json
from typing import Any


class JsonReplyError(ValueError): ...


class InvalidJsonError(JsonReplyError): ...


def read_json_object(reply: str) -> dict[str, Any]:
    start, end = reply.find("{"), reply.rfind("}")
    if start < 0 or end < start:
        raise JsonReplyError("no JSON object (the reply may be cut off)")
    try:
        raw = json.loads(reply[start : end + 1])
    except json.JSONDecodeError as exc:
        raise InvalidJsonError(str(exc)) from exc
    if not isinstance(raw, dict):
        raise JsonReplyError("no JSON object (the reply may be cut off)")
    return raw
