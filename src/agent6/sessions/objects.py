"""Store session values once and materialize their references for readers."""

from __future__ import annotations

import hashlib
import json
import pathlib
import re
import threading
from collections.abc import Callable
from typing import Any, TypeIs

from agent6 import portable

_WRITE_LOCK = threading.Lock()


class ObjectStoreError(ValueError):
    """A record references an absent or unreadable session object."""


def _is_list(value: object) -> TypeIs[list[object]]:
    return isinstance(value, list)


def put(value: object, objects_dir: pathlib.Path) -> dict[str, str]:
    """Publish a JSON value once and return its reference.

    Args:
        value: A transcript's or a snapshot's value after credential redaction and media
            omission, or a file's text as an edit read or wrote it.
        objects_dir: The session's object directory.

    Returns:
        The reference to the canonical JSON's SHA-256 hash.
    """
    text = json.dumps(value, sort_keys=True, separators=(",", ":"))
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    path = objects_dir / f"{digest}.json"
    with _WRITE_LOCK:
        if not path.exists():
            portable.atomic_write(path, text)
    return {"$object": digest}


def reference_fields(record: dict[str, object], objects_dir: pathlib.Path) -> dict[str, object]:
    """Replace a sanitized request or snapshot's repeated values with references.

    Args:
        record: The sanitized request body or numbered snapshot.
        objects_dir: The session's object directory.

    Returns:
        A copy with message items and system, instructions, tools and observed values referenced.
    """
    out = dict(record)
    for key in ("messages", "input"):
        if _is_list(items := out.get(key)):
            out[key] = [put(item, objects_dir) for item in items]
    for key in ("system", "instructions", "tools", "observed"):
        if key in out:
            out[key] = put(out[key], objects_dir)
    return out


def materialize(
    record: object,
    objects_dir: pathlib.Path,
    *,
    record_path: pathlib.Path | None = None,
    read_bytes: Callable[[pathlib.Path], bytes] = pathlib.Path.read_bytes,
) -> Any:
    """Replace references with their stored values, leaving legacy records unchanged.

    Args:
        record: The decoded JSON record.
        objects_dir: The session's object directory.
        record_path: The record's path for diagnostics; absent for an in-memory record.
        read_bytes: The file reader for this store's objects.

    Returns:
        The materialized record.

    Raises:
        ObjectStoreError: An object is missing, unreadable or has an invalid hash.
    """
    label = str(record_path) if record_path is not None else repr(record)[:200]

    def decode(value: object) -> object:
        if _is_list(value):
            return [decode(item) for item in value]
        if not isinstance(value, dict):
            return value
        fields: dict[object, object] = value
        if fields.keys() != {"$object"}:
            return {key: decode(item) for key, item in fields.items()}
        digest = fields["$object"]
        if not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None:
            raise ObjectStoreError(f"invalid object hash {digest!r} in record {label}")
        try:
            return json.loads(read_bytes(objects_dir / f"{digest}.json").decode("utf-8"))
        except (OSError, ValueError) as exc:
            raise ObjectStoreError(
                f"cannot read object {digest} for record {label}: {exc}"
            ) from exc

    return decode(record)
