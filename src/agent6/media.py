"""Media retention and fixed context reservations."""

from __future__ import annotations

import base64
import dataclasses
import hashlib
import json
from typing import Any, Literal, TypeIs

from agent6 import json_input, json_shape, kinds
from agent6.prompts import notices

# Anthropic vision guide: ~1,600 tokens per 1.15 MP image, at 4 chars/token; PDF is uncalibrated.
MEDIA_CONTEXT_CHARS = 6_400


def image_label(label: str, reason: str = "") -> str:
    """Return the image label with the reason for withholding the image, if any."""
    return f"[{label} is not shown: {reason}]" if reason else f"[{label}]"


def tool_source(name: str, arguments: object) -> str:
    """Return the file path for a read, otherwise the tool name."""
    if name == "read_file":
        return str(arguments.get("path", "")) if json_shape.is_object(arguments) else ""
    return name


def _is_dict(value: object) -> TypeIs[dict[object, object]]:
    # An unrelated non-text key must not hide media from the scrubber.
    return isinstance(value, dict)


def _is_list(value: object) -> TypeIs[list[object]]:
    return isinstance(value, list)


def _source(block: dict[object, object]) -> tuple[str, str] | None:
    if block.get("type") not in (
        "image",
        "document",
        "resource",
        "image_url",
        "input_image",
        "input_file",
        "file",
    ):
        return None
    source = block.get("source")
    if block.get("type") in ("image", "document"):
        if _is_dict(source) and source.get("type") == "base64":
            return str(source.get("media_type", "")), str(source.get("data", ""))
        if "data" in block and "mimeType" in block:
            return str(block["mimeType"]), str(block["data"])
    resource = block.get("resource")
    if block.get("type") == "resource" and _is_dict(resource) and "blob" in resource:
        return str(resource.get("mimeType", "")), str(resource["blob"])
    file = block.get("file")
    url = file.get("file_data") if _is_dict(file) else block.get("file_data")
    if block.get("type") in ("image_url", "input_image"):
        url = block.get("image_url")
        if _is_dict(url):
            url = url.get("url")
    if isinstance(url, str) and url.startswith("data:") and ";base64," in url:
        media_type, data = url[5:].split(";base64,", 1)
        return media_type, data
    return None


def _source_label(text: str) -> str:
    try:
        obj: object = json_input.loads(text)
    except (ValueError, TypeError):
        obj = None
    if _is_dict(obj):
        attachment = obj.get("attachment")
        if _is_dict(attachment):
            return str(attachment.get("source_label", ""))
        content = obj.get("content")
        if isinstance(content, str):
            text = content
    label = text.split("; ", 1)[0]
    if label.startswith(("image: ", "document: ")) and label.endswith(" KiB"):
        return label.split(": ", 1)[1].rsplit(", ", 1)[0]
    if text.startswith(notices.Topic.MEDIA.opener) and text.endswith(notices.CLOSER):
        text = text.removeprefix(notices.Topic.MEDIA.opener).removesuffix(notices.CLOSER)
    if text.startswith(("image from tool call ", "document from tool call ")):
        return text.partition(": ")[2]
    return ""


def _flatten(content: list[object], *, file: bool) -> str | list[object]:
    """Return tool result text, keeping the scrubbed list if a block is malformed."""
    lines: list[str] = []
    for block in content:
        if not _is_dict(block):
            return content
        if block.get("type") == "text":
            if "text" not in block:
                return content
            lines.append(str(block["text"]))
        else:
            note = (
                " Media payload omitted; use read_file for a fresh image."
                if file
                else " Media payload omitted."
            )
            lines.append(json.dumps(block, ensure_ascii=False) + note)
    return "\n".join(lines)


def omit_payloads(value: object) -> Any:
    """Copy a wire value with media metadata and scrub echoes of its payloads.

    Args:
        value: A request, transcript or snapshot value before serialization.

    Returns:
        A JSON-safe copy containing no recognized media payloads.
    """
    payloads: set[str] = set()
    tools: dict[str, str] = {}

    def walk(obj: object, path: str = "") -> object:
        if _is_list(obj):
            items: list[object] = []
            for item in obj:
                text = item.get("text") if _is_dict(item) else None
                if isinstance(text, str):
                    path = _source_label(text) or path
                items.append(walk(item, path))
            return items
        if not _is_dict(obj):
            return obj
        if source := _source(obj):
            media_type, encoded = source
            metadata: dict[str, object] = {
                "source_label": path,
                "media_type": media_type,
                "payload_omitted": True,
            }
            try:
                data = base64.b64decode(encoded, validate=True)
            except ValueError:
                metadata["error"] = "invalid media payload"
            else:
                metadata.update(byte_size=len(data), sha256=hashlib.sha256(data).hexdigest())
                payloads.add(encoded)
            return {"type": obj["type"], "source": metadata}
        if obj.get("type") == "tool_use" and isinstance(name := obj.get("name"), str):
            tools[str(obj.get("id"))] = name
        tool = tools.get(str(obj.get("tool_use_id"))) if obj.get("type") == "tool_result" else None
        if tool and tool != "read_file":
            path = tool
        out = {key: walk(item, path) for key, item in obj.items()}
        content = obj.get("content")
        if (
            obj.get("type") == "tool_result"
            and _is_list(content)
            and any(_is_dict(b) and _source(b) for b in content)
        ):
            cleaned = out["content"]
            assert _is_list(cleaned)
            out["content"] = _flatten(cleaned, file=not tool or tool == "read_file")
        return out

    clean = walk(value)
    if not payloads:
        return clean
    # A provider may quote a request's base64 outside a structured media block.
    ordered = sorted(payloads, key=len, reverse=True)

    def scrub_echoes(obj: object) -> object:
        if isinstance(obj, str):
            for encoded in ordered:
                obj = obj.replace(encoded, "[media payload omitted]")
            return obj
        if _is_list(obj):
            return [scrub_echoes(item) for item in obj]
        if _is_dict(obj):
            return {key: scrub_echoes(item) for key, item in obj.items()}
        return obj

    return scrub_echoes(clean)


IMAGE_MAX_BYTES = 2 * 1024 * 1024
IMAGE_TOTAL_BYTES = 4 * 1024 * 1024
IMAGE_MAX_COUNT = 4
DOCUMENT_MAX_BYTES = 10 * 1024 * 1024
DOCUMENT_MAX_COUNT = 1


@dataclasses.dataclass(slots=True)
class AttachmentBudget:
    """Count accepted attachments within one turn or outbound request.

    Attributes:
        append_only: A request keeps the attachments sent before; otherwise it keeps the newest.
        image_bytes: The accepted images' bytes.
        image_count: The accepted images.
        document_count: The accepted documents.
    """

    append_only: bool = False
    image_bytes: int = 0
    image_count: int = 0
    document_count: int = 0

    def refusal(
        self, attachment: kinds.MediaAttachment, *, seen: bool = False, file: bool = True
    ) -> str:
        """Accept an attachment or return a path-bearing limit refusal.

        Args:
            attachment: The original bytes to count.
            seen: An earlier request held the attachment and the model answered it.
            file: Only a file read can offer another read.

        Returns:
            Empty text on acceptance, otherwise the limit and what resolves it.
        """
        kind = attachment.modality
        document = kind == "document"
        advice = "Extract the document text." if document else "Crop or convert the image."
        later = f"To see this {kind}, call `read_file` on it in a later turn."
        reason = ""
        if document:
            if attachment.byte_size > DOCUMENT_MAX_BYTES:
                reason = "the limit is 10 MiB per document"
            elif self.document_count >= DOCUMENT_MAX_COUNT:
                reason = "the limit is one document per turn and request"
                advice = advice if self.append_only else later
            else:
                self.document_count += 1
        elif attachment.byte_size > IMAGE_MAX_BYTES:
            reason = "the limit is 2 MiB per image"
        elif self.image_count >= IMAGE_MAX_COUNT:
            reason = "the limit is four images per turn and request"
            advice = (
                "A later turn cannot deliver this image while the request holds four images."
                if self.append_only
                else later
            )
        elif self.image_bytes + attachment.byte_size > IMAGE_TOTAL_BYTES:
            reason = "the limit is 4 MiB of images per turn and request"
        else:
            self.image_count += 1
            self.image_bytes += attachment.byte_size
        if not reason:
            return ""
        if not file:
            return reason
        if seen:
            return (
                f"{kind.capitalize()} {attachment.source_label!r} was in an earlier request and is"
                f" no longer in the request: {reason}."
                f" To see this {kind} again, call `read_file` on it."
            )
        return f"Cannot deliver {kind} {attachment.source_label!r}: {reason}. {advice}"


Support = Literal["supported", "unsupported", "unknown"]


@dataclasses.dataclass(frozen=True, slots=True)
class InputCapabilities:
    """Explicit listing facts for one resolved provider/model route.

    Missing modality data means unknown: a model's name never implies support.
    """

    route: kinds.ModelRoute = dataclasses.field(default_factory=lambda: kinds.ModelRoute("", ""))
    image: Support = "unknown"
    document: Support = "unknown"


def input_modalities(value: object) -> frozenset[Literal["image", "document"]]:
    """Return the media modalities present in a serialized request.

    Args:
        value: A native, OpenAI or MCP request value.

    Returns:
        The modalities whose inline payloads the request contains.
    """
    found: set[Literal["image", "document"]] = set()
    if _is_dict(value):
        if source := _source(value):
            found.add("document" if source[0] == "application/pdf" else "image")
        for item in value.values():
            found.update(input_modalities(item))
    elif _is_list(value):
        for item in value:
            found.update(input_modalities(item))
    return frozenset(found)
