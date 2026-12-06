"""Read and set xmp:Rating in an XMP packet (standard library only).

The packet is parsed with expat, and namespaces are resolved by URI, so any prefix works.
Setting the rating replaces only the bytes of the real xmp:Rating values (or adds one
attribute when there is none) and leaves every other byte as it was. The result is parsed
again and compared with the original, apart from the rating, before it is returned.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from xml.parsers import expat

XMP_NS = "http://ns.adobe.com/xap/1.0/"
RDF_NS = "http://www.w3.org/1999/02/22-rdf-syntax-ns#"
META_NS = "adobe:ns:meta/"
_XML_NS = "http://www.w3.org/XML/1998/namespace"

MIN_RATING = -1  # -1 is "rejected" in the XMP specification
MAX_RATING = 5

_NEW_PACKET = (
    '<?xpacket begin="﻿" id="W5M0MpCehiHzreSzNTczkc9d"?>\n'
    '<x:xmpmeta xmlns:x="adobe:ns:meta/">\n'
    ' <rdf:RDF xmlns:rdf="' + RDF_NS + '">\n'
    '  <rdf:Description rdf:about="" xmlns:xmp="' + XMP_NS + '" xmp:Rating="{rating}"/>\n'
    " </rdf:RDF>\n"
    "</x:xmpmeta>\n"
    '<?xpacket end="w"?>'
)

# Attributes inside one start tag: name, then a single- or double-quoted value.
_ATTRIBUTE = re.compile(rb"""\s([^\s=/>]+)\s*=\s*(?:"([^"]*)"|'([^']*)')""")


class XmpError(ValueError):
    """The packet could not be understood or safely changed."""


def _body_span(data: bytes) -> tuple[int, int] | None:
    """Start and end of the <xmpmeta> element (or a bare <RDF>), whatever its prefix."""
    for local in (b"xmpmeta", b"RDF"):
        start = re.search(rb"<(?:([\w.-]+):)?" + local + rb"[\s>/]", data)
        if start is None:
            continue
        prefix = start.group(1) + b":" if start.group(1) else b""
        close = re.compile(rb"</" + re.escape(prefix + local) + rb"\s*>")
        end = close.search(data, start.end())
        if end is not None:
            return start.start(), end.end()
    return None


def find_packet(data: bytes) -> bytes | None:
    """Return the first XMP block (<xmpmeta>...</xmpmeta>, any prefix) in data, if any."""
    span = _body_span(data)
    return data[span[0] : span[1]] if span else None


@dataclass
class _Property:
    """One xmp:Rating value: where its text is in the body and what it says."""

    start: int
    end: int
    value: str
    editable: bool  # the bytes are exactly the value (no entity or CDATA)


@dataclass
class _Parsed:
    props: list[_Property] = field(default_factory=list)
    # First rdf:Description: offset just after "<qname", and the prefixes in scope there.
    description: tuple[int, dict[str, str]] | None = None
    events: list[tuple] = field(default_factory=list)  # everything except rating values


def _tag_end(body: bytes, start: int) -> int:
    """Offset just after the '>' closing the tag that starts at start."""
    quote = None
    for i in range(start + 1, len(body)):
        c = body[i]
        if quote is not None:
            if c == quote:
                quote = None
        elif c in b"\"'":
            quote = c
        elif c == 0x3E:  # '>'
            return i + 1
    raise XmpError("unterminated tag")


def _resolve(qname: str, scope: dict[str, str], is_attribute: bool) -> tuple[str | None, str]:
    if ":" in qname:
        prefix, local = qname.split(":", 1)
        return scope.get(prefix), local
    return (None if is_attribute else scope.get("")), qname


def _parse(body: bytes) -> _Parsed:
    if b"<!DOCTYPE" in body or b"<!ENTITY" in body:
        raise XmpError("XMP packet contains a DTD")
    parsed = _Parsed()
    parser = expat.ParserCreate()
    scopes: list[dict[str, str]] = [{"xml": _XML_NS}]
    stack: list[tuple[str | None, str]] = []
    rating_open: list = []  # [content start, text pieces, is <x/>] while inside <xmp:Rating>

    def start(qname, attrs):
        offset = parser.CurrentByteIndex
        scope = dict(scopes[-1])
        for name, value in attrs.items():
            if name == "xmlns":
                scope[""] = value
            elif name.startswith("xmlns:"):
                scope[name[6:]] = value
        element = _resolve(qname, scope, False)
        parent = stack[-1] if stack else None
        tag_end = _tag_end(body, offset)
        kept = []
        if element == (RDF_NS, "Description"):
            if parsed.description is None:
                parsed.description = (offset + 1 + len(qname.encode()), scope)
            for match in _ATTRIBUTE.finditer(body, offset, tag_end):
                name = match.group(1).decode()
                if _resolve(name, scope, True) == (XMP_NS, "Rating"):
                    group = 2 if match.group(2) is not None else 3
                    raw = match.group(group).decode()
                    parsed.props.append(_Property(
                        match.start(group), match.end(group), attrs[name], raw == attrs[name]
                    ))
        for name, value in sorted(attrs.items()):
            is_rating = _resolve(name, scope, True) == (XMP_NS, "Rating")
            if not (element == (RDF_NS, "Description") and is_rating):
                kept.append((name, value))
        parsed.events.append(("start", qname, tuple(kept)))
        if element == (XMP_NS, "Rating") and parent == (RDF_NS, "Description"):
            rating_open.append([tag_end, [], body[tag_end - 2 : tag_end] == b"/>"])
        scopes.append(scope)
        stack.append(element)

    def end(qname):
        element = stack.pop()
        scopes.pop()
        if rating_open and element == (XMP_NS, "Rating"):
            content_start, pieces, empty_tag = rating_open.pop()
            content_end = max(parser.CurrentByteIndex, content_start)
            value = "".join(pieces)
            raw = body[content_start:content_end].decode("utf-8", "replace")
            editable = raw == value and not empty_tag
            parsed.props.append(_Property(content_start, content_end, value, editable))
        parsed.events.append(("end", qname))

    def text(data):
        if rating_open:
            rating_open[-1][1].append(data)
        elif parsed.events and parsed.events[-1][0] == "text":
            parsed.events[-1] = ("text", parsed.events[-1][1] + data)
        else:
            parsed.events.append(("text", data))

    parser.StartElementHandler = start
    parser.EndElementHandler = end
    parser.CharacterDataHandler = text
    try:
        parser.Parse(body, True)
    except expat.ExpatError as exc:
        raise XmpError(f"XMP is not well-formed XML: {exc}") from exc
    return parsed


def _split(packet: bytes | str) -> tuple[bytes, int, int]:
    data = packet.encode("utf-8") if isinstance(packet, str) else packet
    if b"<!DOCTYPE" in data or b"<!ENTITY" in data:
        raise XmpError("XMP packet contains a DTD")
    span = _body_span(data)
    if span is None:
        raise XmpError("no XMP content found")
    return data, span[0], span[1]


def _number(value: str) -> int | None:
    try:
        number = float(value.strip())
    except ValueError:
        return None
    if not math.isfinite(number):
        return None
    return max(MIN_RATING, min(MAX_RATING, round(number)))


def get_rating(packet: bytes | str) -> int | None:
    """Rating in the packet as an integer -1..5, or None when there is none or it is not a number."""
    data, start, end = _split(packet)
    props = _parse(data[start:end]).props
    props.sort(key=lambda p: p.start)
    return _number(props[0].value) if props else None


def set_rating(packet: bytes | None, rating: int) -> bytes:
    """Return a packet with xmp:Rating set; creates a new packet when given None."""
    if not isinstance(rating, int) or not MIN_RATING <= rating <= MAX_RATING:
        raise ValueError(f"rating must be an integer {MIN_RATING}..{MAX_RATING}")
    if packet is None:
        return _NEW_PACKET.format(rating=rating).encode("utf-8")

    data, start, end = _split(packet)
    body = data[start:end]
    before = _parse(body)  # refuse to edit what we cannot parse
    value = str(rating).encode()
    added = None
    if before.props:
        if not all(p.editable for p in before.props):
            raise XmpError("xmp:Rating is written in a form this app does not edit")
        new_body = body
        for prop in sorted(before.props, key=lambda p: p.start, reverse=True):
            new_body = new_body[: prop.start] + value + new_body[prop.end :]
    else:
        if before.description is None:
            raise XmpError("no rdf:Description to add the rating to")
        at, scope = before.description
        prefix = next((p for p, uri in scope.items() if uri == XMP_NS and p), None)
        if prefix is not None:
            addition = f' {prefix}:Rating="{rating}"'
        else:
            prefix = "xmp"
            n = 1
            while prefix in scope:  # never rebind a prefix already in use
                prefix, n = f"xmp{n}", n + 1
            added = f"xmlns:{prefix}"
            addition = f' {added}="{XMP_NS}" {prefix}:Rating="{rating}"'
        new_body = body[:at] + addition.encode() + body[at:]

    after = _parse(new_body)
    events = after.events
    if added is not None:
        events = [
            (e[0], e[1], tuple(a for a in e[2] if a[0] != added)) if e[0] == "start" else e
            for e in events
        ]
    if (
        events != before.events
        or not after.props
        or any(_number(p.value) != rating for p in after.props)
    ):
        raise XmpError("rating edit did not verify; nothing changed")
    return data[:start] + new_body + data[end:]
