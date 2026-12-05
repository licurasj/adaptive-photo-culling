"""Read and set xmp:Rating in an XMP packet (standard library only).

Setting the rating edits only the rating value in the packet text and leaves
every other byte as it was. The result is parsed again before it is returned.
"""
from __future__ import annotations

import re
import xml.etree.ElementTree as ET

XMP_NS = "http://ns.adobe.com/xap/1.0/"
RDF_NS = "http://www.w3.org/1999/02/22-rdf-syntax-ns#"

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


class XmpError(ValueError):
    """The packet could not be understood or safely changed."""


def find_packet(data: bytes) -> bytes | None:
    """Return the first <x:xmpmeta>...</x:xmpmeta> block in data, if any."""
    start = data.find(b"<x:xmpmeta")
    if start < 0:
        return None
    end = data.find(b"</x:xmpmeta>", start)
    if end < 0:
        return None
    return data[start : end + len(b"</x:xmpmeta>")]


def _root(text: str) -> ET.Element:
    if "<!DOCTYPE" in text or "<!ENTITY" in text:
        raise XmpError("XMP packet contains a DTD")
    body = re.search(r"<x:xmpmeta\b.*</x:xmpmeta>|<rdf:RDF\b.*</rdf:RDF>", text, re.DOTALL)
    if body is None:
        raise XmpError("no XMP content found")
    try:
        return ET.fromstring(body.group(0))
    except ET.ParseError as exc:
        raise XmpError(f"XMP is not well-formed XML: {exc}") from exc


def get_rating(packet: bytes | str) -> int | None:
    """Rating in the packet as an integer -1..5, or None when there is none."""
    text = packet.decode("utf-8", errors="replace") if isinstance(packet, bytes) else packet
    root = _root(text)
    key = f"{{{XMP_NS}}}Rating"
    for desc in root.iter(f"{{{RDF_NS}}}Description"):
        value = desc.get(key)
        if value is None:
            child = desc.find(key)
            value = child.text if child is not None else None
        if value is not None:
            try:
                number = round(float(value.strip()))
            except ValueError:
                return None
            return max(MIN_RATING, min(MAX_RATING, number))
    return None


def set_rating(packet: bytes | None, rating: int) -> bytes:
    """Return a packet with xmp:Rating set; creates a new packet when given None."""
    if not isinstance(rating, int) or not MIN_RATING <= rating <= MAX_RATING:
        raise ValueError(f"rating must be an integer {MIN_RATING}..{MAX_RATING}")
    if packet is None:
        return _NEW_PACKET.format(rating=rating).encode("utf-8")

    text = packet.decode("utf-8")
    _root(text)  # refuse to edit what we cannot parse
    prefix_match = re.search(r'xmlns:([\w.-]+)\s*=\s*(["\'])' + re.escape(XMP_NS) + r"\2", text)
    prefix = prefix_match.group(1) if prefix_match else None

    new_text = None
    if prefix is not None:
        name = re.escape(prefix) + ":Rating"
        attr = re.compile(r"(\s" + name + r'\s*=\s*)(["\'])[^"\']*\2')
        elem = re.compile(r"(<" + name + r"\s*>)[^<]*(</" + name + r"\s*>)")
        if attr.search(text):
            new_text = attr.sub(lambda m: f"{m.group(1)}{m.group(2)}{rating}{m.group(2)}", text, 1)
        elif elem.search(text):
            new_text = elem.sub(lambda m: f"{m.group(1)}{rating}{m.group(2)}", text, 1)
    if new_text is None:
        desc = re.search(r"<rdf:Description\b", text)
        if desc is None:
            raise XmpError("no rdf:Description to add the rating to")
        if prefix is not None:  # namespace already declared, rating absent
            addition = f' {prefix}:Rating="{rating}"'
        else:
            # "xmp" is free unless the packet binds it to some other namespace.
            new_prefix = "xmpRating" if re.search(r"xmlns:xmp\s*=", text) else "xmp"
            addition = f' xmlns:{new_prefix}="{XMP_NS}" {new_prefix}:Rating="{rating}"'
        new_text = text[: desc.end()] + addition + text[desc.end() :]

    if get_rating(new_text) != rating:
        raise XmpError("rating edit did not verify; nothing changed")
    return new_text.encode("utf-8")
