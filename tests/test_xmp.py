import pytest

from photocull.metadata import xmp

ATTR = (
    '<?xpacket begin="﻿" id="W5M0MpCehiHzreSzNTczkc9d"?>'
    '<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF '
    'xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description rdf:about="" '
    'xmlns:xmp="http://ns.adobe.com/xap/1.0/" xmlns:dc="http://purl.org/dc/elements/1.1/" '
    'xmp:CreatorTool="Cam" xmp:Rating="2"><dc:title><rdf:Alt><rdf:li xml:lang="x-default">'
    "Tokyo ★</rdf:li></rdf:Alt></dc:title></rdf:Description></rdf:RDF></x:xmpmeta>"
    '<?xpacket end="w"?>'
).encode()
ELEM = ATTR.replace(b' xmp:Rating="2"', b"").replace(
    b"<dc:title>", b"<xmp:Rating>4</xmp:Rating><dc:title>"
)
NO_RATING = ATTR.replace(b' xmp:Rating="2"', b"")
NO_XMP_NS = NO_RATING.replace(b'xmlns:xmp="http://ns.adobe.com/xap/1.0/" ', b"").replace(
    b'xmp:CreatorTool="Cam"', b""
)


def test_reads_attribute_and_element_forms():
    assert xmp.get_rating(ATTR) == 2
    assert xmp.get_rating(ELEM) == 4
    assert xmp.get_rating(NO_RATING) is None


@pytest.mark.parametrize("packet", [ATTR, ELEM, NO_RATING, NO_XMP_NS])
def test_set_rating_changes_only_the_rating(packet):
    updated = xmp.set_rating(packet, 5)
    assert xmp.get_rating(updated) == 5
    assert "Tokyo ★".encode() in updated
    # Everything except the rating text survives: setting it back restores the original.
    if xmp.get_rating(packet) is not None:
        assert xmp.set_rating(updated, xmp.get_rating(packet)) == packet


def test_new_packet_and_range():
    assert xmp.get_rating(xmp.set_rating(None, 3)) == 3
    assert xmp.get_rating(xmp.set_rating(None, 0)) == 0
    with pytest.raises(ValueError):
        xmp.set_rating(None, 6)


def test_decimal_and_out_of_range_values_are_normalised():
    assert xmp.get_rating(ATTR.replace(b'"2"', b'"3.0"')) == 3
    assert xmp.get_rating(ATTR.replace(b'"2"', b'"-1"')) == -1
    assert xmp.get_rating(ATTR.replace(b'"2"', b'"99"')) == 5


def test_refuses_dtd_and_broken_xml():
    with pytest.raises(xmp.XmpError):
        xmp.get_rating(b'<!DOCTYPE x [<!ENTITY a "b">]>' + ATTR)
    with pytest.raises(xmp.XmpError):
        xmp.set_rating(ATTR.replace(b"</rdf:RDF>", b""), 1)
