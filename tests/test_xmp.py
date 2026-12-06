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


RDF = "http://www.w3.org/1999/02/22-rdf-syntax-ns#"
XMPNS = "http://ns.adobe.com/xap/1.0/"


def _packet(body: str) -> bytes:
    return (
        f'<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="{RDF}">{body}</rdf:RDF>'
        "</x:xmpmeta>"
    ).encode()


def test_rating_text_inside_another_field_is_not_touched():
    """Review B-2: only the real xmp:Rating property changes, not look-alike text."""
    packet = _packet(
        '<rdf:Description rdf:about="" xmlns:dc="http://purl.org/dc/elements/1.1/">'
        '<dc:description><rdf:Alt><rdf:li xml:lang="x-default">'
        '<![CDATA[note: xmp:Rating="1" ]]></rdf:li></rdf:Alt></dc:description></rdf:Description>'
        f'<rdf:Description rdf:about="" xmlns:xmp="{XMPNS}" xmp:Rating="2"/>'
    )
    for rating in (2, 4):
        updated = xmp.set_rating(packet, rating)
        assert b'<![CDATA[note: xmp:Rating="1" ]]>' in updated
        assert xmp.get_rating(updated) == rating
        assert updated == packet.replace(b'xmp:Rating="2"', f'xmp:Rating="{rating}"'.encode())


def test_rating_with_another_prefix_and_other_xmp_prefix_text():
    # The XMP namespace bound to "a"; an attribute literally named xmp:Rating in another
    # namespace must not be read or changed.
    packet = _packet(
        f'<rdf:Description rdf:about="" xmlns:a="{XMPNS}" xmlns:xmp="urn:other" '
        'xmp:Rating="1"><a:Rating>3</a:Rating></rdf:Description>'
    )
    assert xmp.get_rating(packet) == 3
    updated = xmp.set_rating(packet, 5)
    assert updated == packet.replace(b"<a:Rating>3<", b"<a:Rating>5<")


def test_adding_a_rating_never_rebinds_a_prefix_in_use():
    packet = _packet('<rdf:Description rdf:about="" xmlns:xmp="urn:other" xmp:Label="x"/>')
    updated = xmp.set_rating(packet, 2)
    assert xmp.get_rating(updated) == 2
    assert b'xmlns:xmp="urn:other" xmp:Label="x"' in updated
    assert f'xmlns:xmp1="{XMPNS}" xmp1:Rating="2"'.encode() in updated


def test_other_prefixes_for_xmpmeta_and_rdf_are_read_and_written():
    """Review C-6: namespaces are found by URI, not by the usual prefixes."""
    packet = (
        f'<meta:xmpmeta xmlns:meta="adobe:ns:meta/"><r:RDF xmlns:r="{RDF}">'
        f'<r:Description r:about="" xmlns:xmp="{XMPNS}" xmp:Rating="2"/></r:RDF></meta:xmpmeta>'
    ).encode()
    assert xmp.find_packet(b"junk" + packet + b"junk") == packet
    assert xmp.get_rating(packet) == 2
    assert xmp.get_rating(xmp.set_rating(packet, 4)) == 4
    unrated = packet.replace(f' xmlns:xmp="{XMPNS}" xmp:Rating="2"'.encode(), b"")
    assert xmp.get_rating(xmp.set_rating(unrated, 1)) == 1


@pytest.mark.parametrize("value", ["inf", "-inf", "nan", "1e999", "abc", ""])
def test_non_finite_or_non_numeric_rating_reads_as_none(value):
    """Review C-3: such values must not raise."""
    assert xmp.get_rating(ATTR.replace(b'"2"', f'"{value}"'.encode())) is None


def test_every_rating_property_is_set_and_odd_forms_are_refused():
    two = _packet(
        f'<rdf:Description xmlns:xmp="{XMPNS}" xmp:Rating="1"/>'
        f'<rdf:Description xmlns:xmp="{XMPNS}"><xmp:Rating>2</xmp:Rating></rdf:Description>'
    )
    updated = xmp.set_rating(two, 4)
    assert updated == two.replace(b'Rating="1"', b'Rating="4"').replace(b">2<", b">4<")
    with pytest.raises(xmp.XmpError):  # CDATA value: written as-is would lose the form
        xmp.set_rating(ELEM.replace(b">4<", b"><![CDATA[4]]><"), 1)
    with pytest.raises(xmp.XmpError):  # character reference
        xmp.set_rating(ATTR.replace(b'"2"', b'"&#50;"'), 1)
    with pytest.raises(xmp.XmpError):
        xmp.set_rating(ELEM.replace(b"<xmp:Rating>4</xmp:Rating>", b"<xmp:Rating/>"), 1)
