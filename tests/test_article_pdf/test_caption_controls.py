"""Malformed PDF text must not leak controls into public captions."""

from unittest.mock import Mock

import pymupdf
import pytest
from pymupdf import Rect

from artfinder.article_pdf import ArticlePDF
from artfinder.dataclasses import TextBlockPDF


@pytest.mark.parametrize(
    ("drawn", "tagged", "expected"),
    [
        ("Ag−Au χ², p×q, x±y.", "Ag\x00Au χ², p\x07q, x\x80y.", "Ag−Au χ², p×q, x±y."),
        ("Ag−Au χ², p×q, x±y.", "Ag\x00Au β², p\x7fq, x\x80y.", "Ag � Au β², p � q, x � y."),
        ("−5 mV, p×q.", "\x005 mV, p\x07q.", "−5 mV, p×q."),
        ("−5 mV, p×q.", "\x005 nV, p\x07q.", "� 5 nV, p � q."),
    ],
    ids=["matching-drawn-text", "no-aligned-replacement", "leading-minus", "leading-unknown"],
)
def test_caption_controls(drawn: str, tagged: str, expected: str) -> None:
    """Use aligned glyph text when available; otherwise separate the tokens."""
    with pymupdf.open() as document:
        page = document.new_page()
        page.draw_rect(Rect(100, 100, 350, 300), fill=(0.5, 0.5, 0.5))
        page.insert_font(fontname="CaptionFont", fontbuffer=pymupdf.Font("helv").buffer)
        page.insert_text((100, 325), f"Figure 1. {drawn}", fontname="CaptionFont")
        # The drawn glyphs are valid; the PDF's accessibility text is corrupt.
        xref = page.get_contents()[-1]
        stream = document.xref_stream(xref)
        actual_text = (b"\xfe\xff" + f"Figure 1. {tagged}".encode("utf-16-be")).hex().encode("ascii")
        marked = stream.replace(b"BT\n", b"BT\n/Span <</ActualText <" + actual_text + b">>> BDC\n")
        document.update_stream(xref, marked.replace(b"\nET", b"\nEMC\nET"))
        data = document.tobytes()

    with ArticlePDF(data, identifier="caption-controls") as article:
        assert f"Figure 1. {tagged}" in article.file[0].get_text()
        assert article.get_figures(0)["1"].caption.text == expected
        assert article.figure_captions == {"1": expected}


@pytest.mark.parametrize(
    "drawn_spans",
    [((100, "Ag−−Au"), (100, "Ag−Au")), ((100, "Ag Au"),), ((100, "Ag−Au"), (102, "+"))],
    ids=["same-anchor-overprint", "geometric-space", "interior-overprint"],
)
def test_unreliable_drawn_text_is_not_used(drawn_spans: tuple[tuple[int, str], ...]) -> None:
    """Neither an ambiguous overprint nor a synthesized space proves a glyph."""
    damaged = {"text": "Ag\x00Au", "font": "Test", "size": 11.0, "origin": (100, 325), "color": 0}
    original = {"lines": [{"dir": (1.0, 0.0), "spans": [damaged]}]}
    drawn = {"lines": [{"dir": (1.0, 0.0), "spans": [
        {**damaged, "origin": (x, 325), "chars": [
            {"c": char, "origin": (x + index, 325)} for index, char in enumerate(text)
        ]} for x, text in drawn_spans
    ]}]}
    page = Mock()
    page.get_textpage.return_value.extractRAWDICT.return_value = {"blocks": [drawn]}

    ArticlePDF._recover_text_glyphs(page, [original])

    assert damaged["text"] == "Ag\x00Au"


def test_caption_with_unmapped_glyphs() -> None:
    """An unknown CID can corrupt either a label separator or the legend."""
    with pymupdf.open() as document:
        page = document.new_page()
        page.draw_rect(Rect(100, 100, 350, 300), fill=(0.5, 0.5, 0.5))
        font = pymupdf.Font("helv")
        xref = page.insert_font(fontname="CaptionFont", fontbuffer=font.buffer)
        printed = "Figure!1. Ag!Au χ²."
        page.insert_text((100, 325), printed, fontname="CaptionFont")
        cmap_xref = int(document.xref_get_key(xref, "ToUnicode")[1].split()[0])
        mappings = {
            f"<{font.has_glyph(ord(c)):04x}> <{ord(c) if c != '!' else 0xfffd:04x}>"
            for c in printed
        }
        cmap = (
            "begincmap\n1 begincodespacerange\n<0000> <ffff>\nendcodespacerange\n"
            f"{len(mappings)} beginbfchar\n" + "\n".join(sorted(mappings)) + "\nendbfchar\nendcmap\n"
        )
        document.update_stream(cmap_xref, cmap.encode("ascii"))
        data = document.tobytes()

    with ArticlePDF(data, identifier="unmapped-cid") as article:
        cid = chr(font.has_glyph(ord("!")))
        assert cid == "\x02"
        assert printed.replace("!", cid) in article.file[0].get_text()
        figure = article.get_figures(0)["1"]
        assert figure.caption.text == "Ag � Au χ²."
        assert figure.caption.matched_pattern.split() == ["Figure", "1."]
        assert article.figure_captions == {"1": "Ag � Au χ²."}


def test_label_end_distinguishes_wrapped_reference_and_leading_sign() -> None:
    """A closing parenthesis marks a wrapped reference, not a caption body."""
    with pymupdf.open() as doc:
        page = doc.new_page()
        page.insert_text((100, 70), "(The two apparatuses are shown in", fontname="cour")
        page.insert_text((100, 93), "Fig. S9.) The setup was unchanged.", fontname="hebo")
        page.draw_rect(Rect(100, 150, 350, 300), fill=(0.5, 0.5, 0.5))
        page.insert_text((100, 325), "Figure 1 - 5 mV.")
        data = doc.tobytes()
    with ArticlePDF(data, identifier="caption-label-end") as article:
        assert article.figure_captions == {"1": "- 5 mV."}


def test_control_by_itself_is_not_blank_native_text() -> None:
    """Keep would-be glyphs even when Python classifies them as whitespace."""
    bbox = (1, 1, 2, 2)
    block = TextBlockPDF.from_dict({"type": 0, "lines": [
        {"bbox": bbox, "spans": [{"text": "\x85", "bbox": bbox}]},
        {"bbox": bbox, "spans": [{"text": "\t", "bbox": bbox}]},
    ]})
    assert [line.text for line in block.lines] == ["\x85"]


def test_metadata_title_keeps_its_existing_whitespace_policy() -> None:
    """The caption fallback does not change non-caption metadata."""
    assert ArticlePDF._clean_metadata_title("Optical\x85properties of silver films") == (
        "Optical properties of silver films"
    )


def test_page_title_keeps_its_existing_whitespace_policy(monkeypatch: pytest.MonkeyPatch) -> None:
    """Read the printed title from the layout cache, without a metadata title."""
    title = "Optical properties of silver films"
    with pymupdf.open() as doc:
        page = doc.new_page()
        page.insert_text((80, 80), title, fontsize=24)
        for y in (180, 240, 300):
            page.insert_text((80, y), "The results are shown in the following analysis.", fontsize=10)
        data = doc.tobytes()
    extract = pymupdf.TextPage.extractDICT

    def inject(page: pymupdf.TextPage, cb: Rect | None = None, sort: bool = False) -> dict:
        result = extract(page, cb=cb, sort=sort)
        for block in result["blocks"]:
            for line in block.get("lines", []):
                for span in line["spans"]:
                    if span["text"] == title:
                        span["text"] = title.replace("Optical ", "Optical\x85")
        return result

    monkeypatch.setattr(pymupdf.TextPage, "extractDICT", inject)
    with ArticlePDF(data, identifier="printed-title") as article:
        assert not article.file.metadata.get("title")
        assert article.title == title
