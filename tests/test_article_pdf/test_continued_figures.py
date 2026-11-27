"""Explicit continuation captions link physical crops, not independent figures."""

import json
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import pymupdf
import pytest
from pymupdf import Pixmap, Rect

from artfinder.article_pdf import ArticlePDF
from tests.pdf_assertions import assert_stacked_png


PAPER = Path(__file__).parent / "article_pdfs" / "10.1038_s41598-024-55146-x.pdf"


def test_real_figure_stacks_both_placed_images(tmp_path: Path) -> None:
    """Check cold physical lookup and the exported pixels against the original PDF."""
    with ArticlePDF(PAPER) as article:
        panels: list[Pixmap] = []
        for n in (9, 8):  # Look up the continuation before visiting its owner.
            page = article.file[n]
            image, = page.get_image_info()
            rect = Rect(image["bbox"])
            assert article.get_figure_rects(n) == [rect]
            caption, = article.get_figure_caption_rects(n)
            assert caption.y0 > rect.y1
            panels.insert(0, page.get_pixmap(clip=rect, dpi=72))
        assert article.figure_count == 12
        assert article.get_figures(9) == {}
        figure = article.get_figures(8)["8"]
        assert figure.caption.text.startswith("EDX spectra and elemental mapping images")
        png = article.extract_figures("8", page_index=8, output_path=tmp_path, dpi=72)["8"]
    assert_stacked_png(png, panels, gap=6)


def test_full_legend_after_two_markers(tmp_path: Path) -> None:
    """Compare Figure 3's export with the three plotted regions, not its inline check mark."""
    paper = PAPER.with_name("10.3390_ijms25136817.pdf")
    previous = json.loads(paper.with_name("preceding_figure_parts.json").read_text())[paper.name]["3"]
    primary = json.loads(paper.with_name("figure_rects.json").read_text())[paper.name]["3"]
    with ArticlePDF(paper) as article:
        assert list(article.get_figures(3)) == ["1"]
        assert 5 not in article._figure_matches_cache and 6 not in article._figure_matches_cache
        assert len(article.get_figure_rects(4)) == 2  # Physical lookup before the anchor.
        assert list(article.get_figures(4)) == ["2"]
        assert not article.get_figures(5)
        assert article.figure_count == 8
        png = article.extract_figures("3", page_index=6, output_path=tmp_path, dpi=72)["3"]
        panels = [article.file[n].get_pixmap(clip=Rect(r), dpi=72) for n, r in [*previous, (6, primary)]]
        assert_stacked_png(png, panels, gap=6)
        figure = article.get_figures(6)["3"]
        figure.caption = replace(figure.caption, text="Corrected legend.")
        replacement = Rect(80, 120, 160, 220)
        figure.preceding_parts = ((3, replacement),)
        assert article.get_figure_rects(5) == []
        assert len(article.get_figure_rects(4)) == 1
        assert replacement in article.get_figure_rects(3)


@pytest.mark.parametrize("scope", ["page-and-label", "label", "clip"])
def test_scoped_lookup_does_not_assemble_another_marker_on_same_page(scope: str) -> None:
    with ArticlePDF(PAPER.with_name("10.3390_ijms25136817.pdf")) as article:
        if scope == "clip":
            assert list(article.get_figures(4, clip=Rect(166, 85, 425, 293))) == ["2"]
        else:
            assert article.get_figure_images("2", page_index=4 if scope == "page-and-label" else None)
        assert 5 not in article._figure_matches_cache and 6 not in article._figure_matches_cache


def test_split_panel_before_a_continuation_marker(tmp_path: Path) -> None:
    """The first panel belongs to the later full legend even for a cold physical lookup."""
    crops = [Rect(80, y, 240, y + 65) for y in (220, 90, 90)]
    with pymupdf.open() as doc:
        for n, crop in enumerate(crops):
            page = doc.new_page(width=400, height=600)
            page.draw_rect(crop, fill=(0, 1, 0))
            page.insert_text((85, crop.y0 + 18), f"({chr(97 + n)})")
            if n:
                page.insert_text((72, 178), "Figure 2. " + ("Cont." if n == 1 else "Panel data."))
        data = doc.tobytes()
    with ArticlePDF(data, identifier="mixed-run") as article:
        assert article.get_figure_rects(0) == [crops[0]]
        assert article.figures["2"].preceding_parts == ((0, crops[0]), (1, crops[1]))
        png = article.extract_figures("2", output_path=tmp_path, dpi=72)["2"]
        assert_stacked_png(png, [article.file[n].get_pixmap(clip=r, dpi=72)
                                 for n, r in enumerate(crops)], gap=6)


def _captioned_pages(captions: list[str]) -> bytes:
    """Build distinct page-local drawings, each with its own printed caption."""
    unicode_font = pymupdf.Font("helv").buffer if any(not c.isascii() for c in captions) else None
    with pymupdf.open() as doc:
        for i, caption in enumerate(captions):
            page = doc.new_page()
            page.draw_rect(Rect(80, 100, 200 + 5 * i, 200), fill=(1, 0, 0))
            if unicode_font is not None:
                page.insert_font(fontname="Caption", fontbuffer=unicode_font)
            page.insert_text((80, 225), caption, fontname="Caption" if unicode_font else "helv")
        return bytes(doc.tobytes())


def test_new_part_on_ordinary_figure_is_marked(tmp_path: Path) -> None:
    data = _captioned_pages(["Figure 1. Original.", "Figure 2. Legend."])
    with ArticlePDF(data, identifier="new-part") as article:
        assert article.figure_count == 2 and not article._caption_indices
        figure = article.get_figures(1)["2"]
        assert not article._caption_indices
        crop = Rect(80, 105, 220, 160)
        figure.preceding_parts = ((0, crop),)
        assert crop in article.get_figure_rects(0)
        with patch.object(article, "_part_overrides", wraps=article._part_overrides) as snapshot:
            marked = article.mark("figures", output_path=tmp_path, stroke_color=(1, 0, 1))
            snapshot.assert_called_once_with()
        with pymupdf.open(marked) as doc:
            assert crop in [d["rect"] for d in doc[0].get_drawings() if d["color"] == (1, 0, 1)]


@pytest.mark.parametrize("boundary", [0, 2])
def test_duplicate_boundary_is_not_a_missing_label(boundary: int) -> None:
    data = _captioned_pages(["Figure 2. First.", "Figure 2. Cont.", "Figure 2. Last."])
    with pymupdf.open(stream=data, filetype="pdf") as doc:
        page = doc[boundary]
        page.draw_rect(Rect(80, 320, 240, 400), fill=(1, 0, 0))
        page.insert_text((72, 425), "Figure 2. Second contender.")
        data = doc.tobytes()
    with ArticlePDF(data, identifier="ambiguous-boundary") as article:
        assert article.figure_count == 4
        assert article.get_figures(1)["2"].caption.text == "Cont."


def test_split_selection_uses_caption_identity_not_duplicate_label() -> None:
    crops = [Rect(80, y, 240, y + 65) for y in (220, 90)]
    with pymupdf.open() as doc:
        for n, crop in enumerate(crops):
            page = doc.new_page(width=400, height=600)
            page.draw_rect(crop, fill=(0, 1, 0))
            page.insert_text((85, crop.y0 + 18), "(b)" if n else "(a)")
        page.insert_text((72, 178), "Figure 2. Panel data.")
        page.draw_rect(Rect(80, 320, 240, 400), fill=(1, 0, 0))
        page.insert_text((72, 425), "Figure 2. Another legend.")
        data = doc.tobytes()
    with ArticlePDF(data, identifier="duplicate") as article:
        figure = article.get_figures(1, clip=crops[1])["2"]
        assert figure.preceding_parts == ((0, crops[0]),)
        assert article.get_figure_rects(0) == [crops[0]]
        figure.preceding_parts = ()
        assert not article.get_figure_rects(0)


@pytest.mark.parametrize("n", [1, 3], ids=["first-continuation", "last-continuation"])
def test_physical_crop_resolves_only_the_required_prefix(n: int) -> None:
    data = _captioned_pages(["Figure 1. Spectrum."] + ["Figure 1. (continued)"] * 3)
    with ArticlePDF(data, identifier="physical") as article:
        with patch.object(
            article._continued_parts, "factory", wraps=article._continued_parts_on_page
        ) as resolve:
            crop, = article.get_figure_rects(n, copy_rects=False)
            resolve.assert_called_once_with(n)  # no nested factory calls for earlier markers
        assert not article._figures_cache  # marking one crop did not assemble the whole figure
        assert set(article._figure_matches_cache) == set(range(n + 1))
        assert article.get_figures(0)["1"].following_parts[n - 1][1] is crop


@pytest.mark.parametrize("delimiter", [". ", ".—"])
def test_explicit_run_keeps_original_caption_and_anchor(delimiter: str) -> None:
    data = _captioned_pages(["Fig. S2. Original legend.", "Fig. S2. Continued.",
                             f"Fig. S2{delimiter}(CONTINUED)"])
    with ArticlePDF(data, identifier="run") as article:
        assert article.figure_count == 1
        assert article.figure_captions == {"S2": "Original legend."}
        figure = article.figures["S2"]
        assert [n for n, _ in figure.following_parts] == [1, 2]
        assert len(article.get_figure_drawings("S2", page_index=0)) == 3
        replacement = Rect(90, 120, 165, 190)
        figure.following_parts = (figure.following_parts[0], (2, replacement))
        assert article.get_figure_rects(2, copy_rects=False)[0] is replacement
        figure.following_parts = ((2, replacement),)
        assert article.get_figure_rects(1) == []


@pytest.mark.parametrize("captions", [
    ["Figure 3. Original.", "Figure 4. (continued)"],
    ["Figure 3. Original.", "Figure 4. Other.", "Figure 3. (continued)"],
    ["Figure 3. Original.", "Figure 3. Continued growth of the sample."],
    ["Figure 3. (continued)", "Figure 3. (continued)"],
    ["Figure 3. Original.", "Figure 3. Cont.", "Figure 3. Another legend."],
])
def test_ambiguous_or_orphan_markers_remain_local(captions: list[str]) -> None:
    with ArticlePDF(_captioned_pages(captions), identifier="separate") as article:
        assert article.figure_count == len(captions)
        for n in range(len(captions)):
            figure, = article.get_figures(n).values()
            assert not figure.preceding_parts and not figure.following_parts
