"""Repeated margin decorations are visible on the page but not figure graphics."""

import pymupdf
import pytest
from pymupdf import Rect

from artfinder._raster_captions import RasterCaption
from artfinder.article_pdf import ArticlePDF


def _image(level: int) -> bytes:
    """Make an opaque nonuniform raster, with different pixels for each level."""
    return b"P5\n2 2\n255\n" + bytes((255, level, level, 0))


@pytest.mark.parametrize("decoration", ["strips", "sidebar", "footer-rule"])
def test_repeated_furniture_does_not_claim_caption(decoration: str) -> None:
    """Keep the plot even if furniture touches it or lies closer to its legend."""
    plot = Rect(40, 350, 365, 500)
    with pymupdf.open() as document:
        for n in range(2):
            page = document.new_page(width=400, height=600)
            if decoration == "strips":
                images = [Rect(0, y, 400, y + 8) for y in range(332, 364, 8)]
            elif decoration == "sidebar":
                images = [Rect(370, 240, 400, 470)]
            else:
                images = []
                # Slightly thicker than a page hairline and outside the band
                # used to discover repeating footer text.
                page.draw_rect(Rect(30, 534, 380, 537), color=None, fill=(0.6,) * 3)
            for i, rect in enumerate(images):
                page.insert_image(rect, stream=_image(140 + i), keep_proportion=False)
            page.draw_rect(plot, color=(0, 0, 1), fill=(0.7, 0.8, 1))
            page.insert_text((40, 528), f"Figure {n + 1}. Measurements.", fontsize=10)
        data = document.tobytes()
    with ArticlePDF(data, identifier=decoration) as article:
        for n in range(2):
            # The figure filter must not strip the objects from public inspection.
            assert article.get_image_rects(n) == images
            figures = article.get_figures(page_no=n)
            assert list(figures) == [str(n + 1)]
            assert figures[str(n + 1)].rect == plot


@pytest.mark.parametrize("vary", ["pixels", "position", "rotation", "clip-offset"])
def test_keep_page_wide_strips_without_matching_repetition(vary: str) -> None:
    """Only identical appearances at the same place on distinct pages repeat."""
    with pymupdf.open() as document:
        for n in range(2):
            page = document.new_page(width=400, height=600)
            y = 200 + (10 * n if vary == "position" else 0)
            level = 140 + (n if vary == "pixels" else 0)
            x0, width = (-100 - 50 * n, 600) if vary == "clip-offset" else (0, 400)
            for _ in range(2):
                page.insert_image(
                    Rect(x0, y, x0 + width, y + 8), stream=_image(level),
                    keep_proportion=False, rotate=180 * n if vary == "rotation" else 0,
                )
        if vary in ("rotation", "clip-offset"):
            # Same visible bounds and same source digest, but different pixels on the page.
            assert document[0].get_pixmap().digest != document[1].get_pixmap().digest
        data = document.tobytes()
    with ArticlePDF(data, identifier="distinct-strips") as article:
        for n in range(2):
            rects = article.get_image_rects(n)
            assert len(rects) == 2
            if vary in ("rotation", "clip-offset"):
                assert rects == [Rect(0, 200, 400, 208)] * 2
                assert article._images_cache[0][0].digest == article._images_cache[1][0].digest
            assert list(article._figure_image_rects(n, lambda _: True)) == rects


def test_raster_recurrence_does_not_compare_unhashed_masks() -> None:
    """The same image digest can be shown through different opacity masks."""
    strip = Rect(0, 200, 400, 208)
    with pymupdf.open() as document:
        for pixels in ((0, 160, 20, 255), (255, 0, 180, 255)):
            page = document.new_page(width=400, height=600)
            mask = b"P5\n2 2\n255\n" + bytes(pixels)
            page.insert_image(strip, stream=_image(140), mask=mask, keep_proportion=False)
        assert document[0].get_pixmap().digest != document[1].get_pixmap().digest
        data = document.tobytes()
    with ArticlePDF(data, identifier="masked-strips") as article:
        first, second = (article._images_cache[n][0] for n in range(2))
        assert first.digest == second.digest
        assert first.has_mask and second.has_mask
        for n in range(2):
            assert list(article._figure_image_rects(n, lambda _: True)) == [strip]


def test_fallback_crop_ignores_filled_furniture() -> None:
    """The repeated header rule is not part of a text-only figure."""
    rule = Rect(30, 75, 380, 78)
    with pymupdf.open() as document:
        for n in range(2):
            page = document.new_page(width=400, height=600)
            page.draw_rect(rule, color=None, fill=(0.6,) * 3)
            page.insert_text((40, 114), "(a)      (b)", fontsize=12)
            page.insert_text((40, 145), f"Figure {n + 1}. Results.", fontsize=10)
        data = document.tobytes()
    with ArticlePDF(data, identifier="text-only-figure") as article:
        label = next(b.rect for b in article._text_cache[0] if b.text.startswith("(a)"))
        assert article.get_drawing_rects(0) == [rule]
        assert article.figures["1"].rect == label


@pytest.mark.parametrize("side", [False, True], ids=["rule", "sidebar"])
def test_repeated_fill_with_visible_stroke_is_not_furniture(side: bool) -> None:
    """Retain the art when distinct visible strokes surround the same fill."""
    bar = Rect(370, 75, 400, 111) if side else Rect(35, 70, 360, 73)
    with pymupdf.open() as document:
        for n in range(2):
            page = document.new_page(width=400, height=600)
            page.draw_rect(bar, color=(1, 0, n), fill=(0.6,) * 3, width=6)
        data = document.tobytes()
    with ArticlePDF(data, identifier="stroked-bar") as article:
        for n in range(2):
            assert article._get_figure_graphics(n, [], []) == [bar]
            assert article._refine_figure_rect(n, Rect(20, 63, 400, 150)) == bar


def test_white_outline_distinguishes_filled_graphics() -> None:
    """A white outline still changes the appearance of a colored fill."""
    bar = Rect(35, 70, 360, 73)
    with pymupdf.open() as document:
        for stroke in (None, (1, 1, 1)):
            page = document.new_page(width=400, height=600)
            page.draw_rect(bar, color=stroke, fill=(0.6,) * 3, width=2)
        assert document[0].get_pixmap().digest != document[1].get_pixmap().digest
        data = document.tobytes()
    with ArticlePDF(data, identifier="white-outline") as article:
        for n in range(2):
            assert article._get_figure_graphics(n, [], []) == [bar]


def test_previous_page_with_only_furniture_is_not_a_carried_figure() -> None:
    """An otherwise empty previous page cannot claim the opening caption."""
    with pymupdf.open() as document:
        for n in range(2):
            page = document.new_page(width=400, height=600)
            page.draw_rect(Rect(30, 534, 380, 537), color=None, fill=(0.6,) * 3)
            if n:
                page.insert_text((40, 100), "Figure 1. Measurements.", fontname="hebo", fontsize=10)
                page.draw_rect(Rect(40, 115, 250, 220), fill=(0.7, 0.8, 1))
        data = document.tobytes()
    with ArticlePDF(data, identifier="no-carried-figure") as article:
        assert article.get_figures(page_no=0) == {}
        assert article.get_figures(page_no=1)["1"].rect == Rect(40, 115, 250, 220)


def test_repeated_raster_sidebar_is_not_searched_for_captions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """OCR cannot turn excluded page furniture into an already-matched crop."""
    sidebar = Rect(370, 240, 400, 470)
    with pymupdf.open() as document:
        for _ in range(2):
            page = document.new_page(width=400, height=600)
            page.insert_image(sidebar, stream=_image(140), keep_proportion=False)
        data = document.tobytes()
    calls: list[Rect] = []

    def read_sidebar(*args: object) -> RasterCaption:
        image = args[1]
        assert isinstance(image, Rect)
        calls.append(image)
        return RasterCaption("Figure 1. Spurious.", Rect(370, 452, 400, 470), 1,
                             Rect(370, 240, 400, 451))

    monkeypatch.setattr("artfinder.article_pdf.which", lambda _: "tesseract")
    monkeypatch.setattr("artfinder.article_pdf.read_raster_caption", read_sidebar)
    with ArticlePDF(data, identifier="sidebar-ocr") as article:
        assert article.get_image_rects(0) == [sidebar]
        assert article.figure_captions == {}
        assert not calls


def test_rejected_raster_hairline_does_not_scan_other_pages() -> None:
    """A page-spanning 1 pt strip cannot contribute to graphics even once."""
    with pymupdf.open() as document:
        for _ in range(3):
            page = document.new_page(width=400, height=600)
            page.insert_image(Rect(0, 260, 400, 261), stream=_image(140), keep_proportion=False)
        data = document.tobytes()
    with ArticlePDF(data, identifier="raster-hairline") as article:
        assert article._get_figure_graphics(0, [], []) == []
        assert list(article._images_cache) == [0]


@pytest.mark.parametrize("crossing_text", [True, False])
def test_gutter_skips_recurrence_for_unneeded_graphics(crossing_text: bool) -> None:
    """Neither early text evidence nor off-region images need a recurrence lookup."""
    with pymupdf.open() as document:
        for n in range(2):
            page = document.new_page(width=400, height=600)
            page.insert_image(Rect(0, 260, 400, 261), stream=_image(140), keep_proportion=False)
            if n == 0 and crossing_text:
                page.insert_text((40, 305), "Across the gutter.", fontsize=10)
        data = document.tobytes()
    with ArticlePDF(data, identifier="gutter") as article:
        # Page bands have already been resolved. Observe only the gutter search.
        article.__dict__["header_rect"] = article.__dict__["footer_rect"] = Rect()
        assert article._crosses_column_gutter(0, Rect(0, 275, 80, 330), (55, 75)) == crossing_text
        assert list(article._images_cache) == ([] if crossing_text else [0])


def test_decoration_inside_table_is_rejected_before_recurrence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A local table overlap makes document-wide furniture detection unnecessary."""
    with pymupdf.open() as document:
        for _ in range(2):
            page = document.new_page(width=400, height=600)
            page.insert_image(Rect(370, 240, 400, 470), stream=_image(140), keep_proportion=False)
        data = document.tobytes()
    with ArticlePDF(data, identifier="table-decoration") as article:
        monkeypatch.setattr(article, "get_table_rects", lambda *a, **k: [Rect(365, 225, 400, 500)])
        # Observe image recurrence, not the unrelated running-band detection.
        article.__dict__["header_rect"] = article.__dict__["footer_rect"] = Rect()
        assert article._get_figure_graphics(0, [], []) == []
        assert list(article._images_cache) == [0]


def test_image_beside_native_caption_skips_ocr_recurrence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A clear neighboring native caption is enough to skip OCR locally."""
    with pymupdf.open() as document:
        for n in range(2):
            page = document.new_page(width=400, height=600)
            page.insert_image(Rect(370, 240, 400, 470), stream=_image(140), keep_proportion=False)
            page.insert_text((280, 235), f"Figure {n + 1}. Results.", fontname="hebo", fontsize=10)
        data = document.tobytes()

    def no_ocr(*args: object) -> None:
        pytest.fail("image next to a clear native caption reached OCR")

    monkeypatch.setattr("artfinder.article_pdf.which", lambda _: "tesseract")
    monkeypatch.setattr("artfinder.article_pdf.read_raster_caption", no_ocr)
    with ArticlePDF(data, identifier="native-caption") as article:
        # Inspect caption discovery alone; the public caption mapping also
        # resolves figure crops, for which recurrence checks may be needed.
        found = article._find_figure_captions()
        assert {c.label: c.text for captions in found.values() for c in captions} == {
            "1": "Results.", "2": "Results.",
        }
        assert "_running_raster_furniture_keys" not in article.__dict__
