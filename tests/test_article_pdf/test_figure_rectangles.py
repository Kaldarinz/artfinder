"""
Tests for ArticlePDF figure rectangle extraction.
"""

import json
import pymupdf
import pytest
from collections.abc import Callable, Iterator
from pathlib import Path
from pytest import approx
from pymupdf import Rect

from artfinder.article_pdf import ArticlePDF


# Get the test PDFs directory
TEST_PDFS_DIR = Path(__file__).parent / "article_pdfs"
RECTANGLES_JSON = TEST_PDFS_DIR / "figure_rects.json"
RASTER_CAPTIONS_PDF = (
    "laser assisted synthesis of carbon nanoparticles with controlled viscosities"
    " for printing applications.pdf"
)
EXPECTED_RECTANGLES: dict[str, dict[str, list[float]]] = json.loads(
    RECTANGLES_JSON.read_text(encoding="utf-8")
)
EXPECTED_PRIMARY_PAGES = {
    "10.1002_admi.201500801.pdf": {"2": 2},
    "10.1002_chem.201702304.pdf": {"1": 3, "2": 4, "3": 5, "4": 6},
    "10.1002_cphc.201600863.pdf": {"1": 7, "2": 8, "3": 9, "4": 10, "5": 12},
    "10.1002_cphc.201601083.pdf": {"1": 2, "2": 2, "3": 3, "4": 3, "5": 4, "6": 4},
    # Figs. 1/6 and Fig. 2's x-axis title were already missed before the label barrier.
    "10.5012_bkcs.2009.30.7.1616.pdf": {"2": 1, "3": 1, "4": 1, "5": 2},
}

# Sparse: every unlisted figure is expected to occupy only its primary page.
PartBounds = dict[str, dict[str, list[tuple[int, list[float]]]]]
PRECEDING_PARTS: PartBounds = json.loads(
    (TEST_PDFS_DIR / "preceding_figure_parts.json").read_text(encoding="utf-8")
)
FOLLOWING_PARTS: PartBounds = json.loads(
    (TEST_PDFS_DIR / "following_figure_parts.json").read_text(encoding="utf-8")
)


@pytest.fixture
def expected_rectangles() -> dict[str, dict[str, list[float]]]:
    """Return the golden rectangles.

    Returns
    -------
    dict[str, dict[str, list[float]]]
        Rectangle coordinates by PDF name and figure label.
    """
    return EXPECTED_RECTANGLES


@pytest.fixture
def pdf_files() -> list[Path]:
    """Return the test PDF paths in deterministic order.

    Returns
    -------
    list[Path]
        PDFs in the golden corpus.
    """
    return sorted(TEST_PDFS_DIR.glob("*.pdf"))


class TestFigureRectangles:
    """Tests for figure rectangle extraction from PDF files."""

    def test_rectangles_json_exists(self) -> None:
        """Test that the rectangles JSON file exists."""
        assert RECTANGLES_JSON.exists(), f"Rectangles file not found: {RECTANGLES_JSON}"

    def test_rectangles_json_format(
        self, expected_rectangles: dict[str, dict[str, list[float]]]
    ) -> None:
        """Test that rectangles JSON has correct format."""
        assert isinstance(expected_rectangles, dict)
        assert len(expected_rectangles) > 0

        # Check structure of first entry
        first_pdf = next(iter(expected_rectangles.keys()))
        assert isinstance(expected_rectangles[first_pdf], dict)

    def test_figure_rectangles_consistency(self, pdf_files: list[Path]) -> None:
        """Test that multiple calls to figures return consistent rectangles."""
        if not pdf_files:
            pytest.skip("No PDF files found in test directory")

        with ArticlePDF(pdf_files[0]) as article:
            figures1 = article.figures
            figures2 = article.figures

            assert (
                figures1 == figures2
            ), "Multiple calls to figures should return same results"
            assert figures1 is figures2, "figures should be cached"

    @pytest.mark.parametrize("pdf_name", sorted(EXPECTED_RECTANGLES))
    def test_all_pdfs_rectangle_extraction(
        self, pdf_name: str, expected_rectangles: dict[str, dict[str, list[float]]],
        request: pytest.FixtureRequest,
    ) -> None:
        """Compare every label and rectangle, scheduling each PDF separately."""
        pdf_path = TEST_PDFS_DIR / pdf_name
        assert pdf_path.is_file(), f"Golden PDF not found: {pdf_path}"
        expected = expected_rectangles[pdf_name]
        raster = pdf_name == RASTER_CAPTIONS_PDF
        if raster:
            request.getfixturevalue("tesseract")
        with ArticlePDF(pdf_path) as article:
            figures = article.figures
            assert set(figures) == set(expected)
            for label, page_index in EXPECTED_PRIMARY_PAGES.get(pdf_name, {}).items():
                assert article.get_figures(page_no=page_index).get(label) is figures[label]
            for actual, golden in (
                ({k: f.preceding_parts for k, f in figures.items() if f.preceding_parts}, PRECEDING_PARTS),
                ({k: f.following_parts for k, f in figures.items() if f.following_parts}, FOLLOWING_PARTS),
            ):
                parts = golden.get(pdf_name, {})
                assert actual.keys() == parts.keys()
                for label, sequence in parts.items():
                    for (page, rect), (wanted_page, bounds) in zip(actual[label], sequence, strict=True):
                        assert page == wanted_page
                        assert tuple(rect) == approx(bounds, abs=0.01)
            for fig_label, expected_rect in expected.items():
                assert tuple(figures[fig_label].rect) == approx(
                    tuple(expected_rect), abs=2 if raster else None
                ), f"Rectangle mismatch for figure {fig_label}"


FRAMED_FIGURES_PDF = (
    "laser ablation-based one-step generation and bio-functionalization of gold"
    " nanoparticles conjugated with aptamers.pdf"
)


class TestFramePieces:
    """A frame around a figure and its caption, drawn as separate shapes."""

    # BMC's rounded box: hairline edges and 4 x 4 pt corner arcs.
    FRAME = [
        Rect(60.7, 536.1, 286.6, 536.4),
        Rect(286.6, 536.1, 290.6, 540.1),
        Rect(290.3, 540.1, 290.6, 726.2),
        Rect(286.6, 726.2, 290.6, 730.2),
        Rect(60.7, 730.0, 286.6, 730.2),
        Rect(56.7, 726.2, 60.7, 730.2),
        Rect(56.7, 540.1, 56.9, 726.2),
        Rect(56.7, 536.1, 60.7, 540.1),
    ]
    CAPTION = Rect(62.9, 697.9, 284.3, 725.8)

    @pytest.fixture
    def article(self) -> Iterator[ArticlePDF]:
        with ArticlePDF(TEST_PDFS_DIR / FRAMED_FIGURES_PDF) as article:
            yield article

    @pytest.fixture
    def gap_checks(self, article: ArticlePDF, monkeypatch: pytest.MonkeyPatch) -> Callable[[], int]:
        gap = article._gap_between
        checks = 0

        def counted_gap(rect: Rect, other: Rect) -> float:
            nonlocal checks
            checks += 1
            return gap(rect, other)

        monkeypatch.setattr(article, "_gap_between", counted_gap)
        return lambda: checks

    def test_pieces_framing_a_caption(self, article: ArticlePDF) -> None:
        """Every piece of an outline holding a caption is found."""
        assert article._frame_pieces(self.FRAME, [self.CAPTION]) == set(range(8))

    def test_pieces_framing_no_text(self, article: ArticlePDF) -> None:
        """An outline holding no caption or paragraph — the axes of a plot — stays."""
        assert article._frame_pieces(self.FRAME, [Rect(0, 0, 10, 10)]) == set()

    def test_figure_inside_the_frame_stays(self, article: ArticlePDF) -> None:
        """A drawing within the outline, off its border, is no piece of it."""
        inside = Rect(70, 600, 72, 650)
        found = article._frame_pieces([*self.FRAME, inside], [self.CAPTION])
        assert found == set(range(8))

    @pytest.mark.parametrize("horizontal", [False, True], ids=["vertical", "horizontal"])
    def test_distant_hairlines_do_not_need_pairwise_checks(
        self, article: ArticlePDF, gap_checks: Callable[[], int], horizontal: bool
    ) -> None:
        """Keep a frame with exact-margin corner gaps among unrelated strokes."""
        frame = [
            Rect(20, 2, 20, 18), Rect(2, 0, 18, 0),
            Rect(0, 2, 0, 18), Rect(2, 20, 18, 20),
        ]
        ticks = [
            Rect(0, p, 20, p) if horizontal else Rect(p, 0, p, 20)
            for p in range(1000, 20, -10)
        ]
        assert article._frame_pieces([*frame, *ticks], [Rect(5, 5, 15, 15)]) == set(range(4))
        assert gap_checks() < len(ticks)

    @pytest.mark.parametrize("offset", [(0, 60), (240, 0)], ids=["below", "beside"])
    def test_dense_plot_outside_caption_band(
        self, article: ArticlePDF, gap_checks: Callable[[], int], offset: tuple[int, int]
    ) -> None:
        """A dense plot beside or below a genuine frame needs no pairwise checks."""
        dx, dy = offset
        # Fit within one axis of the real frame, but completely outside the other.
        plot = [
            Rect(80 + dx + x / 10, 695 + dy + y / 10,
                 81 + dx + x / 10, 696 + dy + y / 10)
            for x in range(20) for y in range(20)
        ]
        assert article._frame_pieces([*plot, *self.FRAME], [self.CAPTION]) == set(
            range(len(plot), len(plot) + len(self.FRAME))
        )
        assert gap_checks() <= len(self.FRAME) * (len(self.FRAME) - 1) // 2

    def test_figures_sit_above_their_captions(self, article: ArticlePDF) -> None:
        """No figure is taken for the bottom of its frame, just under its caption."""
        assert len(article.figures) == 8
        for figure in article.figures.values():
            assert figure.rect.y1 <= figure.caption.rect.y0
            assert figure.rect.height > ArticlePDF.MIN_FIGURE_SIDE


@pytest.mark.parametrize(
    ("x", "next_fill", "next_opacity", "retained"),
    [
        (1, 0.3, 1.0, False),
        (379, 0.3, 1.0, False),
        (50, 0.3, 1.0, True),
        (1, 0.7, 1.0, True),
        (1, 0.3, 0.4, True),
        (1, None, 1.0, True),
    ],
    ids=["left-edge", "right-edge", "interior", "different-color", "different-opacity", "one-page"],
)
def test_only_repeating_edge_backplates_are_excluded(
    x: int, next_fill: float | None, next_opacity: float, retained: bool
) -> None:
    """A sidebar belongs to the page, not to a nearby figure cluster."""
    box = Rect(x, 120, x + 20, 270)
    with pymupdf.open() as doc:
        first = doc.new_page(width=400, height=400)
        # Repainting the same shape twice on one page does not count as repetition.
        for _ in range(2):
            first.draw_rect(box, color=None, fill=(0.3,) * 3)
        second = doc.new_page(width=400, height=400)
        if next_fill is not None:
            second.draw_rect(
                box, color=None, fill=(next_fill,) * 3, fill_opacity=next_opacity
            )
        pdf = doc.tobytes()
    with ArticlePDF(pdf, identifier="sidebar") as article:
        assert (box in article._get_figure_graphics(0, [], [])) is retained
        assert box in article.get_drawing_rects(0)


@pytest.mark.parametrize(
    ("fill", "opacity"), [((1.0,) * 3, 1.0), ((0.3,) * 3, 0.0)],
    ids=["white", "transparent"],
)
def test_invisible_fill_does_not_make_a_sidebar(
    fill: tuple[float, ...], opacity: float
) -> None:
    """A visible stroke cannot be disqualified by an invisible fill elsewhere."""
    box = Rect(1, 120, 21, 270)
    with pymupdf.open() as doc:
        first = doc.new_page(width=400, height=400)
        first.draw_rect(box, color=(0, 0, 0), fill=fill, fill_opacity=opacity)
        second = doc.new_page(width=400, height=400)
        second.draw_rect(box, color=None, fill=fill, fill_opacity=opacity)
        pdf = doc.tobytes()
    with ArticlePDF(pdf, identifier="invisible-fill") as article:
        assert box in article._get_figure_graphics(0, [], [])
        assert article._get_figure_graphics(1, [], []) == []
