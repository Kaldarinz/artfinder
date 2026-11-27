"""
Tests for ArticlePDF figure labels.
"""

import re
from statistics import median

import pymupdf
import pytest
from pathlib import Path
from pymupdf import Rect
from artfinder.article_pdf import ArticlePDF
from artfinder.dataclasses import TextBlockPDF, TextLinePDF


# Get the test PDFs directory
TEST_PDFS_DIR = Path(__file__).parent / "article_pdfs"
SUPPLEMENTARY_PDF = (
    TEST_PDFS_DIR
    / "laser fragmentation of colloidal gold nanoparticles with high-intensity nanosecond pulses_si.pdf"
)
LINE_NUMBERED_PDF = (
    TEST_PDFS_DIR / "tunable nanostructuring for van der waals materials_si.pdf"
)
APPENDIX_PDF = (
    TEST_PDFS_DIR
    / "optical and electron microscopic study of laser-based intracellular molecule delivery using peptide-conjugated gold nanoparticles_si.pdf"
)
APPENDIX_LABELS = {
    "A2.1",
    "A2.2",
    "A2.3",
    "A2.4",
    "A3.1",
    "A3.2",
    "A4.1",
    "A4.2",
    "A4.3",
    "A5.1",
    "A5.2",
    "A5.3",
    "A6",
}


def _numbered_line(page_no: int) -> TextLinePDF:
    """Build a one-line stub at a fixed left margin, one per page."""

    return TextLinePDF(
        rect=Rect(55.0, 100.0, 70.0, 113.0), wmode=0, dir=(1.0, 0.0), spans=[]
    )


def test_label_only_caption_does_not_consume_distant_text() -> None:
    with pymupdf.open() as doc:
        page = doc.new_page()
        page.draw_rect(Rect(80, 100, 240, 200), fill=(0, 0, 1))
        page.insert_text((140, 220), "Figure S1.")
        page.insert_text((80, 330), "An unrelated paragraph.")
        with ArticlePDF(doc.tobytes(), identifier="label-only") as article:
            assert article.figure_captions == {"S1": ""}
            assert article.figures["S1"].rect == Rect(80, 100, 240, 200)


@pytest.mark.parametrize("indent", [130, 160], ids=["space", "tab"])
def test_label_separated_from_legend_on_same_row(indent: int) -> None:
    with pymupdf.open() as doc:
        page = doc.new_page()
        page.insert_text((80, 200), "Figure 1.", fontsize=10, fontname="hebo")
        page.insert_text((indent, 200), "Measured spectrum.", fontsize=10)
        page.insert_text((indent, 212), "Second line.", fontsize=10)
        with ArticlePDF(doc.tobytes(), identifier="label-gap") as article:
            article._text_cache[0] = tuple(TextBlockPDF(l.rect, [l]) for b in article._text_cache[0]
                                           for l in b.lines)
            caption, = article._figure_captions_cache[0]
            assert caption.text == "Measured spectrum. Second line." and caption.lines_no == 2


@pytest.mark.parametrize(
    ("references", "delimiter"),
    [((1, 1, 1), ""), ((1, 2), ":")],
    ids=["repeated-references-undelimited-legends", "equal-coverage-delimited-legends"],
)
def test_caption_font_vote(references: tuple[int, ...], delimiter: str) -> None:
    """References printed first must not outvote a better-supported legend style."""
    with pymupdf.open() as doc:
        page = doc.new_page()
        for i, label in enumerate(references):
            page.insert_text((50, 80 + 40 * i), f"Figure {label} shows the result.")
        for label in (1, 2):
            page.insert_text((50, 240 + 60 * label), f"Figure {label}{delimiter} Spectrum.",
                             fontname="tiro", fontsize=9)
        with ArticlePDF(doc.tobytes(), identifier="caption-vote") as article:
            assert article.figure_captions == {"1": "Spectrum.", "2": "Spectrum."}
            assert len(article.get_figure_caption_rects(0)) == 2


def test_caption_font_vote_preserves_multipart_legend() -> None:
    """A continuation marker distinguishes undelimited captions from a reference."""
    with pymupdf.open() as doc:
        doc.new_page().insert_text((80, 225), "Figure 1 shows the result.")
        for n, legend in enumerate(("Spectrum.", "(continued)"), 1):
            page = doc.new_page()
            page.draw_rect(Rect(80, 100, 200 + 5 * n, 200), fill=(1, 0, 0))
            page.insert_text((80, 225), f"Figure 1 {legend}", fontname="tiro")
        with ArticlePDF(doc.tobytes(), identifier="multipart-font-vote") as article:
            assert not article.get_figure_caption_rects(0)
            figure = article.get_figures(1)["1"]
            assert figure.caption.text == "Spectrum."
            assert figure.following_parts == ((2, Rect(80, 100, 210, 200)),)


@pytest.mark.parametrize("marker_first", [False, True])
def test_separately_styled_marker_does_not_compete_with_legend(marker_first: bool) -> None:
    """A differently styled continuation stays with its legend in either order."""
    crop = Rect(80, 100, 205, 200)
    with pymupdf.open() as doc:
        for marker in (marker_first, not marker_first):
            page = doc.new_page()
            page.draw_rect(crop, fill=(1, 0, 0))
            page.insert_text((80, 225), "Figure 1. " + ("(continued)" if marker else "Spectrum."),
                             fontname="helv" if marker else "tiro")
        with ArticlePDF(doc.tobytes(), identifier="separate-marker-font") as article:
            figure = article.get_figures(int(marker_first))["1"]
            assert article.figure_captions == {"1": "Spectrum."}
            if marker_first:
                assert figure.preceding_parts == ((0, crop),)
            else:
                assert figure.following_parts == ((1, crop),)


def test_marker_only_font_cannot_bridge_caption_and_body_sizes() -> None:
    """Only a full opening can center the tolerance window for caption size."""
    with pymupdf.open() as doc:
        page = doc.new_page()
        for n, (text, size) in enumerate([
            ("Figure 1. (continued)", 10.5), ("Figure 1. Spectrum.", 10.0),
            ("Figure 2. Detail.", 10.0), ("Figure 1 shows the result.", 11.0),
        ]):
            page.insert_text((80, 120 + 70 * n), text, fontsize=size)
        with ArticlePDF(doc.tobytes(), identifier="marker-font-size") as article:
            rects = article.get_figure_caption_rects(0)
            assert len(rects) == 3 and all(rect.y1 < 300 for rect in rects)


class TestCaptionLabel:
    """Tests for the label derived from a caption's opening words."""

    @pytest.mark.parametrize(
        ("caption", "expected"),
        [
            ("Figure 1. Sketch of the setup.", "1"),
            ("Fig. 1 Sketch of the setup.", "1"),
            ("Fig.1 Sketch of the setup.", "1"),
            ("Fig.S12: Size distributions.", "S12"),
            ("Figure.S2. Extinction spectra.", "S2"),
            ("Supplementary Fig.b02.01. Spectra.", "B2.1"),
            ("Fig 1 Sketch of the setup.", "1"),
            ("Figure S1. Extinction spectra.", "S1"),
            ("Fig. S12: Size distributions.", "S12"),
            ("Figure S 1 Relative mass distribution.", "S1"),
            ("FIGURE S4. TEM images.", "S4"),
            ("Figure S01. Leading zeros are dropped.", "S1"),
            ("Supplementary Figure 3 Cell viability.", "S3"),
            ("Supplementary Fig. S3 Cell viability.", "S3"),
            ("Supplemental Figure 2. Photographs of solutions.", "S2"),
            ("Supporting Figure 2. Photographs of solutions.", "S2"),
            ("Figure 1S. (a) Dynamics of conjugation.", "S1"),
            ("Fig. 12S: Size distributions.", "S12"),
            ("Supplementary Figure 2.1. Spectra.", "S2.1"),
            ("Supplementary Figure A2.1. Spectra.", "A2.1"),
            ("Supplementary Fig. b02.01. Spectra.", "B2.1"),
        ],
    )
    def test_label_of_caption(self, caption: str, expected: str) -> None:
        """Test that a caption's first line yields the expected figure label."""

        match = ArticlePDF.CAPTION_PATTERN.match(caption)
        assert match is not None, f"Caption not recognized: {caption!r}"
        assert ArticlePDF._caption_label(match) == expected

    @pytest.mark.parametrize(
        ("opening", "pattern"),
        [
            ("Figure", ArticlePDF.CAPTION_PATTERN),
            ("Table", ArticlePDF.TABLE_CAPTION_PATTERN),
        ],
    )
    @pytest.mark.parametrize(
        ("label", "expected"),
        [
            ("A2.1", "A2.1"),
            ("A2.2", "A2.2"),
            ("B2.1", "B2.1"),
            ("A6", "A6"),
            ("C 12.3.4", "C12.3.4"),
            ("a02.01", "A2.1"),
            ("2.1", "2.1"),
            ("02.01.003", "2.1.3"),
            ("S2.1", "S2.1"),
            ("2.1S", "S2.1"),
        ],
    )
    def test_hierarchical_labels(
        self, opening: str, pattern: re.Pattern[str], label: str, expected: str
    ) -> None:
        """Preserve appendix letters and every component for figures and tables."""

        caption = f"{opening} {label}: (a) Measurements."
        match = pattern.match(caption)
        assert match is not None
        assert ArticlePDF._caption_label(match) == expected
        assert caption[match.end() :] == "(a) Measurements."

    @pytest.mark.parametrize(
        "pattern", [ArticlePDF.CAPTION_PATTERN, ArticlePDF.TABLE_CAPTION_PATTERN]
    )
    @pytest.mark.parametrize(
        "label", ["1a", "1.2a", "A2.1a", "A2.1.3b", "A2.1_", "A2.1.3Sx"]
    )
    def test_panel_references_are_not_partially_matched(
        self, pattern: re.Pattern[str], label: str
    ) -> None:
        """Do not backtrack to a shorter number when a panel follows the label."""

        opening = "Table" if pattern is ArticlePDF.TABLE_CAPTION_PATTERN else "Figure"
        assert pattern.match(f"{opening} {label} shows the result.") is None

    @pytest.mark.parametrize(
        ("caption", "expected"),
        [
            ("Figure 1. (a) Setup; (b) spectra.", "(a) Setup; (b) spectra."),
            ("Figure 1S. (a) Dynamics.", "(a) Dynamics."),
            ("Fig. 2 [Reprinted from ref. 5]", "[Reprinted from ref. 5]"),
            ("Figure A2.1. (a) Setup; (b) spectra.", "(a) Setup; (b) spectra."),
            ("Figure A2.1: 10 particles.", "10 particles."),
        ],
    )
    def test_opening_bracket_is_kept(self, caption: str, expected: str) -> None:
        """Test that the caption pattern stops short of a bracket opening the text."""

        match = ArticlePDF.CAPTION_PATTERN.match(caption)
        assert match is not None, f"Caption not recognized: {caption!r}"
        assert caption[match.end() :] == expected

    @pytest.mark.parametrize(
        "text",
        [
            "Figures 1 and 2 show the setup.",
            "FigS1 shows the setup.",
            "FigureS1 shows the setup.",
            "Fig.S1a shows a panel.",
            "Fig.A2.1a shows a panel.",
            "Fig.SI1 is not supported yet.",
            "Fig. SI1 is not supported yet.",
            "Figure S-1 is not supported yet.",
            "Figure IV is not supported yet.",
            "The figure below shows the setup.",
        ],
    )
    def test_non_caption_is_not_matched(self, text: str) -> None:
        """Test that text without a supported figure label is not a caption."""

        assert ArticlePDF.CAPTION_PATTERN.match(text) is None


@pytest.mark.parametrize(
    ("label_font", "text_font", "expected"),
    [("hebo", "helv", {"2a": "Shows the setup."}), ("helv", "helv", {}), ("hebo", "hebo", {})],
)
def test_panel_caption_requires_a_distinct_label(
    label_font: str, text_font: str, expected: dict[str, str]
) -> None:
    """Accept a separately styled panel label, not a reference in uniform text."""

    with pymupdf.open() as document:
        page = document.new_page()
        page.insert_text((50, 200), "Fig. 02A ", fontname=label_font, fontsize=10)
        x = 50 + pymupdf.get_text_length("Fig. 02A ", fontname=label_font, fontsize=10)
        page.insert_text((x, 200), "Shows the setup.", fontname=text_font, fontsize=10)
        pdf = document.tobytes()
    with ArticlePDF(pdf, identifier="panel-caption") as article:
        assert article.figure_captions == expected


class TestSupplementaryFigures:
    """Tests for figures of a supplementary information document."""

    def test_supplementary_labels(self) -> None:
        """Test that supplementary captions are labelled with an `S` prefix."""

        with ArticlePDF(SUPPLEMENTARY_PDF) as article:
            labels = set(article.figures.keys())

        assert labels == {f"S{i}" for i in range(1, 12)}

    def test_extract_figures_keyed_by_label(self, tmp_path: Path) -> None:
        """Test that `extract_figures` returns a file per figure, keyed by label."""

        with ArticlePDF(SUPPLEMENTARY_PDF) as article:
            paths = article.extract_figures(output_path=tmp_path)
            labels = set(article.figures.keys())

        assert set(paths.keys()) == labels
        for label, path in paths.items():
            assert path.exists(), f"Figure {label} was not written to {path}"
            assert path.name.endswith(f"_fig_{label}.png"), path.name


class TestAppendixFigures:
    """Appendix labels survive caption detection, matching and PNG extraction."""

    def test_all_appendix_figures_found(self) -> None:
        """The real supplement contains thirteen distinct appendix figures."""

        with ArticlePDF(APPENDIX_PDF) as article:
            assert set(article.figures) == APPENDIX_LABELS
            assert set(article.figure_captions) == APPENDIX_LABELS
            for figure in article.figures.values():
                assert not figure.rect.is_empty
                assert figure.rect.y1 <= figure.caption.rect.y0

    def test_appendix_filenames(self, tmp_path: Path) -> None:
        """Hierarchical labels remain intact in returned keys and file names."""

        with ArticlePDF(APPENDIX_PDF, identifier="appendix") as article:
            paths = article.extract_figures(
                output_path=tmp_path, figure_label="A2.1", dpi=72
            )

        assert set(paths) == {"A2.1"}
        assert paths["A2.1"].name == "appendix_fig_A2.1.png"
        assert paths["A2.1"].is_file()


class TestLineNumbers:
    """Tests for manuscript line number detection."""

    def test_line_numbers_found_in_numbered_manuscript(self) -> None:
        """Test that every line number of a numbered manuscript is found."""

        with ArticlePDF(LINE_NUMBERED_PDF) as article:
            found = article._line_number_rects

        assert sum(len(rects) for rects in found.values()) == 92

    def test_line_numbers_removed_from_text_blocks(self) -> None:
        """Test that no detected line number survives in the text blocks."""

        with ArticlePDF(LINE_NUMBERED_PDF) as article:
            for page_no in range(article.file.page_count):
                line_numbers = article._line_number_rects[page_no]
                for block in article._text_cache[page_no]:
                    for line in block.lines:
                        assert article._rect_key(line.rect) not in line_numbers, (
                            f"line number {line.text!r} survived on page {page_no}"
                        )

    def test_caption_block_loses_its_line_number(self) -> None:
        """Test that a line number merged into a caption block is dropped.

        The caption of figure S1 shares its block with the line number `29`,
        which used to end up in the caption text.
        """

        with ArticlePDF(LINE_NUMBERED_PDF) as article:
            caption = article.figure_captions["S1"]

        assert not caption.endswith("29")
        assert "pictures" in caption

    def test_numbered_list_is_kept(self) -> None:
        """Test that a numbered list is not mistaken for line numbering.

        Page 7 of the fixture carries a list numbered 1-6, 1-5, 1-4, ...; a
        restart is what tells it apart from line numbering.
        """

        with ArticlePDF(LINE_NUMBERED_PDF) as article:
            kept = [
                line.text.strip()
                for block in article._text_cache[7]
                for line in block.lines
                if re.fullmatch(r"\d{1,4}", line.text.strip())
            ]

        assert len(kept) == 31

    def test_no_line_numbers_in_published_articles(self) -> None:
        """Test that no line numbers are detected in a typeset article."""

        for name in (
            "laser-ablation synthesis of colloidal zrn nanoparticles in different liquids.pdf",
            "laser fragmentation of colloidal gold nanoparticles with high-intensity nanosecond pulses_si.pdf",
        ):
            with ArticlePDF(TEST_PDFS_DIR / name) as article:
                found = article._line_number_rects
            assert sum(len(rects) for rects in found.values()) == 0, name

    def test_page_numbers_are_not_line_numbers(self) -> None:
        """Test that a page number, being alone on its page, is not a column."""

        column = [
            (page_no, 100 + page_no, _numbered_line(page_no))
            for page_no in range(20)
        ]
        assert not ArticlePDF._is_line_number_column(column, page_count=20)

    def test_gutter_excludes_the_line_number_column(self) -> None:
        """Test that the searchable area of a page starts past the line numbers."""

        with ArticlePDF(LINE_NUMBERED_PDF) as article:
            left, right = article._line_number_gutter(4)
            column = max(rect[2] for rect in article._line_number_rects[4])
            page_rect = article.file[4].rect

        assert left > column, "the gutter still includes the line number column"
        assert right == page_rect.x1, "nothing numbers the right margin here"

    def test_gutter_is_the_full_page_without_line_numbers(self) -> None:
        """Test that a page without line numbers keeps the full search area."""

        with ArticlePDF(SUPPLEMENTARY_PDF) as article:
            page_rect = article.file[1].rect
            assert article._line_number_gutter(1) == (page_rect.x0, page_rect.x1)

    def test_figures_exclude_the_line_number_column(self) -> None:
        """Test that no figure rectangle reaches into the line number column."""

        with ArticlePDF(LINE_NUMBERED_PDF) as article:
            for label, figure in article.figures.items():
                page_no = article._figure_label_to_page_ind[label]
                column = [rect[2] for rect in article._line_number_rects[page_no]]
                assert figure.rect.x0 > max(column), (
                    f"figure {label} reaches into the line number column"
                )


class TestLinePitch:
    """Tests for the measured line pitch and the caption stitching using it."""

    def test_pitch_exceeds_line_height_in_a_manuscript(self) -> None:
        """Test that extra leading is measured rather than assumed away."""

        with ArticlePDF(LINE_NUMBERED_PDF) as article:
            pitch = article.line_pitch
            heights = [
                line.rect.height
                for block in article._text_cache[4]
                for line in block.lines
            ]

        assert pitch == pytest.approx(15.84, abs=0.1)
        assert pitch > max(heights) + 1, "the leading of this document is not extra"

    def test_pitch_matches_the_line_numbers(self) -> None:
        """Test the measured pitch against the line numbers of the same document.

        Line numbering marks every text line, so the distance between
        consecutive numbers is an independent measure of the pitch.
        """

        with ArticlePDF(LINE_NUMBERED_PDF) as article:
            pitch = article.line_pitch
            gaps = []
            for rects in article._line_number_rects.values():
                tops = sorted(rect[1] for rect in rects)
                gaps += [b - a for a, b in zip(tops, tops[1:]) if b - a < 100]

        assert median(gaps) == pytest.approx(pitch, abs=0.5)

    def test_caption_is_stitched_across_blocks(self) -> None:
        """Test that a caption spread over several blocks is kept whole."""

        with ArticlePDF(LINE_NUMBERED_PDF) as article:
            caption = article.figure_captions["S1"]

        assert caption.startswith("Three-dimensional representation")
        assert caption.endswith("M(A)Xenes, Others).")


class TestParagraphWidth:
    """Tests for the paragraph width used to bound figures."""

    def test_table_does_not_win_over_body_text(self) -> None:
        """Test that a tall table is not taken for the body paragraph width.

        Page 7 of the fixture holds a table of d-spacings as six blocks of
        16-24 short lines, 261 pt wide, whose combined height exceeds that of
        the body text of the whole document.
        """

        with ArticlePDF(LINE_NUMBERED_PDF) as article:
            width = article.paragraph_width
            columns = article.columns_number

        assert width.mean == pytest.approx(468.3, abs=1.0)
        assert columns == 1, "a single-column document was read as two columns"

    def test_body_paragraphs_are_recognised(self) -> None:
        """Test that the body paragraphs of a page match the paragraph width."""

        with ArticlePDF(LINE_NUMBERED_PDF) as article:
            paragraphs = article.get_paragraph_rects(8)

        assert len(paragraphs) > 5, "no body paragraph matched the paragraph width"

    def test_figure_excludes_the_paragraph_above_it(self) -> None:
        """Test that a figure is bounded by the paragraph above it.

        Figure S5 has three lines of body text above it, each its own block in
        this document. While the paragraph width was the width of a table, none
        of them bounded the figure and all three were swallowed.
        """

        with ArticlePDF(LINE_NUMBERED_PDF) as article:
            figure = article.figures["S5"]
            full_width_lines = [
                block.rect
                for block in article._text_cache[8]
                if block.rect.y1 < 110
                and block.rect.width >= article.paragraph_width.min
            ]

        assert len(full_width_lines) == 2, "the fixture changed"
        for rect in full_width_lines:
            assert not figure.rect.contains(rect), (
                f"figure S5 swallowed the text block at {tuple(rect)}"
            )

    def test_figure_excludes_the_last_line_of_the_paragraph_above(self) -> None:
        """Test that a short last line above a figure is not absorbed into it.

        The last line of a paragraph is narrower than the body, so it is not a
        paragraph in its own right; it bounds the figure only once it has been
        joined to the paragraph it belongs to.
        """

        with ArticlePDF(LINE_NUMBERED_PDF) as article:
            figure = article.figures["S5"]
            image = article._images_cache[8][0].rect

        assert figure.rect.y0 >= image.y0
        assert tuple(figure.rect) == pytest.approx(tuple(image))

    def test_hanging_indent_lines_join_their_paragraph(self) -> None:
        """Test that the continuation lines of a reference list are paragraphs.

        A hanging indent makes every line after the first narrower than the
        body, so none of them has the paragraph width on its own.
        """

        pdf = (
            TEST_PDFS_DIR
            / "cytotoxicity of laser-synthesized nanoparticles of elemental bismuth.pdf"
        )
        with ArticlePDF(pdf) as article:
            paragraphs = article.get_paragraph_rects(3)
            trailing = [
                block.rect
                for block in article._text_cache[3]
                if block.rect.y0 > 615 and block.rect.width < article.paragraph_width.min
            ]

        assert trailing, "the fixture no longer has narrow trailing lines"
        for rect in trailing:
            assert any(
                paragraph.contains(rect) for paragraph in paragraphs
            ), f"the trailing line at {tuple(rect)} belongs to no paragraph"


class TestSupplementaryFixtures:
    """Tests for the supplementary information documents of the golden set."""

    def test_combined_document_keeps_both_figure_sets(self) -> None:
        """Test an article with its supplementary information bound to it.

        The four main captions of this article are set in one font and its three
        supplementary ones in another. The supplementary set is kept although its
        font is the less common one: no other opening carries its labels.
        """

        pdf = (
            TEST_PDFS_DIR
            / "whole-cell patch-clamp measurements of spermatozoa reveal an alkaline-activated ca channel_with_si.pdf"
        )
        with ArticlePDF(pdf) as article:
            labels = set(article.figures)
            supplementary_captions = [
                block.text.strip()
                for page_no in range(article.file.page_count)
                for block in article._text_cache[page_no]
                if block.text.strip().lower().startswith("supplementary figure")
            ]

        assert labels == {"1", "2", "3", "4", "S1", "S2", "S3"}
        assert len(supplementary_captions) == 3, "the fixture changed"

    def test_supplementary_file_without_body_text(self) -> None:
        """Test a supplementary file made of captions and figures only.

        Its handful of single-line captions cluster nowhere, so the paragraph
        width cannot be measured; the document is then read as single-column.
        """

        pdf = (
            TEST_PDFS_DIR
            / "boron nanoparticle-enhanced proton therapy for cancer treatment_si.pdf"
        )
        with ArticlePDF(pdf) as article:
            assert article.paragraph_width.mean == 0.0
            assert article.columns_number == 1
            assert set(article.figures) == {"S1", "S2", "S3", "S4", "S5"}

    def test_two_column_supplementary_file(self) -> None:
        """Test a two-column supplementary file whose pages hold no paragraph.

        A figure in a column with no body text beside it used to raise, as the
        column boundary was taken from an empty list of paragraphs.
        """

        pdf = (
            TEST_PDFS_DIR
            / "laser-synthesized plasmonic hfn-based nanoparticles as a novel multifunctional agent for photothermal therapy_si.pdf"
        )
        with ArticlePDF(pdf) as article:
            assert article.columns_number == 2
            assert set(article.figures) == {f"S{i}" for i in range(1, 8)}

    def test_publisher_download_stamp_is_not_a_paragraph(self) -> None:
        """Test the same supplementary file as downloaded from the publisher.

        The download adds a stamp printed up the right margin of every page, a
        text block a few points wide; counted as prose it outweighed the body
        text and became the paragraph width, and no figure was found.
        """

        stamped = (
            TEST_PDFS_DIR
            / "tunable nanostructuring for van der waals materials_si_watermarked.pdf"
        )
        with ArticlePDF(LINE_NUMBERED_PDF) as clean, ArticlePDF(stamped) as article:
            assert article.paragraph_width == clean.paragraph_width
            assert set(article.figures) == {f"S{i}" for i in range(1, 6)}
