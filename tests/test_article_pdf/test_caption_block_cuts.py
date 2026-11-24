"""Regression tests for internal caption cuts and neighbouring captions."""

from pathlib import Path

import pymupdf
import pytest

from artfinder.article_pdf import ArticlePDF
from artfinder.dataclasses import Rect, TextBlockPDF, TextLinePDF


def _line(text: str, rect: tuple[float, float, float, float]) -> TextLinePDF:
    """Build a line with one ordinary caption-font span.

    Parameters
    ----------
    text : str
        Line text.
    rect : tuple[float, float, float, float]
        Line and span bounding box.

    Returns
    -------
    TextLinePDF
        Synthetic caption line.
    """
    return TextLinePDF.from_dict(
        {
            "bbox": rect,
            "spans": [{"bbox": rect, "text": text, "size": 9, "font": "Caption"}],
        }
    )


def _block(lines: list[TextLinePDF]) -> TextBlockPDF:
    """Build a block enclosing its lines.

    Parameters
    ----------
    lines : list[TextLinePDF]
        Lines to include.

    Returns
    -------
    TextBlockPDF
        Synthetic text block.
    """
    rect = Rect()
    for line in lines:
        rect.include_rect(line.rect)
    return TextBlockPDF(rect=rect, lines=lines)


def test_caption_spacing_tolerates_small_font_metric_differences() -> None:
    """Keep regularly spaced text whose span boxes differ slightly in height."""
    # Core rectangles from the reported Figure 8: the first line's font
    # metrics shorten the measured first pitch from about 12.8 to 11.1 pt.
    block = _block(
        [
            _line("Figure 8. First line", (100, 425.45, 500, 436.92)),
            _line("second line", (100, 438.95, 500, 448.00)),
            _line("third line", (100, 451.09, 500, 460.82)),
            _line("last line.", (100, 463.91, 200, 473.62)),
        ]
    )

    kept, cut = ArticlePDF._cut_at_paragraph_break(block)

    assert not cut
    assert kept == block


@pytest.mark.parametrize("end, indent, cut", [(".", 10, True), (",", 10, False), (".", 0, False)])
def test_centered_caption_before_indented_paragraph(end: str, indent: int, cut: bool) -> None:
    """Both a finished centered line and a new paragraph indent are required."""
    block = _block([
        _line("Figure 1. First line", (100, 100, 400, 110)),
        _line(f"centered ending{end}", (160, 112, 340, 122)),
        _line("New line", (100 + indent, 124, 400, 134)),
        _line("following line.", (100, 136, 400, 146)),
    ])
    kept, actual = ArticlePDF._cut_at_paragraph_break(block)
    assert actual == cut
    assert kept.lines == (block.lines[:2] if cut else block.lines)


def test_distant_line_is_not_evidence_of_an_indent() -> None:
    """A centered caption sentence before a blank line still belongs to the caption."""
    lines = [
        _line("Figure 1. First line", (100, 100, 400, 110)),
        _line("centered ending.", (160, 112, 340, 122)),
        _line("Another centered sentence.", (110, 124, 390, 134)),
        _line("Unrelated line.", (100, 164, 390, 174)),
    ]
    kept, cut = ArticlePDF._cut_at_paragraph_break(_block(lines))
    assert cut and kept.lines == lines[:3]


def test_later_caption_survives_an_intervening_paragraph() -> None:
    """The paragraph break ending figure 1 is not the break opening figure 2."""
    lines = [
        _line("Figure 1. First line", (100, 100, 400, 110)),
        _line("centered ending.", (160, 112, 340, 122)),
        _line("An indented paragraph", (110, 124, 400, 134)),
        _line("continues here.", (100, 136, 400, 146)),
        _line("Figure 2. Second caption.", (100, 170, 400, 180)),
    ]
    first, second = ArticlePDF._normalize_caption_block(_block(lines))
    assert ArticlePDF._cut_at_paragraph_break(first)[0].lines == lines[:2]
    assert second.lines == lines[4:]


@pytest.mark.parametrize("leading_label", [False, True])
def test_separated_openings_survive_stitching(tmp_path: Path, leading_label: bool) -> None:
    """All three captions survive a same-leading break followed by a blank line."""
    labels = [_line("Axis", (110, 75, 130, 85))] if leading_label else []
    block = _block([
        *labels,
        _line("Figure 1. First line", (100, 100, 400, 110)),
        _line("centered ending.", (160, 112, 340, 122)),
        _line("Figure 2. New line", (110, 124, 400, 134)),
        _line("continues here.", (100, 136, 400, 146)),
        _line("Figure 3. Third caption.", (100, 170, 400, 180)),
    ])
    source = tmp_path / "three.pdf"
    with pymupdf.open() as document:
        document.new_page()
        document.save(source)
    with ArticlePDF(source) as article:
        article._text_cache[0] = ArticlePDF._normalize_caption_block(block)
        assert article.figure_captions == {
            "1": "First line centered ending.", "2": "New line continues here.", "3": "Third caption.",
        }


@pytest.mark.parametrize("tail_x, is_cell", [(202, False), (230, True)])
def test_cell_gap_ignores_nested_script(tail_x: int, is_cell: bool) -> None:
    """Measure blank space from the enclosing text, not an inset subscript."""
    opening = _line("Fig. 1. Spectrum", (100, 80, 200, 90))
    block = _block([
        opening,
        _line("Intensity of E", (100, 100, 200, 110)),
        _line("2", (175, 106, 180, 112)),
        _line("mode", (tail_x, 100, tail_x + 20, 110)),
    ])

    kept, cut = ArticlePDF._cut_at_table_row(block)

    assert cut == is_cell
    assert kept.lines == ([opening] if is_cell else block.lines)


@pytest.mark.parametrize("script_first", [True, False])
@pytest.mark.parametrize("neighbor_x", [65, 125], ids=["gap-before", "gap-after"])
def test_shared_edge_uses_full_height_text(script_first: bool, neighbor_x: int) -> None:
    """A script sharing a text edge must not shrink the allowed gap on either side."""
    opening = _line("Figure 1. Caption", (100, 80, 200, 90))
    script = _line("2", (100, 104, 110, 110))
    base = _line("E", (100, 100, 110, 110))
    neighbor = _line("mode", (neighbor_x, 100, neighbor_x + 20, 110))
    fragments = [script, base] if script_first else [base, script]
    row = [neighbor, *fragments] if neighbor_x < 100 else [*fragments, neighbor]
    block = _block([opening, *row])

    assert ArticlePDF._cut_at_table_row(block) == (block, False)


@pytest.mark.parametrize("kind", ["Figure", "Table"])
@pytest.mark.parametrize("cut_at", ["blank_line", "table_row"])
def test_internal_cut_does_not_skip_next_caption(
    tmp_path: Path, kind: str, cut_at: str
) -> None:
    """A cut ends this caption, not processing of the next text block."""
    lines = [
        _line(f"{kind} 1. First caption", (100, 100, 400, 110)),
        _line("continued.", (100, 113, 400, 123)),
    ]
    if cut_at == "blank_line":
        lines.append(_line("A following paragraph.", (100, 145, 400, 155)))
    else:
        lines.extend(
            [
                _line("Cell A", (100, 126, 150, 136)),
                _line("Cell B", (300, 126, 350, 136)),
            ]
        )
    blocks = [
        _block(lines),
        _block([_line(f"{kind} 2. Second caption.", (100, 300, 400, 310))]),
    ]
    source = tmp_path / "captions.pdf"
    with pymupdf.open() as document:
        document.new_page()
        document.save(source)

    with ArticlePDF(source) as article:
        article._text_cache[0] = blocks
        cache = (
            article._figure_captions_cache
            if kind == "Figure"
            else article._table_captions_cache
        )
        captions = {caption.label: caption.text for caption in cache[0]}

    assert captions == {"1": "First caption continued.", "2": "Second caption."}
