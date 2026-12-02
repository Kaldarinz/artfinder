"""Regression tests for attaching native PDF text to figure graphics."""

import pymupdf
import pytest
from pymupdf import Rect

from artfinder.article_pdf import ArticlePDF


@pytest.mark.parametrize("shared_caption", [False, True])
@pytest.mark.parametrize("label_rows", [1, 2])
def test_grouped_panel_letters(shared_caption: bool, label_rows: int) -> None:
    """Attach separate lines, then let captions decide figure membership."""
    panels = [Rect(60, 120, 240, 260), Rect(300, 120, 480, 260)]
    with pymupdf.open() as document:
        page = document.new_page()
        for panel in panels:
            page.draw_rect(panel, color=(0, 0, 1), fill=(0.7, 0.8, 1))
        for row in range(label_rows):
            for panel in panels:
                page.insert_text(
                    (panel.x0 + 5, 140 + 80 * row),
                    f"({chr(ord('a') + row)})",
                    fontname="hebo",
                    fontsize=10,
                )
        for index, panel in enumerate(panels[:1] if shared_caption else panels):
            page.insert_text(
                (panel.x0, 290 + 20 * index),
                f"Figure {index + 1}. Measurements.",
                fontname="hebo",
                fontsize=10,
            )
        data = document.tobytes()
    with ArticlePDF(data, identifier="grouped-labels") as article:
        # Verify the input really has the problematic extraction layout:
        # one text block per row, with a line in each separate graphic.
        grouped = [
            block
            for block in article._text_cache[0]
            if block.text in ("(a) (a)", "(b) (b)")
        ]
        assert len(grouped) == label_rows
        for block in grouped:
            assert len(block.lines) == 2
            assert all(block.rect.intersects(panel) for panel in panels)
        if shared_caption:
            assert set(article.figures) == {"1"}
            assert article.figures["1"].rect == panels[0] | panels[1]
        else:
            assert set(article.figures) == {"1", "2"}
            assert article.figures["1"].rect == panels[0]
            assert article.figures["2"].rect == panels[1]


def test_multiline_label_still_attaches_in_full() -> None:
    """Splitting the attachment units must not truncate a stacked axis title."""
    panel = Rect(100, 120, 280, 260)
    with pymupdf.open() as document:
        page = document.new_page()
        page.draw_rect(panel, color=(0, 0, 1), fill=(0.7, 0.8, 1))
        page.insert_text(
            (65, 180), "Mean\nsize", fontname="hebo", fontsize=10
        )
        page.insert_text(
            (100, 290), "Figure 1. Measurements.", fontname="hebo", fontsize=10
        )
        data = document.tobytes()
    with ArticlePDF(data, identifier="multiline-label") as article:
        label = next(block for block in article._text_cache[0] if block.text == "Mean size")
        assert len(label.lines) == 2
        assert article.figures["1"].rect == panel | label.rect


@pytest.mark.parametrize("kind", ["Figure", "Table"])
def test_label_expansion_does_not_cover_caption(kind: str) -> None:
    """Keep a nearby panel letter, but not an equation off the lower corner."""
    panel = Rect(60, 100, 250, 220)
    with pymupdf.open() as document:
        page = document.new_page()
        page.draw_rect(panel, color=(0, 0, 1), fill=(0.7, 0.8, 1))
        # Put the panel letter between the caption and equation in the PDF
        # stream so the extractor puts them in separate blocks.
        page.insert_text((60, 236), f"{kind} 1. Measurements.", fontname="hebo", fontsize=10)
        page.insert_text((258, 198), "(a)", fontname="hebo", fontsize=10)
        page.insert_text((258, 237), "x = y", fontsize=10)
        data = document.tobytes()
    with ArticlePDF(data, identifier="label-next-to-caption") as article:
        label, equation = (
            next(b.rect for b in article._text_cache[0] if b.text == text)
            for text in ("(a)", "x = y")
        )
        (caption,) = (article.get_figure_caption_rects(0) if kind == "Figure"
                      else article.get_table_caption_rects(0))
        assert not equation.intersects(caption)
        assert (panel | equation).contains(caption)
        assert article._gap_between(panel, equation) < article.FIGURE_LABEL_GAP
        if kind == "Figure":
            assert article.figures["1"].rect == panel | label
        else:
            (cluster,) = article._get_figure_clusters_from_page(0)
            assert cluster.rect == panel | label


@pytest.mark.parametrize("caption_x", [260, 284], ids=["existing-overlap", "shallow-overlap"])
def test_attach_labels_beside_caption(caption_x: int) -> None:
    """Keep opposite-edge labels and allow a shallow overlap at the near edge."""
    panel = Rect(60, 100, 250, 220)
    protrusion = Rect(248, 100, 270, 120)
    with pymupdf.open() as document:
        page = document.new_page()
        for rect in (panel, protrusion):
            page.draw_rect(rect, color=(0, 0, 1), fill=(0.7, 0.8, 1))
        page.insert_text((caption_x, 142), "Figure 1. Measurements.", fontname="hebo", fontsize=10)
        page.insert_text((45, 182), "(a)", fontname="hebo", fontsize=10)
        page.insert_text((274, 118), "(b)", fontname="hebo", fontsize=10)
        data = document.tobytes()
    with ArticlePDF(data, identifier="labels-beside-caption") as article:
        labels = {b.text: b.rect for b in article._text_cache[0]}
        (caption,) = article.get_figure_caption_rects(0)
        assert not any(caption.intersects(r) for r in (panel, protrusion, labels["(b)"]))
        base = panel | protrusion
        left = base | labels["(a)"]
        right = left | labels["(b)"]
        limit = article.MAX_CAPTION_FIGURE_OVERLAP
        if caption_x == 260:
            assert (left & caption) == (base & caption)
            assert limit < (left & caption).width < (right & caption).width
            assert article.figures["1"].rect == left
        else:
            assert 0 < (right & caption).width < limit
            assert article.figures["1"].rect == right


def test_label_does_not_merge_clusters_across_captions() -> None:
    """The safe attachment to the second plot must not then merge the two plots."""
    first, second = Rect(137, 55, 235, 110), Rect(45, 130, 110, 200)
    with pymupdf.open() as document:
        page = document.new_page(width=400, height=600)
        for rect in (first, second):
            page.draw_rect(rect, color=(0, 0, 1), fill=(0.7, 0.8, 1))
        page.insert_text((145, 123), "Figure 1. Measurements.", fontname="hebo", fontsize=10)
        page.insert_text((145, 188), "Figure 2. Results.", fontname="hebo", fontsize=10)
        page.insert_text((122, 129), "(a)", fontsize=9)
        data = document.tobytes()
    with ArticlePDF(data, identifier="label-bridge") as article:
        label = next(b.rect for b in article._text_cache[0] if b.text == "(a)")
        first_caption, second_caption = article.get_figure_caption_rects(0)
        assert (first | label).intersects(first_caption)
        assert article._gap_between(first, second | label) <= article.FIGURE_GRAPHICS_GAP
        assert (first | second | label).contains(second_caption)
        assert {k: f.rect for k, f in article.figures.items()} == {"1": first, "2": second | label}


def test_label_merge_allows_unchanged_joint_caption_overlap() -> None:
    """Neither cluster alone covers the caption, but their union already does."""
    first, second = Rect(10, 10, 20, 20), Rect(20, 10, 30, 20)
    caption = Rect(15, 11, 25, 19)
    assert not first.contains(caption) and not second.contains(caption)
    assert not ArticlePDF._expands_into_caption(first, first | second, caption, second=second)
