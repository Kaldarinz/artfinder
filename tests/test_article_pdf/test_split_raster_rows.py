"""Caption evidence for panel rows whose letters are part of the raster images."""

import json
from pathlib import Path
from unittest.mock import patch

import pymupdf
import pytest
from pymupdf import Rect

from artfinder._split_figures import raster_row_size
from artfinder.article_pdf import ArticlePDF
from tests.pdf_assertions import assert_stacked_png


SI = Path(__file__).parent / "article_pdfs" / "10.3390_nano7010006_si.pdf"


def test_s2_export_contains_both_original_rows(tmp_path: Path) -> None:
    """Compare the single PNG to panels a/b and c/d on their physical pages."""
    with ArticlePDF(SI) as article:
        png = article.extract_figures("S2", page_index=1, output_path=tmp_path, dpi=96)["S2"]
        preceding = json.loads(SI.with_name("preceding_figure_parts.json").read_text())[SI.name]["S2"]
        primary = json.loads(SI.with_name("figure_rects.json").read_text())[SI.name]["S2"]
        parts = [article.file[n].get_pixmap(dpi=96, clip=Rect(bounds))
                 for n, bounds in [*preceding, (1, primary)]]
        assert_stacked_png(png, parts, gap=8)


@pytest.mark.parametrize("dash", ["‐", "‑"])
def test_unicode_panel_range_is_not_ignored(dash: str) -> None:
    assert raster_row_size(f"(a) A; (b) B; (c) C; (d) D; (e{dash}g) controls") == 0


@pytest.mark.parametrize(("mention", "columns"), [("Panels e–h", 0), ("panels c and f", 0),
                                                   ("Panel E", 0), ("Panels a–d", 2)])
def test_explicit_panel_mentions_agree_with_enumerated_labels(mention: str, columns: int) -> None:
    assert raster_row_size(f"(a) A; (b) B; (c) C; (d) D. {mention} show controls.") == columns


def test_scoped_export_does_not_resolve_another_legends_split(tmp_path: Path) -> None:
    with ArticlePDF(SI) as article:
        with patch.object(article, "_unclaimed_split_tail", wraps=article._unclaimed_split_tail) as tail:
            article.extract_figures("S3", page_index=1, output_path=tmp_path)
            tail.assert_not_called()
            # This selected miss is not a miss for S2 or for marks on page 1.
            assert len(article.get_figure_rects(0)) == 2
            assert article.get_figure_images("S2", page_index=1) == [
                *article._images_cache[0][1:], *article._images_cache[1][:2],
            ]
            assert tail.call_count == 1


@pytest.mark.parametrize("case", ["aligned", "wrong-count", "repeated-letter", "misaligned",
                                  "staggered", "different-height", "native-label", "intervening-text", "claimed",
                                  "grouped", "ranged", "transparent", "crossing-rule", "margin-rule",
                                  "no-images", "no-previous-images",
                                  "rotated-previous", "rotated-local"])
def test_split_requires_two_unclaimed_rows_and_a_matching_legend(case: str) -> None:
    with pymupdf.open() as doc:
        for n in range(2):
            page = doc.new_page(width=400, height=500)
            top = (70 if case == "margin-rule" else 80) if n else 320
            if case == "margin-rule":
                page.draw_rect(Rect(25, 72, 360, 75), color=None, fill=(0.6,) * 3)
            for col in range(2):
                x = 70 + col * 126 + (20 if n and case == "misaligned" else 0)
                y = top + (12 if col and case == "staggered" else 0)
                height = 36 if not n and case == "different-height" else 72
                panel = Rect(x, y, x + 116, y + height)
                if (n and case == "no-images") or (not n and case == "no-previous-images"):
                    page.draw_rect(panel, fill=(0, 0, 1))
                else:
                    page.insert_image(panel, keep_proportion=False,
                                      stream=b"P6\n1 1\n255\n" + bytes((n * 120, col * 120, 200)))
            if n:
                letters = {"repeated-letter": "abbd", "wrong-count": "abcdef"}.get(case, "abcd")
                panel_list = "; ".join(f"({letter}) {i}" for i, letter in enumerate(letters))
                panel_list += {"grouped": "; (e, f) data", "ranged": "; (e-g) data"}.get(case, "")
                page.insert_text((65, 185), f"Figure 2. Spectra: {panel_list}.")
                if case == "crossing-rule":
                    page.draw_line((25, 110), (360, 110), width=0.5)
                if case == "transparent":
                    page.draw_rect(page.rect, color=None, fill=(0, 0, 1), fill_opacity=0)
                if case == "native-label":
                    page.insert_text((80, top + 15), "(a)")
            elif case == "claimed":
                page.insert_text((65, 415), "Figure 1. Different spectra.")
            elif case == "intervening-text":
                page.insert_text((65, 415), "Intervening text.")
            if (not n and case == "rotated-previous") or (n and case == "rotated-local"):
                page.set_rotation(90)
        with ArticlePDF(bytes(doc.tobytes()), identifier="rows") as article:
            if case == "no-images":
                article.get_figure_rects(0)  # A physical lookup probes the next page.
                assert 1 not in article._figure_matches_cache
            with (patch.object(article, "_unclaimed_split_tail", wraps=article._unclaimed_split_tail) as tail,
                  patch.object(article, "_has_visible_drawing", wraps=article._has_visible_drawing) as drawing):
                assert bool(article.figures["2"].preceding_parts) == (
                    case in ("aligned", "transparent", "margin-rule")
                )
                if case in ("staggered", "no-previous-images"):
                    tail.assert_not_called()
                if case == "staggered":
                    drawing.assert_not_called()
