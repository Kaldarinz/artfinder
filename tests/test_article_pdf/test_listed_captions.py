"""Copies in a figure legend list must not displace the printed captions."""

from pathlib import Path

import pymupdf
import pytest

from artfinder.article_pdf import ArticlePDF


@pytest.mark.parametrize("opening", ["Figure 2 shows", "Figure 2: Shows"])
def test_list_keeps_entries_without_an_inline_copy(tmp_path: Path, opening: str) -> None:
    """A shared number alone does not make a listed caption a copy."""
    path = tmp_path / "legends.pdf"
    with pymupdf.open() as doc:
        page = doc.new_page()
        shared = "distribution in the three samples shown in this plot at"
        page.insert_text((50, 100), f"Figure 1: The measured particle size {shared} room temperature.")
        page.insert_text((50, 200), f"{opening} the effect of heating.", fontname="cour")
        page = doc.new_page()
        page.insert_text((50, 50), "Figure legends:")
        page.insert_text((50, 100), f"Figure 1: The measured particle size {shared} 298 K.")
        page.insert_text((50, 200), "Figure 2: Shows the effect of cooling.")
        page.insert_text((50, 300), "Figure 3: A list-only caption.")
        doc.save(path)

    with ArticlePDF(path) as article:
        assert set(article.get_figures(0)) == {"1"}
        assert set(article.get_figures(1)) == {"2", "3"}
        assert article.figure_captions["1"].endswith("room temperature.")
        assert article.figure_captions["2"].endswith("cooling.")


def test_list_matches_a_caption_completed_on_the_next_page(tmp_path: Path) -> None:
    """The opening page need not contain four caption words on its own."""
    path = tmp_path / "continued.pdf"
    with pymupdf.open() as doc:
        page = doc.new_page()
        page.insert_text((90, 730), "Figure 1: Emission", fontsize=10)
        page.insert_text((90, 748), "spectroscopy measurements", fontsize=10)
        page = doc.new_page()
        page.insert_text((90, 70), "of particles.", fontsize=10)
        page = doc.new_page()
        page.insert_text((50, 50), "Figure captions")
        page.insert_text((50, 100), "Figure 1: Emission spectroscopy measurements of particles.", fontsize=10)
        doc.save(path)

    with ArticlePDF(path) as article:
        article.__dict__["line_pitch"] = 18.0
        assert article._figure_captions_cache[0][0].text.endswith("of particles.")
        assert not article.get_figures(2)


def test_caption_list_continues_on_a_text_only_page(tmp_path: Path) -> None:
    """Keep printed figures before and after a two-page legend list."""
    path = tmp_path / "pages.pdf"
    with pymupdf.open() as doc:
        page = doc.new_page()
        page.insert_text((50, 100), "Figure 1: First measurement.")
        page.insert_text((50, 200), "Figure 2: Second measurement.")
        page = doc.new_page()
        page.insert_text((50, 50), "Figure captions")
        page.insert_text((50, 100), "Figure 1: First measurement.")
        page = doc.new_page()
        page.draw_rect((50, 50, 150, 95), color=(1, 1, 1), fill=(1, 1, 1))
        page.draw_line((25, 805), (570, 805), width=0.5)
        page.insert_text((50, 100), "Figure 2: Second measurement.")
        page = doc.new_page()
        page.draw_rect((50, 160, 150, 220), fill=(0.5, 0.5, 0.5))
        page.insert_text((50, 245), "Figure 2: Second measurement.")
        doc.save(path)

    with ArticlePDF(path) as article:
        assert [set(article.get_figures(i)) for i in range(4)] == [{"1", "2"}, set(), set(), {"2"}]


@pytest.mark.parametrize("decoration", ["text-only", "edge-rule", "bounds-rejected"])
def test_caption_list_page_without_figures_does_not_load_other_drawings(
    decoration: str,
) -> None:
    """A caption-only lookup need not look for sidebars on the other pages."""
    with pymupdf.open() as doc:
        page = doc.new_page()
        page.draw_rect((80, 150, 180, 210), fill=(0.3,) * 3)
        page.insert_text((50, 245), "Figure 1: First measurement.")
        page.insert_text((50, 340), "Figure 2: Second measurement.")
        page = doc.new_page()
        page.insert_text((50, 50), "Figure captions")
        page.insert_text((50, 100), "Figure 1: First measurement.")
        page = doc.new_page()
        if decoration == "edge-rule":
            page.draw_rect((1, 120, 2, 420), color=None, fill=(0.3,) * 3)
        elif decoration == "bounds-rejected":
            # This unrotated drawing extends past the displayed page height.
            page.draw_rect((1, 120, 21, 630), color=None, fill=(0.3,) * 3)
            page.set_rotation(90)
        page.insert_text((50, 100), "Figure 2: Second measurement.")
        pdf = doc.tobytes()

    with ArticlePDF(pdf, identifier="text-only-list") as article:
        assert article.get_figure_caption_rects(2) == []
        assert set(article._drawings_cache) == {2}
