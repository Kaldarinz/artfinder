"""
Article class for PDF analysis and figure extraction.

This module provides a comprehensive class for analyzing scientific articles in PDF format,
extracting figures, captions, and analyzing document structure.

A figure is identified by its caption label rather than by a number: `"1"` for
`Figure 1`, `"S1"` for `Figure S1`, `Fig. S1` or `Supplementary Figure 1`,
`"A2.1"` for `Figure A2.1`, and `"1a"` for a separately captioned `Fig. 1a`.
Letter prefixes, dotted numbers and panel letters keep these figures distinct.
"""

import html
import logging
import re
import subprocess
import unicodedata
from bisect import bisect_right
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import contextmanager
from copy import copy, deepcopy
from dataclasses import replace
from difflib import SequenceMatcher
from functools import cached_property, partial
from itertools import accumulate, chain
from math import floor, inf, isclose
from os import PathLike
from pathlib import Path
from shutil import copymode, which
from statistics import median
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any, Literal, NamedTuple, TypeVar, cast
from warnings import warn

import numpy as np
import pandas as pd
import pymupdf
from pymupdf import Pixmap, Rect
from scipy.optimize import linear_sum_assignment  # type: ignore[import-untyped]
from sklearn.cluster import DBSCAN  # type: ignore[import-untyped]

if TYPE_CHECKING:
    # PyMuPDF binds `Page` to a string before it defines the class, so mypy never
    # sees the class, nor what `Document` returns for a page.
    class Page(Any): ...

else:
    from pymupdf import Page

from artfinder._pdf_text import INVALID_TEXT_CONTROLS, TEXT_CONTROL_RANGES, UNKNOWN_GLYPH
from artfinder._raster_appearance import RasterPaint, image_paints, placement_key
from artfinder._raster_captions import read_raster_caption
from artfinder._split_figures import (
    PanelMark, aligned_panel_columns, continues_panel_sequence, ordered_panel_row, raster_row_size,
)
from artfinder.dataclasses import (
    CaptionFont,
    DocumentElementsPDF,
    DrawingObjectPDF,
    FigureCaptionPDF,
    FigureClusterPDF,
    FigurePDF,
    ImageInfoPDF,
    KeyedDict,
    Size,
    TablePDF,
    TextBlockPDF,
    TextLinePDF,
)
from artfinder.doi import iter_dois_in_text, normalize_doi, strip_doi_decorations
from artfinder.helpers import (
    clip_to_grid,
)

logger = logging.getLogger(__name__)

_Component = TypeVar("_Component", DrawingObjectPDF, ImageInfoPDF, TextBlockPDF)
_Captioned = TypeVar("_Captioned", FigurePDF, TablePDF)
_FigureLayer = Literal["figure", "vectors", "image", "text"]
_InlinePayloads = dict[int, tuple[bytes, bytes | None]]
_FilledFurnitureKey = tuple[Rect, tuple[int, ...], float]  # Position, fill, opacity.
# PyMuPDF exports its encryption constants dynamically.
_KEEP_ENCRYPTION: int = getattr(pymupdf, "PDF_ENCRYPT_KEEP")
_DAMAGED_CAPTION_SEPARATOR = re.compile(rf"[\ufffd{TEXT_CONTROL_RANGES}]+")
_TextSpanAnchor = tuple[str, float, tuple[float, float], tuple[float, float], int, int]


class _RasterFurnitureKey(NamedTuple):
    rect: Rect
    digest: bytes
    placement: tuple[float, float, float, float, float, float]  # Relative to visible bounds.
    margin: Literal["header", "footer"] | None  # If set, check body clearance.


_FurnitureKey = TypeVar("_FurnitureKey", _FilledFurnitureKey, _RasterFurnitureKey)


class _SeparatedCaption(TextBlockPDF):
    """A caption opening split at a measured break; never stitch it backwards."""


def _caption_part(lines: list[TextLinePDF], *, separated: bool = False) -> TextBlockPDF:
    """Build a caption fragment using only the bounds of its retained lines."""
    rect = Rect()
    for line in lines:
        rect.include_rect(line.rect)
    return (_SeparatedCaption if separated else TextBlockPDF)(rect, lines)


_Parts = tuple[tuple[int, Rect], ...]


class _PartOverrides(NamedTuple):
    removed: set[tuple[int, int]]  # Physical page and identity of the detected crop.
    replacements: dict[int, list[Rect]]  # Physical page -> caller's crops.


class _RenderCrop(NamedTuple):
    page: Page
    figure: FigurePDF
    clip: Rect  # Displayed page coordinates, shared by all output layers.


class _StackLayout(NamedTuple):
    bounds: pymupdf.IRect
    origins: list[tuple[int, int]]


class ArticlePDF:
    """
    A class for analyzing scientific articles in PDF format.

    This class provides methods for extracting figures, captions, analyzing document
    structure (columns, paragraphs), and identifying document headers.

    Figures are composed of vector graphics (drawings) and raster images and text elements.
    Every figure is keyed by its label, e.g. `1`, `S1`, `A2.1` or `1a`.
    Letter prefixes are uppercased, dotted numeric components are preserved,
    and leading zeros are dropped. Supplementary words or a trailing `S`
    supply an `S` prefix when the caption has no explicit letter prefix.

    Known limitations
    -----------------
    When several openings share a label, the caption filter favours the
    document's dominant caption font and size. Genuine duplicate captions in
    another font can therefore be dropped. Unique labels remain independent
    of the dominant font, including supplementary captions.

    Figure labels that no test PDF has needed yet are not recognised: `Fig. SI1`,
    `Figure S-1`, and Roman numerals.
    """

    COLUMN_NO_FITTING_FACTOR = 1.1
    "Factor to adjust column fitting when estimating number of columns."
    HEADER_MAX_FRACTION = 0.09
    "Maximum fraction of page height to consider for header detection."
    FOOTER_MAX_FRACTION = 0.09
    "Maximum fraction of page height to consider for footer detection."
    SIDEBAR_MAX_FRACTION = 0.09
    "Maximum width of a sidebar as a fraction of page width."
    BACKGROUND_STRIP_MAX_FRACTION = 0.02
    "Maximum height of a full-width raster strip as a fraction of page height."
    MARGIN_RULE_BAND_FRACTION = 0.15
    "Top and bottom bands in which a recurring wide filled rule can be furniture."
    RECTS_CLIP_PRECISION = 0
    "Precidion digits for clipping rects coordinates."
    MAX_IMAGE_AREA = 0.8
    "Maximum fraction of page area for an image to be considered valid."
    FIGURE_PART_GAP = 6.0
    "White gap in points between page fragments in a split-figure PNG."
    POINTS_PER_INCH = 72
    "Points in an inch, the unit PDF coordinates are given in."
    MIN_FIGURE_DPI = 150
    "Lowest resolution `dpi='auto'` rasterizes a figure at."
    MAX_FIGURE_DPI = 300
    """Highest resolution `dpi='auto'` rasterizes a figure at. Caps both the
    output size and the pixmap area for a figure carrying a print-resolution
    image."""
    VECTOR_FIGURE_DPI = 300
    """Resolution `dpi='auto'` rasterizes a figure holding no raster image at.
    Vectors and text carry no resolution of their own to measure, and render
    the more faithfully the higher it is."""
    _IMAGE_INFO_FLAGS = pymupdf.TEXT_PRESERVE_IMAGES | pymupdf.TEXT_CLIP

    MARGIN = 2
    "Margin in points for rectangles."
    MAX_LINE_PITCH = 60.0
    """Largest distance between consecutive text lines, in points, still counted
    as ordinary leading when measuring `line_pitch`."""
    MIN_PARAGRAPH_OVERLAP = 0.8
    """Fraction of a trailing line that must sit within the horizontal span of a
    paragraph for the line to belong to it."""
    LINE_PITCH_TOLERANCE = 0.15
    """How far the distance between two lines may differ from `line_pitch` or
    `paragraph_pitch`, as a fraction of it, for them to still be consecutive lines
    of one caption or paragraph."""
    MAX_SINGLE_SPACING = 1.3
    """Largest distance between consecutive lines of a single-spaced caption, as
    a multiple of the height of a line. Line boxes are shorter than the leading
    they are set at: 12 pt Times single-spaced by a word processor puts lines of
    13.5 pt 16 pt apart."""
    CAPTION_PAGE_EDGE_FRACTION = 0.15
    """Top and bottom page bands within which an unfinished caption can continue
    across a page break, as a fraction of each page's height."""
    MIN_FIGURE_IMAGE_OVERLAP = 0.9
    """Fraction of an image reaching above the bounds of a figure that must lie
    within them for the image to be part of the figure."""
    FIGURE_GRAPHICS_GAP = 10.0
    """Widest blank space, in points, between two drawings or images of one
    cluster of graphics."""
    FIGURE_LABEL_GAP = 15.0
    """Widest blank space, in points, between a cluster of graphics and a label
    set beside it. Wider than `FIGURE_GRAPHICS_GAP`: a rotated axis title stands
    off from the tick labels by more than the graphics stand off each other."""
    MIN_FIGURE_SIDE = 25.0
    """Shortest a cluster of graphics may be on its longer side, in points, to
    be a figure rather than a logo, an icon or a stroke of an equation."""
    MAX_FIGURE_CAPTION_GAP = 120.0
    """Widest blank space, in points, between a figure and the caption above or
    below it — compared against the distance `_caption_distance` reports, which
    weighs the ones set that way round. A caption beside its figure is bound by
    the width of the row it shares with it instead (see
    `_max_caption_distance`)."""
    MAX_FIGURE_PANEL_GAP = 40.0
    """Widest blank space, in points, across which a figure takes in a cluster
    of graphics no caption claimed — a panel set apart from the others."""
    MAX_FIGURE_PANEL_GAP_RATIO = 0.5
    """Widest horizontal gap between aligned panels, as a fraction of the
    narrower panel's width. Supplements the absolute gap for large panels on
    the same side of their caption, without joining distant small graphics."""
    CAPTION_ABOVE_FIGURE_WEIGHT = 1.5
    """Factor on the distance from a caption to a figure below it: a caption
    sits under its figure more often than over it."""
    SIDE_CAPTION_WEIGHT = 1.2
    "Factor on the distance from a caption to a figure beside it."
    MAX_HAIRLINE_WIDTH = 2.0
    """Thickest a drawing may be, in points, to be a rule rather than an area."""
    MIN_PAGE_RULE_LENGTH = 0.4
    """Shortest a hairline may be, as a fraction of the page width, to be a
    rule of the page — under a header, over the footnotes — rather than of a
    figure."""
    MAX_CAPTION_FIGURE_OVERLAP = 4.0
    """How far, in points, a figure may reach past the edge of the caption it
    faces and still count as above or below it. Also allow this much overlap
    from font boxes when attaching a label beside either edge of a caption."""
    MAX_FIGURE_TEXT_OVERLAP = 0.2
    """Largest fraction of a paragraph or caption a figure may cover when it
    takes in a panel no caption claimed."""
    WHITE_LEVEL = 0.97
    """Lowest value every component of a colour must reach for it to be taken
    as white, which leaves a drawing painted in it invisible on the page."""
    _CAPTION_NUMBER_PATTERN = r"(?:(?P<prefix>[A-Z])\s?)?(?P<number>\d+(?:\.\d+)*)"
    # A bad glyph between “Figure” and its number can be a separator. After
    # the number it may be part of the legend, as can a sign like “−” in “−5 mV”.
    _CAPTION_OPEN_SPACE = rf"[\s\ufffd{TEXT_CONTROL_RANGES}]"
    _CAPTION_CONTINUATION_PREFIX = re.compile(rf"^{_CAPTION_OPEN_SPACE}+")
    _CAPTION_LAYOUT_SPACE = rf"[^\S{TEXT_CONTROL_RANGES}]"
    _CAPTION_LABEL_END = (
        rf"(?!\w|\.\d){_CAPTION_LAYOUT_SPACE}*"
        rf"(?:\.{_CAPTION_LAYOUT_SPACE}*—|[.:;,|*—]|–(?!\s*\d)|-(?!\s*\d)(?=\s|$))?"
        # A reference in parentheses can end in both a period and a `)`.
        rf"{_CAPTION_LAYOUT_SPACE}*(?:\){_CAPTION_LAYOUT_SPACE}*)?"
    )
    _CAPTION_LABEL_PATTERN = rf"{_CAPTION_NUMBER_PATTERN}(?P<suffix>S)?{_CAPTION_LABEL_END}"
    """Shared label grammar: an optional letter and dot-separated numbers.
    The boundary also prevents backtracking to a shorter label in `A2.1a`."""
    _FIGURE_CAPTION_START = (
        rf"^{_CAPTION_OPEN_SPACE}*(?:(?P<supp>supplementary|supplemental|supporting){_CAPTION_OPEN_SPACE}+)?"
        rf"Fig(?:ure)?(?:\.{_CAPTION_OPEN_SPACE}*|{_CAPTION_OPEN_SPACE}+)"
    )
    CAPTION_PATTERN = re.compile(
        rf"{_FIGURE_CAPTION_START}{_CAPTION_LABEL_PATTERN}", re.IGNORECASE
    )
    """Pattern of a figure caption opening, e.g. `Fig. 1`, `Figure S2.`,
    `Figure 2S.`, `Supplementary Figure 3` or `Figure A2.1`.
    A period separates the opening from its label even without a space
    (`Fig.S1`, `Fig.1`); undotted `Fig` and `Figure` require whitespace.
    The `prefix` group holds an appendix or supplementary letter, `number`
    holds the numeric components, and `supp` and `suffix` mark supplementary
    figures. A label run into a letter is not an opening: `Figure 1a shows`
    can be a body reference. See `_caption_opening` for separately captioned panels."""
    _CONTINUED_CAPTION = re.compile(r"(?:\(\s*cont(?:inued)?\.?\s*\)|cont(?:inued)?)\.?", re.I)
    # Keep trailing S reserved for supplementary figures, not panel letters.
    _PANEL_CAPTION_PATTERN = re.compile(
        rf"{_FIGURE_CAPTION_START}{_CAPTION_NUMBER_PATTERN}"
        rf"(?P<panel>[A-RT-Z]){_CAPTION_LABEL_END}",
        re.IGNORECASE,
    )
    TABLE_CAPTION_PATTERN = re.compile(
        rf"^{_CAPTION_OPEN_SPACE}*(?:(?P<supp>supplementary|supplemental|supporting){_CAPTION_OPEN_SPACE}+)?"
        rf"Table{_CAPTION_OPEN_SPACE}+{_CAPTION_LABEL_PATTERN}",
        re.IGNORECASE,
    )
    """Pattern of a table caption opening, e.g. `Table 1.`, `Table S2.` or
    `Table B1.2`, with the groups of `CAPTION_PATTERN`."""
    MAX_CAPTION_DISTANCE = 1.5
    """How far from its caption a table body may start, and how far its blocks
    may follow each other, in line pitches."""
    MIN_TABLE_RULING_OVERLAP = 0.5
    """Fraction of a drawing that must lie inside a table body for the drawing to
    be part of the table — its ruling or the shading of its header."""
    MIN_CELL_GAP = 2.0
    """Narrowest gap, in line heights, between two lines on one baseline for
    them to be table cells rather than pieces of one line of a caption."""
    MAX_TABLE_CELL_CHARS = 30
    """Longest median line, in characters, for a block to read as table cells
    rather than as running text."""
    FONT_STYLE_PATTERN = re.compile(r"(?:ps)?(?:mt)?(?:[-,].*)?$")
    """Pattern of what follows a font's family in its name: a style after a dash
    or a comma (`Arial-BoldMT`, `Arial,Italic`) or a vendor suffix
    (`TimesNewRomanPSMT`). Matched against the lowercased name."""
    FONT_SIZE_TOLERANCE = 0.5
    "How far, in points, a font size may fall below the body size and still count as it."
    LINE_NUMBER_PATTERN = re.compile(r"^\d{1,4}$")
    """Pattern of a manuscript line number: a bare integer and nothing else on
    the line."""
    LINE_NUMBER_MAX_WIDTH = 0.1
    "Maximum width of a line number, as a fraction of the page width."
    LINE_NUMBER_ALIGN_TOLERANCE = 4.0
    "Maximum spread, in points, of the aligned edge of a line number column."
    LINE_NUMBER_MIN_COUNT = 15
    "Minimum number of members of a line number column."
    LINE_NUMBER_MULTILINE_PAGE_FRACTION = 0.25
    """Minimum fraction of pages that must carry two or more numbers of the same
    column. Separates line numbering from a page number in the footer, which
    occurs once per page."""
    TILE_MIN_REPEATED_GLYPHS = 10
    """Minimum number of glyphs drawn twice across a tile seam for a page to be
    read as tiled. No untiled page repeats a single one."""
    TILE_SEAM_TOLERANCE = 1.0
    """How far, in points, a fragment may start past the end of the fragment it
    continues, or its baseline may differ, and still be one line with it; and how
    far it must reach back over it to repeat its last glyph."""
    TILE_MAX_WORD_SPACE = 0.5
    """Widest gap between a line and the fragment continuing it, as a fraction of
    the line's height: a seam can fall on a word space."""
    TILE_MIN_WORD_SPACE = 0.15
    """Narrowest gap between a line and the fragment continuing it, as a fraction
    of the font size, read as a word space when neither of them carries one."""
    XMP_DOI_PATTERN = re.compile(
        r"(?:prism:doi|dc:identifier|doi)[^>]*>\s*(?:doi:)?(10\.\d{4,9}/[^<\s]+)",
        re.IGNORECASE,
    )
    "Pattern of a DOI inside the XMP metadata packet."
    XMP_NAMESPACES = {
        "dc": "http://purl.org/dc/elements/1.1/",
        "prism": "http://prismstandard.org/namespaces/basic/2.0/",
    }
    "Namespaces of the XMP properties `set_doi` writes the DOI to, by prefix."
    XMP_PACKET = (
        '<?xpacket begin="\ufeff" id="W5M0MpCehiHzreSzNTczkc9d"?>\n'
        '<x:xmpmeta xmlns:x="adobe:ns:meta/">\n'
        '<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">\n'
        "</rdf:RDF>\n"
        "</x:xmpmeta>\n"
        '<?xpacket end="w"?>'
    )
    "Empty XMP packet, for a PDF that has none to merge the DOI into."
    TITLE_JUNK_PATTERN = re.compile(
        r"^(?:untitled|unknown|unbekannt|sans titre|no title|title|none|null"
        r"|doi\b.*|microsoft \w+ - .*"
        r"|.*\.(?:pdf|docx?|rtf|odt|tex|dvi|e?ps|fm|indd|qx[dp]|txt|xml|html?|wpd))$",
        re.IGNORECASE,
    )
    """Pattern of a `title` metadata value that is not a title: a placeholder,
    a DOI, or the name of the file the PDF was made from (`Microsoft Word -
    paper.docx`, `BullLeb2322015Skribitskaya.fm`)."""
    SUPPLEMENT_HEADING_PATTERN = re.compile(
        r"^\s*(?:electronic\s+)?(?:supplementary|supplemental|supporting)"
        r"(?:\s+online)?\s+(?:information|materials?|data|text)\b"
        r"(?:\s*\(\w+\))?(?:\s+for\b)?[\s:.]*",
        re.IGNORECASE,
    )
    """Pattern of the heading a supplementary document sets before, or in place
    of, the title of its article: `Supporting Information`, `Supplementary
    Materials:`, `Supporting Online Material for`."""
    SUPPLEMENT_DETECTION_PATTERN = re.compile(
        rf"(?:{SUPPLEMENT_HEADING_PATTERN.pattern})"
        r"|^\s*(?:supplementary\s+"
        r"(?:fig(?:ure)?s?|tables?|notes?|methods?|appendix|appendices)"
        r"|online\s+resources?|associated\s+content)\b",
        re.IGNORECASE,
    )
    """Pattern, matched from the start of a line, of a line that marks a
    supplementary document: whatever `SUPPLEMENT_HEADING_PATTERN` matches, a
    Nature-style opening (`Supplementary Figure 1 |`, `Supplementary Fig. 1`,
    `Supplementary Table S1`), Springer's `Online Resource` and ACS's
    `Associated content`. Wider than `SUPPLEMENT_HEADING_PATTERN`, which
    strips headings from titles and must not eat `Supplementary Figure`."""
    TITLE_MIN_WORDS = 4
    """Fewest words a title may have. Shorter text set large at the top of a
    page is a journal banner (`Applied Surface Science`), a badge or a heading."""
    TITLE_MAX_PAGE_FRACTION = 0.5
    "How far down the first page, as a fraction of its height, a title may start."
    TITLE_MAX_LINE_GAP = 1.3
    """Widest blank space between the first two lines of a title, as a multiple
    of its font size. The lines after them keep the pitch of the first two."""
    TITLE_SIZE_RATIO = 0.9
    """Smallest font size, as a fraction of the largest title-like text on the
    page, still competing to be the title. A journal banner can be set a little
    larger than the title under it; of the competitors the longest wins."""
    REFERENCES_HEADING_PATTERN = re.compile(
        r"^[ \t]*(?:\d+\.?[ \t]*)?"
        r"(?:references and notes|references|bibliography|literature cited)"
        r"[ \t]*:?[ \t]*$",
        re.IGNORECASE | re.MULTILINE,
    )
    "Pattern of a standalone bibliography heading, used to stop the DOI search."
    _REFERENCE_LABEL = re.compile(r"^[ \t]*\[(\d+)\]", re.MULTILINE)
    _PUBLICATION_YEAR = re.compile(r"(?:^|[\s(,])(?:18|19|20)\d{2}\b")

    def __init__(self, pdf: PathLike | str | bytes, identifier: str = ""):
        """
        Initialize Article with a PDF file.

        Parameters
        ----------
        pdf : PathLike | str | bytes
            Path to the PDF file to analyze, or its raw bytes.
        identifier : str, optional
            Identifier for the article. If empty, falls back to the filename,
            then the DOI, then the first 50 characters of the first page's text.

        Raises
        ------
        FileNotFoundError
            If the PDF file does not exist.
        ValueError
            If the file cannot be opened as a PDF, or needs a password to be read.
        """

        self._raw_text_cache: dict[int, tuple[TextBlockPDF, ...]] = KeyedDict(
            self._get_raw_text_blocks_from_page
        )
        """Text blocks keyed by page number, before line numbers are removed."""
        self._text_cache: dict[int, tuple[TextBlockPDF, ...]] = KeyedDict(
            self._get_text_blocks_from_page
        )
        """Text blocks keyed by page number."""
        self._drawings_cache: dict[int, tuple[DrawingObjectPDF, ...]] = KeyedDict(
            self._get_drawing_objs_from_page
        )
        """Drawing objects keyed by page number."""
        self._oversized_image_bounds: dict[int, tuple[Rect, ...]] = {}
        self._images_cache: dict[int, tuple[ImageInfoPDF, ...]] = KeyedDict(
            self._get_image_info_from_page
        )
        self._raster_furniture_keys_cache: dict[int, tuple[_RasterFurnitureKey | None, ...]] = (
            KeyedDict(self._raster_furniture_keys_on_page)
        )
        self._paragraphs_cache: dict[int, tuple[Rect, ...]] = KeyedDict(
            self._get_paragraphs_from_page
        )
        """Paragraph rectangles keyed by page number."""
        self._figure_clusters_cache: dict[int, tuple[FigureClusterPDF, ...]] = (
            KeyedDict(self._get_figure_clusters_from_page)
        )
        """Clusters of graphics that could make up figures, keyed by page number."""
        self._figure_matches_cache: dict[int, dict[int, Rect]] = KeyedDict(
            self._match_figures_on_page
        )
        """Figure rectangles found from their graphics, keyed by page number,
        then by the index of their caption among the page's figure captions."""
        self._local_figures_cache: dict[int, tuple[FigurePDF, ...]] = KeyedDict(
            self._get_figures_from_page
        )
        self._panel_marks: dict[int, tuple[list[PanelMark], list[PanelMark]]] = KeyedDict(self._panel_marks_on_page)
        # Physical page lookups may discover any split; logical lookups only
        # need the native winner or one caption's raster evidence.
        self._native_splits: dict[int, tuple[int, Rect] | None] = KeyedDict(self._split_from_native_marks)
        self._raster_splits: dict[tuple[int, int], Rect | None] = KeyedDict(self._split_raster_row)
        self._split_figures: dict[int, tuple[int, Rect] | None] = KeyedDict(self._split_figure)
        # Only pages involved in explicit continuations need label indices.
        self._caption_indices: dict[int, dict[str, int]] = KeyedDict(self._caption_indices_on_page)
        self._marker_labels: dict[int, dict[str, None]] = KeyedDict(self._marker_labels_on_page)
        self._marker_anchors: dict[tuple[int, str], int | None] = {}
        self._linked_markers: dict[tuple[int, str], tuple[int, Rect] | None] = {}
        # Compare tuple identities without walking unchanged published runs.
        self._published_parts: dict[int, tuple[FigurePDF, _Parts, _Parts]] = {}
        # Continued label -> (original caption page, crop on this page).
        self._continued_parts: dict[int, dict[str, tuple[int, Rect]]] = KeyedDict(
            self._continued_parts_on_page
        )
        self._figures_cache: dict[int, tuple[FigurePDF, ...]] = KeyedDict(self._page_figures)
        """Figures keyed by page number."""
        self._tables_cache: dict[int, tuple[TablePDF, ...]] = KeyedDict(
            self._get_tables_from_page
        )
        """Tables keyed by page number."""
        self._table_label_to_page_ind: dict[str, int] = {}
        """Page index of each table, keyed by table label."""
        self._figure_label_to_page_ind: dict[str, int] = {}
        """Page index of each figure, keyed by figure label."""

        self.identifier = identifier
        if isinstance(pdf, (PathLike, str)):
            self.path = Path(pdf)
            if not self.path.exists():
                raise FileNotFoundError(f"PDF file not found: {pdf}")
            if len(self.identifier) == 0:
                self.identifier = self.path.name
        try:
            if hasattr(self, "path"):
                self.file = pymupdf.open(str(self.path))
            else:
                self.file = pymupdf.open(stream=pdf, filetype="pdf")
        except (
            Exception
        ) as e:  # noqa: BLE001 - pymupdf raises varied types for a bad file
            raise ValueError(f"Failed to open PDF file: {e}")
        # A user password hides the metadata and every page: `doi` would fail on
        # the missing metadata and any page read on the encryption.
        if self.file.needs_pass:
            self.file.close()
            raise ValueError(
                f"PDF is password-protected: {self.identifier or 'PDF from bytes'}"
            )

        if len(self.identifier) == 0:
            if self.doi is not None:
                self.identifier = self.make_valid_filename(self.doi)
            else:
                self.identifier = self.make_valid_filename(self._page(0).get_text()[:50])

    def __enter__(self):
        """Context manager entry."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit - closes the PDF."""
        self.close()

    def close(self):
        """Close the PDF document."""
        if hasattr(self, "file"):
            self.file.close()

    def __repr__(self):
        return f"Article('{self.identifier}', pages={len(self.file)})"

    def _page(self, page_no: int) -> Page:
        """Page `page_no` of the document, typed as `Page` (see its import)."""
        return self.file[page_no]

    @staticmethod
    def make_valid_filename(name: str) -> str:
        """
        Make a valid filename from a given string.

        Parameters
        ----------
        name : str
            Input string to convert to a valid filename.

        Returns
        -------
        str
            Valid filename string.
        """

        # Replace invalid characters with underscores
        valid_name = re.sub(r'[<>:"/\\|?*\n\r\t]', "_", name)
        # Truncate to a reasonable length
        return valid_name[:255]

    # Cached properties for expensive computations
    @cached_property
    def doi(self) -> str | None:
        """
        DOI of the article.

        Returns
        -------
        str | None
            DOI string if found, otherwise None.
        """

        return self._get_doi()

    @cached_property
    def title(self) -> str | None:
        """
        Title of the article.

        Taken from the `title` metadata when that is a title printed on the first
        page; publishers often leave a file name or a template's placeholder
        there instead. Otherwise read from the first page: the largest text near
        its top, wrapped lines joined.

        Returns
        -------
        str | None
            Title if found, otherwise None.
        """

        return self._get_title()

    @cached_property
    def is_supplement(self) -> bool:
        """
        Whether the document is supplementary material rather than an article.

        True when the first page either carries a supplementary heading set
        larger than body text near its top (`Supporting Information`,
        `Associated content`), or opens with a line marking it as one, at any
        size (`Electronic Supplementary Material (ESI) for …`, `Supplementary
        Figure 1 |`); see `SUPPLEMENT_DETECTION_PATTERN`. A main text's small
        `Supporting Information` link line or footnote is neither. Not caught:
        a supplement that opens directly on `Table S1`, an image-only one, and
        a letter-spaced heading that extracts as `S UPPORTING I NFORMATION`.

        Returns
        -------
        bool
            Whether the document looks like supplementary material.
        """

        if self.file.page_count == 0:
            return False
        return self._opens_with_supplement_line() or self._has_supplement_heading()

    def _opens_with_supplement_line(self) -> bool:
        """
        Internal method to tell whether one of the first page's first two lines
        marks the document as supplementary material.

        Lines are taken in order of their top, then left edge, at any size and
        including the header and running matter: an RSC supplement opens with
        its `Electronic Supplementary Material (ESI) for …` stamp, and sets its
        heading at body size.

        Returns
        -------
        bool
            Whether either line matches `SUPPLEMENT_DETECTION_PATTERN`.
        """

        lines = sorted(
            (
                line
                for block in self._text_cache[0]
                for line in block.lines
                if line.rotation == 0 and line.text.strip()
            ),
            key=lambda line: (line.rect.y0, line.rect.x0),
        )
        return any(
            self.SUPPLEMENT_DETECTION_PATTERN.match(line.text) for line in lines[:2]
        )

    def _has_supplement_heading(self) -> bool:
        """
        Internal method to tell whether the first page carries a supplementary
        heading where a title could be.

        Returns
        -------
        bool
            Whether a line matching `SUPPLEMENT_DETECTION_PATTERN` passes the
            same size and starting-position tests as a title.
        """

        # The pattern goes first: on a page without a match, the document-wide
        # body font and header are never needed.
        return any(
            self.SUPPLEMENT_DETECTION_PATTERN.match(line.text)
            and line.rect.y0 <= self._title_start_limit
            and self._title_candidate_font(block, line) is not None
            for block in self._text_cache[0]
            for line in block.lines
        )

    @cached_property
    def paragraph_width(self) -> Size:
        """
        Paragraph width for the entire document.

        Returns
        -------
        Size
            Mean, min, max of paragraph widths.
        """

        return self._calc_paragraph_width()

    @cached_property
    def line_pitch(self) -> float:
        """
        Distance between the baselines of consecutive text lines.

        Measured as the median distance between consecutive lines, so it
        reflects the leading the document is actually set with. This is not the
        same as the height of a line: a manuscript set with extra leading spaces
        its lines further apart than their glyphs are tall, and a caption
        continued on the next line is then not one line height below its
        predecessor but one pitch.

        Lines are paired inside a text block and also across consecutive
        blocks that overlap horizontally. The second is what measures a
        document exported from a word processor, which puts nearly every line
        in a block of its own: counting only within blocks leaves it a sample
        or two — a title over its subtitle — and a pitch far wider than the
        leading, at which no caption's continuation line is recognized.

        Returns
        -------
        float
            Median distance between consecutive lines, in points. Falls back to
            the median line height if the document has no two such lines.
        """

        gaps: list[float] = []
        heights: list[float] = []

        def add_gap(line: TextLinePDF, next_line: TextLinePDF) -> None:
            gap = next_line.rect.y1 - line.rect.y1
            if 0 < gap < self.MAX_LINE_PITCH:
                gaps.append(gap)

        for page_no in range(self.file.page_count):
            blocks = self._text_cache[page_no]
            for block in blocks:
                heights.extend(line.rect.height for line in block.lines)
                for line, next_line in zip(block.lines, block.lines[1:]):
                    add_gap(line, next_line)
            for block, next_block in zip(blocks, blocks[1:]):
                last, first = block.lines[-1].rect, next_block.lines[0].rect
                if min(last.x1, first.x1) > max(last.x0, first.x0):
                    add_gap(block.lines[-1], next_block.lines[0])
        if gaps:
            return median(gaps)
        return median(heights) if heights else 0.0

    @cached_property
    def _font_line_pitches(self) -> dict[tuple[str, float], float]:
        """
        Measure repeated leading separately for each text font and size.

        Captions can use intermediate leading: neither the body's pitch nor
        single spacing. Matching-font neighbouring lines provide evidence for
        that leading even when a caption has only two lines of its own.

        Returns
        -------
        dict[tuple[str, float], float]
            Median pitch by dominant font family and rounded size, requiring
            at least two samples per font.
        """

        gaps: dict[tuple[str, float], list[float]] = {}
        for page_no in range(self.file.page_count):
            lines = [
                line for block in self._text_cache[page_no] for line in block.lines
            ]
            fonts = [
                self._block_font(TextBlockPDF(rect=line.rect, lines=[line]))
                for line in lines
            ]
            for i, (line, following) in enumerate(zip(lines, lines[1:])):
                font = fonts[i]
                if font is None or font != fonts[i + 1]:
                    continue
                first, second = self._line_core(line), self._line_core(following)
                gap = second.y1 - first.y1
                if (
                    0.5 * min(first.height, second.height) < gap < self.MAX_LINE_PITCH
                    and min(first.x1, second.x1) > max(first.x0, second.x0)
                ):
                    gaps.setdefault(font, []).append(gap)
        return {font: median(values) for font, values in gaps.items() if len(values) >= 2}

    @cached_property
    def paragraph_pitch(self) -> float:
        """
        Distance between the baselines of consecutive lines of body paragraphs.

        `line_pitch` is measured over all the text of a document, and in a
        manuscript whose body is set at one and a half or double spacing the
        single-spaced references, tables and affiliations outnumber it. The
        leading of the body then differs from `line_pitch`, and the last line
        of a paragraph, narrower than the body, is not recognized as following
        it. Measuring over the lines of paragraph blocks alone gives the body's
        own leading.

        Lines are paired inside a block and across consecutive blocks that
        overlap horizontally, as for `line_pitch`.

        Returns
        -------
        float
            Median distance between consecutive paragraph lines, in points.
            Falls back to `line_pitch` if the document has no two such lines.
        """

        gaps: list[float] = []
        for page_no in range(self.file.page_count):
            lines = [
                line
                for block in self._text_cache[page_no]
                if self._is_paragraph_block(block)
                for line in block.lines
            ]
            for line, next_line in zip(lines, lines[1:]):
                gap = next_line.rect.y1 - line.rect.y1
                overlap = min(line.rect.x1, next_line.rect.x1) - max(
                    line.rect.x0, next_line.rect.x0
                )
                if overlap > 0 and 0 < gap < self.MAX_LINE_PITCH:
                    gaps.append(gap)
        return median(gaps) if gaps else self.line_pitch

    @cached_property
    def body_font(self) -> tuple[str, float]:
        """
        Font family and size the most text of the document is set in.

        The family is the one `_font_family` returns, so the bold and italic
        cuts of the body typeface count towards it too.

        Returns
        -------
        tuple[str, float]
            Font family and size, rounded to a tenth of a point. An empty family
            and a zero size if the document holds no text.
        """

        chars: Counter[tuple[str, float]] = Counter()
        for page_no in range(self.file.page_count):
            for block in self._text_cache[page_no]:
                for line in block.lines:
                    for span in line.spans:
                        font = (self._font_family(span.font), round(span.size, 1))
                        chars[font] += len(span.text.strip())
        most_common = chars.most_common(1)
        return most_common[0][0] if most_common else ("", 0.0)

    @cached_property
    def columns_number(self) -> int:
        """
        Number of columns in the document.

        Raises
        ------
        ValueError
            If the document has no pages with a valid width.

        Returns
        -------
        int
            The estimated number of columns (1, 2, etc.).
        """
        all_widths = [self._page(i).rect.width for i in range(self.file.page_count)]
        if len(all_widths):
            page_width = sum(all_widths) / len(all_widths)
        else:
            raise ValueError("No pages with valid width.")
        if self.paragraph_width.mean <= 0:
            # Nothing to divide the page by: a document of captions and figures
            # with no body text to measure, as a supplementary file often is.
            logger.debug(f"Paragraph width unknown, assuming one column in {self}.")
            return 1
        return floor(
            page_width / (self.paragraph_width.mean * self.COLUMN_NO_FITTING_FACTOR)
        )

    @cached_property
    def header_min_pages(self) -> int:
        """
        Number of pages an element must appear on to count as a header.

        A running header is not always printed on every page: many journals
        omit it on the first page, and some print it on alternating pages only,
        which in a four-page article leaves just two. The threshold therefore
        follows the page count instead of being fixed, low enough to accept
        alternating headers and high enough to reject an element that repeats on
        a couple of pages by coincidence.

        Returns
        -------
        int
            Minimum number of distinct pages.
        """

        return max(2, (self.file.page_count - 1) // 2)

    def _body_edges(self, page_no: int) -> tuple[float | None, float | None]:
        """Find the top and bottom of the page's paragraphs, if any."""
        paragraphs = self._paragraphs_cache[page_no]
        return (
            min((rect.y0 for rect in paragraphs), default=None),
            max((rect.y1 for rect in paragraphs), default=None),
        )

    def _repeating_rects_in(self, band: Rect, opposite_band: Rect, *, is_header: bool) -> list[Rect]:
        """
        Internal method to find what repeats at the same place inside a band.

        An element takes part if it reaches into the band at all, and its whole
        rectangle is what is ranked: a header is often set deeper than any fixed
        fraction of the page, and requiring the element to fit inside the band
        would keep the very lines the band should have covered out of it.

        What separates page furniture from content is the body text, not a size:
        a header ends above every paragraph of its page, a footer starts below
        them all. That keeps out an element that merely dips into the band —
        a caption at the foot of a page, or a sidebar running the height of it.
        Even on a page without paragraphs, an element reaching into both bands
        (such as a page background) belongs to neither.

        An image must also repeat its picture, not only its place: a figure-only
        supplement can set a figure of the same size at the top of every page,
        and with no body text on those pages nothing else keeps it out. A logo
        is the same picture on every page; figures differ.

        Note this reads `paragraph_width`, which is why `_calc_paragraph_width`
        selects on prose rather than on the tables, headers and footers found so
        far: it would otherwise be circular.

        Parameters
        ----------
        band : Rect
            Band of the page to search.
        opposite_band : Rect
            Objects also reaching this band belong to neither margin.
        is_header : bool
            Whether the band is at the top of the page rather than the bottom.

        Returns
        -------
        list[Rect]
            Rectangles appearing on the most pages, empty if none repeats on
            `header_min_pages` pages.
        """

        clip_precision = self.RECTS_CLIP_PRECISION
        while True:
            pages_of_rect: dict[tuple[Rect, bytes | None], set[int]] = {}
            for page_no in range(self.file.page_count):
                body_top, body_bottom = self._body_edges(page_no)

                rects: Iterable[tuple[Rect, bytes | None]] = chain(
                    (
                        (rect, None)
                        for rect in self.get_text_rects(
                            page_no=page_no, copy_rects=False
                        )
                    ),
                    (
                        (rect, None)
                        for rect in self.get_drawing_rects(
                            page_no=page_no, copy_rects=False
                        )
                    ),
                    (
                        (image.rect, image.digest)
                        for image in self._images_cache[page_no]
                    ),
                )
                for rect, digest in rects:
                    if not band.intersects(rect) or opposite_band.intersects(rect):
                        continue
                    if is_header:
                        if body_top is not None and rect.y1 > body_top:
                            continue
                    elif body_bottom is not None and rect.y0 < body_bottom:
                        continue
                    clipped = clip_to_grid(rect, clip_precision)
                    pages_of_rect.setdefault((clipped, digest), set()).add(page_no)

            page_counts = {
                len(pages)
                for pages in pages_of_rect.values()
                if len(pages) >= self.header_min_pages
            }
            if len(page_counts):
                break
            clip_precision -= 1
            if clip_precision < -1:
                return []

        most_pages = max(page_counts)
        return [
            rect
            for (rect, _), pages in pages_of_rect.items()
            if len(pages) == most_pages
        ]

    def _running_band(self, *, is_header: bool) -> Rect:
        """Bound the repeating furniture at one end of the page.

        Parameters
        ----------
        is_header : bool
            Search the top margin rather than the bottom.

        Returns
        -------
        Rect
            Full-width header or footer, empty if no furniture repeats.
        """
        page = cast(Rect, self._page(0).rect)
        top, bottom = Rect(page), Rect(page)
        top.y1 = page.y0 + page.height * self.HEADER_MAX_FRACTION
        bottom.y0 = page.y1 - page.height * self.FOOTER_MAX_FRACTION
        band, opposite = (top, bottom) if is_header else (bottom, top)
        common = self._repeating_rects_in(band, opposite, is_header=is_header)
        if not common:
            logger.debug(f"{'Header' if is_header else 'Footer'} rectangle not found for {self}.")
            return Rect()
        if is_header:
            band.y1 = max(rect.y1 for rect in common)
        else:
            band.y0 = min(rect.y0 for rect in common)
        return band

    @cached_property
    def header_rect(self) -> Rect:
        """
        Document header rectangle.

        The header is whatever occupies the same place in the top band of at
        least `header_min_pages` distinct pages.

        Returns
        -------
        Rect
            The header rectangle if found, otherwise an empty Rect.
        """

        return self._running_band(is_header=True)

    @cached_property
    def footer_rect(self) -> Rect:
        """
        Document footer rectangle.

        The mirror of `header_rect`: whatever occupies the same place in the
        bottom band of at least `header_min_pages` distinct pages. It gives the
        elements that end at the bottom of a page — a table printed below its
        caption, a figure taking in its panels — something to stop against.

        Returns
        -------
        Rect
            The footer rectangle if found, otherwise an empty Rect.
        """

        return self._running_band(is_header=False)

    @cached_property
    def _running_matter_rects(self) -> frozenset[tuple[float, float, float, float]]:
        """
        Rectangles of the page furniture: running heads, footers, page numbers.

        Anything printed at the same place on as many pages as a header must
        appear on is furniture rather than content, wherever on the page it sits.

        Returns
        -------
        frozenset[tuple[float, float, float, float]]
            Coordinates of the repeating rectangles.
        """

        pages_of_rect: dict[Rect, set[int]] = {}
        for page_no in range(self.file.page_count):
            for rect in self.get_text_rects(page_no=page_no, copy_rects=False):
                clipped = clip_to_grid(rect, self.RECTS_CLIP_PRECISION)
                pages_of_rect.setdefault(clipped, set()).add(page_no)
        return frozenset(
            self._rect_key(rect)
            for rect, pages in pages_of_rect.items()
            if len(pages) >= self.header_min_pages
        )

    def _is_running_matter(self, rect: Rect) -> bool:
        """
        Internal method to tell whether a rectangle is page furniture.

        Parameters
        ----------
        rect : Rect
            Rectangle of a text block.

        Returns
        -------
        bool
            Whether the rectangle is among `_running_matter_rects`, compared on
            the grid those are rounded to.
        """

        return (
            self._rect_key(clip_to_grid(rect, self.RECTS_CLIP_PRECISION))
            in self._running_matter_rects
        )

    def _is_sidebar(self, rect: Rect, page_width: float) -> bool:
        """Tell whether a tall narrow rectangle sits against either page edge."""
        return (
            0 < rect.width <= page_width * self.SIDEBAR_MAX_FRACTION
            and rect.height > rect.width
            and min(abs(rect.x0), abs(rect.x1 - page_width)) <= self.MARGIN
        )

    def _filled_furniture_key(
        self, drawing: DrawingObjectPDF, width: float, height: float,
        fill: tuple[int, ...] | None = None,
    ) -> _FilledFurnitureKey | None:
        """Key a simple filled sidebar or a broad rule near a page end."""
        if len(drawing.items) != 1 or drawing.items[0][0] != "re":
            return None
        rect = drawing.visible_rect
        # A painted rectangle marking the end of the text area can sit just
        # outside the footer band and be thicker than a stroked page hairline.
        if not self._is_sidebar(rect, width) and not (
            0 < rect.height <= 2 * self.MAX_HAIRLINE_WIDTH
            and rect.width > width * self.MIN_PAGE_RULE_LENGTH
            and (rect.y1 <= height * self.MARGIN_RULE_BAND_FRACTION
                 or rect.y0 >= height * (1 - self.MARGIN_RULE_BAND_FRACTION))
        ):
            return None
        fill = self._visible_fill(drawing) if fill is None else fill
        # A white outline on a colored fill changes its visible shape too.
        if fill is None or (drawing.type == "fs" and drawing.stroke_opacity > 0):
            return None
        return clip_to_grid(rect, self.RECTS_CLIP_PRECISION), fill, drawing.fill_opacity

    def _recurring_furniture_keys(
        self, pages: Iterable[Iterable[_FurnitureKey | None]],
    ) -> frozenset[_FurnitureKey]:
        """Count each key at most once per page, irrespective of overpainting."""
        counts = Counter(key for keys in pages for key in set(keys) if key is not None)
        minimum = self.header_min_pages
        return frozenset(key for key, count in counts.items() if count >= minimum)

    def _filled_furniture_keys_on_page(self, page_no: int) -> Iterator[_FilledFurnitureKey | None]:
        """Supply the filled decoration candidates of a physical page."""
        box = self._page(page_no).cropbox
        width, height = box.width, box.height
        for drawing in self._drawings_cache[page_no]:
            yield self._filled_furniture_key(drawing, width, height)

    @cached_property
    def _running_filled_furniture_keys(self) -> frozenset[_FilledFurnitureKey]:
        """Find simple margin decorations recurring in position and visible fill."""
        return self._recurring_furniture_keys(
            self._filled_furniture_keys_on_page(page_no) for page_no in range(self.file.page_count)
        )

    def _figure_drawing_rects(
        self, page_no: int, include: Callable[[Rect], bool], *, visible_only: bool = False,
    ) -> Iterator[Rect]:
        """Yield matching drawing bounds used to locate a figure, minus filled furniture."""
        box = self._page(page_no).cropbox
        width, height = box.width, box.height
        can_repeat = self.file.page_count >= self.header_min_pages
        for drawing in self._drawings_cache[page_no]:
            rect = drawing.visible_rect
            if not include(rect) or (visible_only and not self._is_visible_drawing(drawing)):
                continue
            if can_repeat and self._is_graphic_furniture(self._filled_furniture_key(drawing, width, height)):
                continue
            yield rect

    def _raster_furniture_key(
        self, image: ImageInfoPDF, width: float, height: float
    ) -> _RasterFurnitureKey | None:
        """Key a possible edge stamp, thin background strip or page-end logo."""
        rect = image.rect
        digest = image.digest
        # The digest hashes the source pixmap, not its separate opacity mask.
        if digest is None or image.has_mask or rect.is_empty:
            return None
        margin: Literal["header", "footer"] | None = None
        if not self._is_sidebar(rect, width) and not (
            rect.height <= height * self.BACKGROUND_STRIP_MAX_FRACTION
            and abs(rect.x0) <= self.MARGIN and abs(rect.x1 - width) <= self.MARGIN
        ):
            if 0 <= rect.y0 and rect.y1 <= height * self.HEADER_MAX_FRACTION:
                margin = "header"
            elif height * (1 - self.FOOTER_MAX_FRACTION) <= rect.y0 and rect.y1 <= height:
                margin = "footer"
            else:
                return None
        # The same source can be rotated or clipped to show different pixels.
        m = image.transform
        placement = (
            round(m.a, 3), round(m.b, 3), round(m.c, 3), round(m.d, 3),
            round(m.e - rect.x0, 3), round(m.f - rect.y0, 3),
        )
        return _RasterFurnitureKey(
            clip_to_grid(rect, self.RECTS_CLIP_PRECISION), digest, placement, margin
        )

    def _raster_furniture_keys_on_page(self, page_no: int) -> tuple[_RasterFurnitureKey | None, ...]:
        """Compute rectangle and paint identity once per raster candidate."""
        images = self._images_cache[page_no]
        if not images or self.file.page_count < self.header_min_pages:
            return (None,) * len(images)
        box = self._page(page_no).cropbox
        width, height = box.width, box.height
        return tuple(self._raster_furniture_key(image, width, height) for image in images)

    def _raster_furniture_evidence(self, page_no: int) -> Iterator[_RasterFurnitureKey]:
        """Count a page-end logo only on pages that show it outside the body."""
        body: tuple[float | None, float | None] | None = None
        for image, key in self._keyed_images(page_no):
            if key is None:
                continue
            if key.margin is not None:
                if body is None:
                    body = self._body_edges(page_no)
                top, bottom = body
                # The most frequent text can set a shallower running band than
                # a logo printed just below it. Filter the image itself, without
                # cutting the document-wide header deeper into other crops.
                if key.margin == "header" and (top is None or image.rect.y1 > top):
                    continue
                if key.margin == "footer" and (bottom is None or image.rect.y0 < bottom):
                    continue
            yield key

    @cached_property
    def _running_raster_furniture_keys(self) -> frozenset[_RasterFurnitureKey]:
        """Confirm that likely recurring rasters also repeat their clip and paint."""
        pages = range(self.file.page_count)
        possible = set(self._recurring_furniture_keys(
            self._raster_furniture_evidence(page_no) for page_no in pages
        ))
        paint_by_key: dict[_RasterFurnitureKey, RasterPaint] = {}
        for page_no in pages:
            if not possible:
                break
            # Image dictionaries don't describe the active opacity or the
            # shape of a clip. Check those only after metadata proves recurrence.
            candidates = [(key, placement_key(image.transform))
                          for image, key in self._keyed_images(page_no)
                          if key is not None and key in possible]
            if not candidates:
                continue
            paints = image_paints(self._page(page_no), {placement for _, placement in candidates})
            for key, placement in candidates:
                paint = paints.get(placement)
                if paint is None or paint_by_key.setdefault(key, paint) != paint:
                    possible.discard(key)
        return frozenset(possible)

    def _keyed_images(self, page_no: int) -> Iterator[tuple[ImageInfoPDF, _RasterFurnitureKey | None]]:
        """Pair raw image info with local furniture keys without checking repetition."""
        return zip(self._images_cache[page_no], self._raster_furniture_keys_cache[page_no], strict=True)

    def _is_graphic_furniture(self, key: _FilledFurnitureKey | _RasterFurnitureKey | None) -> bool:
        """Check only the recurrence cache for the given kind of candidate."""
        if isinstance(key, _RasterFurnitureKey):
            return key in self._running_raster_furniture_keys
        return key is not None and key in self._running_filled_furniture_keys

    def _figure_image_rects(self, page_no: int, include: Callable[[Rect], bool]) -> Iterator[Rect]:
        """Yield matching image bounds, excluding recurring raster furniture."""
        for image, key in self._keyed_images(page_no):
            if include(image.rect) and not self._is_graphic_furniture(key):
                yield image.rect

    def _has_element_for_figure(self, page_no: int, include: Callable[[Rect], bool]) -> bool:
        """Look for text or non-furniture graphics matching a local layout test."""
        return next(chain(
            (r for r in self.get_text_rects(page_no, copy_rects=False) if include(r)),
            self._figure_drawing_rects(page_no, include),
            self._figure_image_rects(page_no, include),
        ), None) is not None

    @cached_property
    def _line_number_rects(self) -> dict[int, frozenset[tuple[float, float, float, float]]]:
        """Rectangles of manuscript line numbers, keyed by page number."""

        return self._find_line_numbers()

    @cached_property
    def _figure_captions_cache(self) -> dict[int, tuple[FigureCaptionPDF, ...]]:
        """Figure captions in the document."""

        return self._find_figure_captions()

    @cached_property
    def figure_captions(self) -> dict[str, str]:
        """Figure captions in the document as text."""
        return {
            fig_label: figure.caption.text
            for fig_label, figure in self.figures.items()
        }

    @cached_property
    def figures(self) -> dict[str, FigurePDF]:
        return self.get_figures()

    @cached_property
    def _table_captions_cache(self) -> dict[int, tuple[FigureCaptionPDF, ...]]:
        """Table captions in the document."""

        return self._find_captions(self.TABLE_CAPTION_PATTERN)

    @cached_property
    def tables(self) -> dict[str, TablePDF]:
        """Tables in the document, keyed by table label."""

        return self.get_tables()

    @cached_property
    def table_captions(self) -> dict[str, str]:
        """Table captions in the document as text."""

        return {
            label: table.caption.text for label, table in self.tables.items()
        }

    @cached_property
    def figure_count(self) -> int:
        """Number of figures in the document."""
        return sum(len(captions) - len(self._continued_parts[n])
                   for n, captions in self._figure_captions_cache.items())

    # Public methods

    def get_text_rects(
        self,
        page_no: Page | int | None = None,
        clip: Rect | None = None,
        min_len: int | None = None,
        copy_rects: bool = True,
    ) -> list[Rect]:
        """
        Get rectangles for blocks of text from a specific page.

        Parameters
        ----------
        page_no : Page | int | None
            Page number (0-indexed). If None, return text rectangles for all document
        clip : Rect | None, optional
            Rectangle to clip the text blocks.
        min_len : int | None, optional
            Minimum length of text blocks to include.
        copy_rects : bool, default=True
            Whether to return copies of the rectangles or references.

        Returns
        -------
        list[Rect]
            List of text rectangles.
        """

        if isinstance(page_no, Page):
            page_no = cast(int, page_no.number)

        result: list[Rect] = []
        blocks: Iterable[TextBlockPDF]
        if page_no is None:
            blocks = chain.from_iterable(
                [self._text_cache[i] for i in range(self.file.page_count)]
            )
        else:
            blocks = self._text_cache[page_no]
        for block in blocks:
            if (clip is None or clip.contains(block.rect)) and (
                min_len is None or len(block.text.strip()) >= min_len
            ):
                if copy_rects:
                    result.append(copy(block.rect))
                else:
                    result.append(block.rect)
        return result

    def get_drawing_rects(
        self,
        page_no: Page | int | None = None,
        clip: Rect | None = None,
        copy_rects: bool = True,
    ) -> list[Rect]:
        """
        Get drawing bounds, limited by their active clips, from a specific page.

        Parameters
        ----------
        page_no : Page | int | None
            Page number (0-indexed). If None, return drawing rectangles for all document
        clip : Rect | None, optional
            Rectangle to clip the drawing blocks.
        copy_rects : bool, default=True
            Whether to return copies of the rectangles or references.

        Returns
        -------
        list[Rect]
            List of drawing rectangles.
        """

        return self._get_rects_by_type(
            rect_type="_drawings", page_no=page_no, clip=clip, copy_rects=copy_rects
        )

    def get_image_rects(
        self,
        page_no: Page | int | None = None,
        clip: Rect | None = None,
        copy_rects: bool = True,
    ) -> list[Rect]:
        """
        Get image rectangles from a specific page.

        Parameters
        ----------
        page_no : Page | int | None
            Page number (0-indexed). If None, return image rectangles for all document
        clip : Rect | None, optional
            Rectangle to clip the image blocks.
        copy_rects : bool, default=True
            Whether to return copies of the rectangles or references.

        Returns
        -------
        list[Rect]
            List of image rectangles.
        """

        return self._get_rects_by_type(
            rect_type="_images", page_no=page_no, clip=clip, copy_rects=copy_rects
        )

    def get_figure_caption_rects(
        self,
        page_no: Page | int | None = None,
        clip: Rect | None = None,
        copy_rects: bool = True,
    ) -> list[Rect]:
        """
        Get figure caption rectangles from a specific page.

        Parameters
        ----------
        page_no : Page | int | None
            Page number (0-indexed). If None, return figure caption rectangles for all document
        clip : Rect | None, optional
            Rectangle to clip the figure caption blocks.
        copy_rects : bool, default=True
            Whether to return copies of the rectangles or references.

        Returns
        -------
        list[Rect]
            List of figure caption rectangles.
        """

        return self._get_rects_by_type(
            rect_type="_figure_captions",
            page_no=page_no,
            clip=clip,
            copy_rects=copy_rects,
        )

    def get_paragraph_rects(
        self,
        page_no: Page | int | None = None,
        clip: Rect | None = None,
        copy_rects: bool = True,
    ) -> list[Rect]:
        """
        Get paragraph rectangles from a specific page.

        Parameters
        ----------
        page_no : Page | int | None
            Page number (0-indexed). If None, return paragraph rectangles for all document
        clip : Rect | None, optional
            Rectangle to clip the paragraph blocks.
        copy_rects : bool, default=True
            Whether to return copies of the rectangles or references.

        Returns
        -------
        list[Rect]
            List of paragraph rectangles.
        """

        if isinstance(page_no, Page):
            page_no = cast(int, page_no.number)

        pages: Iterable[int]
        if page_no is None:
            pages = range(self.file.page_count)
        else:
            pages = [page_no]

        result: list[Rect] = []
        for page in pages:
            for rect in self._paragraphs_cache[page]:
                if clip is not None and not clip.contains(rect):
                    continue
                result.append(copy(rect) if copy_rects else rect)
        return result

    def _get_paragraphs_from_page(self, page_no: int) -> tuple[Rect, ...]:
        """
        Internal method to find the body paragraphs of a page.

        A paragraph is a text block of body width, grown over the lines that
        follow it: the last line of a paragraph is shorter than the rest and the
        continuation lines of a hanging indent are narrower than the body, so
        neither has the body width, yet both belong to the paragraph. Left out,
        they are seen as free-standing text and end up inside a figure that
        happens to sit under them.

        A line joins the paragraph above when it follows one `line_pitch` or one
        `paragraph_pitch` below it — the second for a body set with more leading
        than the rest of the document — lies within its horizontal span and is
        set in the font of the paragraph. The font is what keeps out the labels
        of a figure that happen to sit one pitch under the paragraph.

        A short document may have no body width to measure: a one-page
        supplementary file is a title, an author list and a stack of affiliations
        of a different width each, none of them repeated often enough for
        `_calc_paragraph_width` to cluster, which leaves the width at zero and
        every block outside it. Every prose block then seeds a paragraph
        instead — without it the page has no paragraph at all and the figure
        below them, bounded by the nearest paragraph above its caption, grows to
        the top of the page and swallows the whole title block.

        Parameters
        ----------
        page_no : int
            Page number (0-indexed).

        Returns
        -------
        tuple[Rect, ...]
            Paragraph rectangles of the page.
        """

        blocks = self._text_cache[page_no]
        paragraphs = [block for block in blocks if self._is_paragraph_block(block)]
        rects = [copy(block.rect) for block in paragraphs]
        fonts = [self._block_font(block) for block in paragraphs]
        taken = {id(block) for block in paragraphs}
        pitches = {self.line_pitch, self.paragraph_pitch}

        extended = True
        while extended:
            extended = False
            for rect, font in zip(rects, fonts):
                for block in blocks:
                    if id(block) in taken or not block.lines:
                        continue
                    gap = block.lines[0].rect.y1 - rect.y1
                    if not any(
                        abs(gap - pitch)
                        <= max(1.0, self.LINE_PITCH_TOLERANCE * pitch)
                        for pitch in pitches
                    ):
                        continue
                    overlap = min(rect.x1, block.rect.x1) - max(rect.x0, block.rect.x0)
                    if overlap < self.MIN_PARAGRAPH_OVERLAP * block.rect.width:
                        continue
                    if not self._same_font(font, self._block_font(block)):
                        continue
                    rect.include_rect(block.rect)
                    taken.add(id(block))
                    extended = True
        return tuple(rects)

    def _is_paragraph_block(self, block: TextBlockPDF) -> bool:
        """
        Internal method to tell whether a block seeds a body paragraph.

        A block seeds one when it has the body width, or, in a document with no
        body width to measure, when it reads as prose.

        Parameters
        ----------
        block : TextBlockPDF
            Block to classify.

        Returns
        -------
        bool
            Whether the block seeds a paragraph.
        """

        if self.paragraph_width.mean > 0:
            return bool(
                self.paragraph_width.min
                <= block.rect.width
                <= self.paragraph_width.max
            )
        return self._is_prose(block)

    def get_figure_rects(
        self,
        page_no: Page | int | None = None,
        clip: Rect | None = None,
        copy_rects: bool = True,
    ) -> list[Rect]:

        """Return physical crops, including panels anchored on another page.

        Parameters
        ----------
        page_no : Page | int | None
            Physical page to inspect, or None for all pages in reading order.
        clip : Rect | None
            Keep only parts contained in this rectangle on their respective pages.
        copy_rects : bool
            Return independent rectangles rather than references to cached bounds.

        Returns
        -------
        list[Rect]
            One rectangle per figure part on the selected pages.
        """
        if isinstance(page_no, Page):
            page_no = cast(int, page_no.number)
        pages = range(self.file.page_count) if page_no is None else (page_no,)
        overrides = self._part_overrides()
        return [copy(r) if copy_rects else r for n in pages
                for r in self._physical_figure_rects(n, overrides)
                if clip is None or clip.contains(r)]

    def _part_overrides(self) -> _PartOverrides:
        """Route caller-replaced part tuples, including newly added parts, once per lookup."""
        removed: set[tuple[int, int]] = set()
        replacements: dict[int, list[Rect]] = {}
        for figure, before, after in self._published_parts.values():
            for parts, original in ((figure.preceding_parts, before), (figure.following_parts, after)):
                if parts is not original:
                    removed.update((n, id(rect)) for n, rect in original)
                    for n, rect in parts:
                        replacements.setdefault(n, []).append(rect)
        return _PartOverrides(removed, replacements)

    def _physical_figure_rects(self, page_no: int, overrides: _PartOverrides) -> Iterator[Rect]:
        """Yield local crops and parts on this page without publishing unrelated figures."""
        figures = self._figures_cache.get(page_no)
        if figures is None:
            figures = self._page_figures(page_no, publish=False)
        yield from (f.rect for f in figures)
        for _, crop in self._continued_parts[page_no].values():
            if (page_no, id(crop)) not in overrides.removed:
                yield crop
        next_page = page_no + 1
        if next_page < self.file.page_count and (split := self._split_figures[next_page]):
            crop = split[1]
            if (page_no, id(crop)) not in overrides.removed:
                yield crop
        yield from overrides.replacements.get(page_no, ())

    def get_figures(
        self,
        page_no: Page | int | None = None,
        clip: Rect | None = None,
        copy_figures: bool = False,
    ) -> dict[str, FigurePDF]:
        """
        Get logical figures by primary page, with earlier and later crops in page order.

        Parameters
        ----------
        page_no : Page | int | None
            Page number (0-indexed). If None, return figures for all document
        clip : Rect | None, optional
            Rectangle to clip the figure blocks.
        copy_figures : bool, default=False
            Whether to return copies of the figures or references.

        Returns
        -------
        dict[str, FigurePDF]
            Dictionary of figures keyed by figure label.
        """

        figures = self._located_figures(page_no, clip)
        return {
            label: deepcopy(figure) if copy_figures else figure
            for label, (_, figure) in figures.items()
        }

    def _located_figures(
        self,
        page_no: Page | int | None,
        clip: Rect | None = None,
        *,
        figure_label: str | None = None,
    ) -> dict[str, tuple[int, FigurePDF]]:
        """Select figures together with their physical pages, not their caption pages.

        Parameters
        ----------
        page_no : Page | int | None
            Page to search, or None for the whole document.
        clip : Rect | None
            If given, keep only figures contained in this rectangle.
        figure_label : str | None
            If given, select this label from the search results.

        Returns
        -------
        dict[str, tuple[int, FigurePDF]]
            Physical page index and figure by label. The last duplicate wins.
        """
        def selected(n: int) -> tuple[FigurePDF, ...]:
            if figure_label is None and clip is None:
                return self._figures_cache[n]
            return self._page_figures(n, figure_label, clip=clip)

        figures = self._located_items(selected, self._figure_label_to_page_ind, page_no, None)
        return figures if figure_label is None else {figure_label: figures[figure_label]}

    def _located_items(
        self,
        get_items: Callable[[int], tuple[_Captioned, ...]],
        page_by_label: dict[str, int],
        page_no: Page | int | None,
        clip: Rect | None,
    ) -> dict[str, tuple[int, _Captioned]]:
        """Select captioned items by label in page order.

        Parameters
        ----------
        get_items : callable
            Select figure or table candidates for one physical page.
        page_by_label : dict[str, int]
            Page index to update for the selected labels.
        page_no : Page | int | None
            Page to search, or None for the whole document.
        clip : Rect | None
            If given, keep only items contained in this rectangle.

        Returns
        -------
        dict[str, tuple[int, _Captioned]]
            Physical page and item for each label; the last duplicate wins.
        """
        if isinstance(page_no, Page):
            page_no = cast(int, page_no.number)
        pages = range(self.file.page_count) if page_no is None else (page_no,)
        result: dict[str, tuple[int, _Captioned]] = {}
        for page in pages:
            for item in get_items(page):
                if clip is not None and not clip.contains(item.rect):
                    continue
                label = item.caption.label
                if label in result:
                    kind = "figure" if isinstance(item, FigurePDF) else "table"
                    warn(
                        f"Duplicate {kind} label {label} found on page {page} in {self}. Overwriting."
                    )
                page_by_label[label] = page
                result[label] = (page, item)
        return result

    def get_table_rects(
        self,
        page_no: Page | int | None = None,
        clip: Rect | None = None,
        copy_rects: bool = True,
    ) -> list[Rect]:
        """
        Get table rectangles from a specific page.

        Parameters
        ----------
        page_no : Page | int | None
            Page number (0-indexed). If None, return table rectangles for all document
        clip : Rect | None, optional
            Rectangle to clip the tables.
        copy_rects : bool, default=True
            Whether to return copies of the rectangles or references.

        Returns
        -------
        list[Rect]
            List of table rectangles.
        """

        return self._get_rects_by_type(
            rect_type="_tables", page_no=page_no, clip=clip, copy_rects=copy_rects
        )

    def get_table_caption_rects(
        self,
        page_no: Page | int | None = None,
        clip: Rect | None = None,
        copy_rects: bool = True,
    ) -> list[Rect]:
        """
        Get table caption rectangles from a specific page.

        Parameters
        ----------
        page_no : Page | int | None
            Page number (0-indexed). If None, return them for all document
        clip : Rect | None, optional
            Rectangle to clip the table captions.
        copy_rects : bool, default=True
            Whether to return copies of the rectangles or references.

        Returns
        -------
        list[Rect]
            List of table caption rectangles.
        """

        return self._get_rects_by_type(
            rect_type="_table_captions",
            page_no=page_no,
            clip=clip,
            copy_rects=copy_rects,
        )

    def get_tables(
        self,
        page_no: Page | int | None = None,
        clip: Rect | None = None,
        copy_tables: bool = False,
    ) -> dict[str, TablePDF]:
        """
        Get tables from the document.

        Parameters
        ----------
        page_no : Page | int | None
            Page number (0-indexed). If None, return tables for all document
        clip : Rect | None, optional
            Rectangle to clip the tables.
        copy_tables : bool, default=False
            Whether to return copies of the tables or references.

        Returns
        -------
        dict[str, TablePDF]
            Dictionary of tables keyed by table label.
        """

        tables = self._located_items(
            self._tables_cache.__getitem__, self._table_label_to_page_ind, page_no, clip
        )
        return {
            label: deepcopy(table) if copy_tables else table
            for label, (_, table) in tables.items()
        }

    def get_figure_drawings(
        self,
        figure_label: str | None = None,
        page_index: int | None = None,
        copy_objects: bool = False,
    ) -> list[DrawingObjectPDF]:
        """
        Get drawing objects for a specific figure.

        Parameters
        ----------
        figure_label : str | None, optional
            Label of the figure to get drawings for. If None, gets drawings for all
            figures.
        page_index : int | None, optional
            Page index to get figures from. If None, get all figures specified by figure_label.
        copy_objects : bool, default=False
            Whether to return copies of the drawing objects or references.

        Returns
        -------
        list[DrawingObjectPDF]
            List of drawing objects for the specified figure(s).
        """

        return self._get_figure_components(
            self._drawings_cache, figure_label, page_index, copy_objects
        )

    def get_figure_images(
        self,
        figure_label: str | None = None,
        page_index: int | None = None,
        copy_objects: bool = False,
    ) -> list[ImageInfoPDF]:
        """
        Get image objects for a specific figure.

        Parameters
        ----------
        figure_label : str | None, optional
            Label of the figure to get images for. If None, gets images for all figures.
        page_index : int | None, optional
            Page index to get figures from. If None, get all figures specified by figure_label.
        copy_objects : bool, default=False
            Whether to return copies of the image objects or references.

        Returns
        -------
        list[ImageInfoPDF]
            List of image objects for the specified figure(s).
        """

        return self._get_figure_components(
            self._images_cache, figure_label, page_index, copy_objects
        )

    def get_figure_texts(
        self,
        figure_label: str | None = None,
        page_index: int | None = None,
        copy_objects: bool = False,
    ) -> list[TextBlockPDF]:
        """
        Get text, associated with a specific figure.

        Parameters
        ----------
        figure_label : str | None, optional
            Label of the figure to get text for. If None, gets text for all figures.
        page_index : int | None, optional
            Page index to get figures from. If None, get all figures specified by figure_label.
        copy_objects : bool, default=False
            Whether to return copies of the text blocks or references.

        Returns
        -------
        list[TextBlockPDF]
            List of text blocks for the specified figure(s).
        """

        return self._get_figure_components(
            self._text_cache, figure_label, page_index, copy_objects
        )

    @classmethod
    def _bibliography_start(cls, text: str) -> int | None:
        """Locate a references heading or the first two entries of an unheaded list.

        Parameters
        ----------
        text : str
            Text of one page, with line breaks preserved.

        Returns
        -------
        int | None
            Offset before the cited works, or None without a reliable boundary.
        """
        heading = cls.REFERENCES_HEADING_PATTERN.search(text)
        end = heading.start() if heading else len(text)
        labels = list(cls._REFERENCE_LABEL.finditer(text, 0, end))
        for i, (first, second) in enumerate(zip(labels, labels[1:])):
            if (first[1], second[1]) != ("1", "2"):
                continue
            stop = labels[i + 2].start() if i + 2 < len(labels) else end
            entries = (text[first.end():second.start()], text[second.end():stop])
            for entry in entries:
                # Don't borrow evidence from a later paragraph or numbered item.
                paragraph = re.split(r"\n[ \t]*\n", entry, maxsplit=1)[0]
                year = cls._PUBLICATION_YEAR.search(paragraph)
                if not year or not next(iter_dois_in_text(paragraph[year.end():]), None):
                    break
            else:
                return first.start()
        return heading.start() if heading else None

    def _get_doi(self) -> str | None:
        """
        Get DOI of the article from the PDF metadata or article text.

        Sources are tried in order of decreasing reliability: the ``subject`` metadata
        key, the XMP metadata packet, then page text. Page text is scanned in page
        order and the first page yielding a DOI wins, because the article's own DOI
        appears in the front matter while the bibliography holds the DOIs of cited
        works. Scanning stops at the bibliography for the same reason.

        This method may fail if the doi is missing in metadata and text was OCRed poorly.
        This is especially true for scanned old documents.

        Returns
        -------
        str | None
            DOI string if found, otherwise None.
        """

        # Try to get DOI from PDF metadata
        metadata = cast(dict[str, str], self.file.metadata)
        if subj := metadata.get("subject"):
            doi = self.extract_doi_from_text(subj)
            if doi:
                return doi

        if xmp_doi := self._extract_doi_from_xmp():
            return xmp_doi

        for page_no in range(self.file.page_count):
            page_text = self._page(page_no).get_text()
            if not isinstance(page_text, str):
                continue
            # The bibliography lists the DOIs of cited works, never the article's own.
            refs_start = self._bibliography_start(page_text)
            if refs_start is not None:
                page_text = page_text[:refs_start]
            doi = self.extract_doi_from_text(page_text)
            if doi is not None:
                return doi
            if refs_start is not None:
                break
        warn(f"DOI not found in metadata or text of {self}.")
        return None

    def _extract_doi_from_xmp(self) -> str | None:
        """
        Get DOI from the XMP metadata packet of the PDF, if it carries one.

        Returns
        -------
        str | None
            DOI string if the packet exists and holds one, otherwise None.
        """

        match = self.XMP_DOI_PATTERN.search(self._xmp_packet())
        return strip_doi_decorations(match.group(1)) if match else None

    def _xmp_packet(self) -> str:
        """
        Internal method to get the XMP metadata packet of the PDF.

        Returns
        -------
        str
            The packet, or an empty string if the PDF has none.
        """

        try:
            return self.file.get_xml_metadata() or ""
        except Exception:  # noqa: BLE001 - pymupdf raises varied types without a packet
            return ""

    @classmethod
    def extract_doi_candidates(cls, text: str) -> list[str]:
        """
        Find DOI candidates in text, including likely line wraps.

        Drop a candidate that is a strict prefix of another: a wrapped DOI can
        leave a valid-looking but truncated prefix, even when the full DOI is
        printed elsewhere in the text.

        Parameters
        ----------
        text : str
            Text to search.

        Returns
        -------
        list[str]
            Deduplicated lowercase DOIs in order of appearance.
        """

        candidates = list(dict.fromkeys(iter_dois_in_text(text)))
        return [
            candidate
            for candidate in candidates
            if not any(
                other != candidate and other.startswith(candidate)
                for other in candidates
            )
        ]

    @classmethod
    def extract_doi_from_text(cls, text: str) -> str | None:
        """
        Find the first DOI candidate in a piece of text.

        Parameters
        ----------
        text : str
            Text to search.

        Returns
        -------
        str | None
            DOI string if found, otherwise None.
        """

        candidates = cls.extract_doi_candidates(text)
        return candidates[0] if candidates else None

    def set_doi(self, doi: str, dst: PathLike | str | None = None) -> None:
        """
        Write a DOI into the PDF metadata, where `doi` reads it from.

        The DOI goes into the `subject` key and into the XMP packet, as
        `prism:doi` and as `dc:identifier` (`doi:<doi>`). A DOI the PDF already
        carries in either is replaced; the rest of the subject and of the packet
        is kept. Page content is not touched.

        Parameters
        ----------
        doi : str
            DOI in any form `normalize_doi` accepts.
        dst : PathLike | str | None, optional
            File to save the result to. If None, the PDF is saved in place,
            incrementally when its structure allows it.

        Raises
        ------
        ValueError
            If `doi` is not a DOI, or if `dst` is None for a PDF opened from bytes.
        """

        normalized = normalize_doi(doi)
        if normalized is None:
            raise ValueError(f"Not a DOI: {doi!r}.")
        in_place = dst is None or (
            hasattr(self, "path") and Path(dst).resolve() == self.path.resolve()
        )
        if in_place and not hasattr(self, "path"):
            raise ValueError(f"{self} was opened from bytes: pass dst to save it.")

        metadata = cast(dict[str, str], self.file.metadata or {})
        subject = metadata.get("subject") or ""
        self.file.set_metadata({"subject": self._subject_with_doi(subject, normalized)})
        xmp = self._xmp_packet()
        old_doi = self._extract_doi_from_xmp()
        self.file.set_xml_metadata(self._xmp_with_doi(xmp, old_doi, normalized))

        self.__dict__.pop("doi", None)
        if not in_place:
            self.file.save(str(dst), encryption=_KEEP_ENCRYPTION)
        elif self.file.can_save_incrementally():
            self.file.saveIncr()
        else:
            # A repaired document cannot be appended to, nor rewritten over the
            # file it is read from.
            target = self.path.resolve()
            with TemporaryDirectory(dir=target.parent) as directory:
                temp = Path(directory) / "replacement.pdf"
                self.file.save(str(temp), encryption=_KEEP_ENCRYPTION)
                copymode(target, temp)
                self.file.close()
                try:
                    temp.replace(target)
                finally:
                    self.file = pymupdf.open(str(target))

    @classmethod
    def _subject_with_doi(cls, subject: str, doi: str) -> str:
        """
        Internal method to put a DOI into the `subject` metadata.

        Parameters
        ----------
        subject : str
            Current subject, possibly empty.
        doi : str
            Normalized DOI.

        Returns
        -------
        str
            The subject with every DOI in it replaced by `doi`, or with `doi`
            appended if it had none.
        """

        old_dois = cls.extract_doi_candidates(subject)
        if not old_dois:
            return f"{subject.strip()}; doi:{doi}" if subject.strip() else f"doi:{doi}"
        for old_doi in old_dois:
            subject = cls._replace_doi(subject, old_doi, doi)
        # A replacement can leave the DOI unreadable, e.g. run on into a suffix.
        if cls.extract_doi_from_text(subject) != doi:
            return f"doi:{doi}"
        return subject

    @staticmethod
    def _replace_doi(text: str, old_doi: str, doi: str) -> str:
        """
        Internal method to replace every occurrence of a DOI, in any case.

        Parameters
        ----------
        text : str
            Text to edit.
        old_doi : str
            DOI to replace.
        doi : str
            DOI to put in its place.

        Returns
        -------
        str
            Text with `old_doi` replaced.
        """

        return re.sub(re.escape(old_doi), lambda _: doi, text, flags=re.IGNORECASE)

    @classmethod
    def _xmp_with_doi(cls, xmp: str, old_doi: str | None, doi: str) -> str:
        """
        Internal method to merge a DOI into an XMP packet.

        The DOI the packet held is replaced everywhere it occurs (`rdf:about`,
        `prism:url` and the like). `prism:doi` and `dc:identifier` are set
        whether written as elements or as attributes; whichever of the two the
        packet lacks is added in an `rdf:Description` of its own.

        Parameters
        ----------
        xmp : str
            Current packet, or an empty string for a PDF with none.
        old_doi : str | None
            DOI the packet held, as `_extract_doi_from_xmp` read it.
        doi : str
            Normalized DOI.

        Returns
        -------
        str
            The packet carrying `doi`.
        """

        if "</rdf:RDF>" not in xmp:
            xmp = cls.XMP_PACKET
        elif old_doi is not None:
            xmp = cls._replace_doi(xmp, old_doi, doi)

        values = {"prism:doi": doi, "dc:identifier": f"doi:{doi}"}
        missing: dict[str, str] = {}
        for name, value in values.items():
            element = re.compile(rf"(<{name}\b[^>]*>)[^<]*(</{name}>)", re.IGNORECASE)
            attribute = re.compile(rf"(\s{name}\s*=\s*)([\"'])[^\"']*\2", re.IGNORECASE)
            xmp, elements = element.subn(lambda m: f"{m[1]}{value}{m[2]}", xmp)
            xmp, attributes = attribute.subn(
                lambda m: f"{m[1]}{m[2]}{value}{m[2]}", xmp
            )
            if elements + attributes == 0:
                missing[name] = value
        if not missing:
            return xmp

        # Every description of a packet must be about the same resource.
        about = re.search(r"rdf:about\s*=\s*\"([^\"]*)\"", xmp)
        namespaces = "".join(
            f' xmlns:{prefix}="{uri}"'
            for prefix, uri in cls.XMP_NAMESPACES.items()
            if any(name.startswith(f"{prefix}:") for name in missing)
        )
        properties = "".join(
            f"\n   <{name}>{value}</{name}>" for name, value in missing.items()
        )
        description = (
            f' <rdf:Description rdf:about="{about[1] if about else ""}"{namespaces}>'
            f"{properties}\n </rdf:Description>\n"
        )
        rdf_end = xmp.rindex("</rdf:RDF>")
        return xmp[:rdf_end] + description + xmp[rdf_end:]

    def _get_title(self) -> str | None:
        """
        Get the title of the article from the PDF metadata or its first page.

        Returns
        -------
        str | None
            Title if found, otherwise None.
        """

        metadata = cast(dict[str, str], self.file.metadata or {})
        title = self._clean_metadata_title(metadata.get("title") or "")
        if title is not None and self._is_on_first_page(title):
            return title
        return self._title_from_first_page()

    @classmethod
    def _clean_metadata_title(cls, title: str) -> str | None:
        """
        Internal method to tidy a `title` metadata value, rejecting non-titles.

        Parameters
        ----------
        title : str
            Raw metadata value.

        Returns
        -------
        str | None
            The title with entities decoded, whitespace collapsed and any
            supplementary-material heading dropped, or None if what is left is
            empty, too short or matches `TITLE_JUNK_PATTERN`.
        """

        title = cls._normalize_caption_whitespace(html.unescape(title))
        if cls.TITLE_JUNK_PATTERN.match(title):
            return None
        title = cls.SUPPLEMENT_HEADING_PATTERN.sub("", title, count=1)
        return title if cls._is_title_like(title) else None

    @classmethod
    def _is_title_like(cls, text: str) -> bool:
        """
        Internal method to tell whether text is long enough to be a title.

        Parameters
        ----------
        text : str
            Text to check.

        Returns
        -------
        bool
            Whether at least `TITLE_MIN_WORDS` of its words contain a letter.
        """

        words = [word for word in text.split() if any(ch.isalpha() for ch in word)]
        return len(words) >= cls.TITLE_MIN_WORDS

    def _is_on_first_page(self, text: str) -> bool:
        """
        Internal method to tell whether text is printed on the first page.

        Only letters and digits are compared, case-folded, so hyphenation, line
        breaks and ligatures do not matter.

        Parameters
        ----------
        text : str
            Text to look for.

        Returns
        -------
        bool
            Whether the first page contains `text`. True for a first page with no
            text layer (a scan), which cannot tell.
        """

        def letters(value: str) -> str:
            folded = unicodedata.normalize("NFKC", value).casefold()
            return "".join(ch for ch in folded if ch.isalnum())

        if self.file.page_count == 0:
            return True
        page_text = self._page(0).get_text()
        page_letters = letters(page_text) if isinstance(page_text, str) else ""
        return not page_letters or letters(text) in page_letters

    @property
    def _title_start_limit(self) -> float:
        """Lowest position at which a title or prominent SI heading may start."""
        rect = cast(Rect, self._page(0).rect)
        return rect.y0 + rect.height * self.TITLE_MAX_PAGE_FRACTION

    def _title_candidate_font(
        self, block: TextBlockPDF, line: TextLinePDF
    ) -> tuple[str, float] | None:
        """
        Internal method to test a first-page line as a possible part of a title.

        A candidate is horizontal, is set larger than the body by more than
        `FONT_SIZE_TOLERANCE`, and lies outside the header and running matter.
        Position constrains the start of the title, not its continuation lines.
        The tests that need the whole document come last.

        Parameters
        ----------
        block : TextBlockPDF
            Block of the first page holding `line`.
        line : TextLinePDF
            Line to test.

        Returns
        -------
        tuple[str, float] | None
            The line's font family and size if it is a candidate, otherwise None.
        """

        if line.rotation != 0:
            return None
        font = self._block_font(TextBlockPDF(rect=line.rect, lines=[line]))
        if font is None or font[1] <= self.body_font[1] + self.FONT_SIZE_TOLERANCE:
            return None
        header = self.header_rect
        if self._is_running_matter(block.rect) or (
            not header.is_empty and block.rect.y1 <= header.y1
        ):
            return None
        return font

    def _title_from_first_page(self) -> str | None:
        """
        Internal method to read the title off the first page.

        The title is the most prominent text in the top `TITLE_MAX_PAGE_FRACTION`
        of the page: set larger than the body, outside the header and running
        matter, at least `TITLE_MIN_WORDS` long once a supplementary-material
        heading is dropped. Of the candidates within `TITLE_SIZE_RATIO` of the
        largest, the longest wins, which passes over a journal banner set a
        little larger than the title.

        Returns
        -------
        str | None
            Title if found, otherwise None.
        """

        if self.file.page_count == 0:
            return None

        lines_by_font: dict[tuple[str, float], list[TextLinePDF]] = {}
        for block in self._text_cache[0]:
            for line in block.lines:
                font = self._title_candidate_font(block, line)
                if font is not None:
                    lines_by_font.setdefault(font, []).append(line)

        max_start = self._title_start_limit
        candidates: list[tuple[float, str]] = []
        for (_, size), lines in lines_by_font.items():
            for group in self._title_line_groups(lines, size):
                if group[0].rect.y0 > max_start:
                    continue
                text = self.SUPPLEMENT_HEADING_PATTERN.sub(
                    "", self._join_caption_lines(group, keep_hyphens=True, mark_controls=False),
                    count=1,
                )
                if self._is_title_like(text):
                    candidates.append((size, text))
        if not candidates:
            # A body-sized title may precede an enlarged SI heading, or
            # follow a body-sized heading that opens the cover. Without a
            # heading, require a byline corroborated by its affiliation marks.
            heading_top = min((
                line.rect.y0 for lines in lines_by_font.values() for line in lines
                if line.rect.y0 <= max_start
                and self.SUPPLEMENT_HEADING_PATTERN.fullmatch(line.text.strip())
            ), default=None)
            return self._bold_opening_title(heading_top)
        largest = max(size for size, _ in candidates)
        return max(
            (
                text
                for size, text in candidates
                if size >= largest * self.TITLE_SIZE_RATIO
            ),
            key=len,
        )

    @classmethod
    def _has_affiliated_byline(cls, last: TextLinePDF, following: list[TextLinePDF]) -> bool:
        """Check for marked names immediately followed by a matching affiliation.

        Parameters
        ----------
        last : TextLinePDF
            Last line of the candidate title.
        following : list[TextLinePDF]
            Remaining lines in reading order.

        Returns
        -------
        bool
            Whether at least two names have superscript markers and the next
            line starts with one of those markers in smaller type.
        """
        markers: set[str] = set()
        names = 0
        for line in following:
            if not 0 < cls._baseline(line) - cls._baseline(last) <= 3 * last.rect.height:
                break
            spans = [s for s in line.spans if s.text.strip()]
            if not spans:
                break
            if names >= 2 and spans[0].text.strip() in markers and len(spans) > 1:
                return spans[0].size + cls.FONT_SIZE_TOLERANCE < max(s.size for s in spans[1:])

            count_before = names
            for previous, span in zip(spans, spans[1:]):
                if not span.flags & pymupdf.TEXT_FONT_SUPERSCRIPT:
                    continue
                mark = span.text.strip().rstrip("*")
                if not re.fullmatch(r"(?:[a-z]|\d+)(?:\s*,\s*(?:[a-z]|\d+))*", mark):
                    continue
                # A chemical exponent or numbered footnote in prose is not a
                # marked name. Look for name words immediately before the mark.
                words = previous.text.split(",")[-1].split()
                if len(words) >= 2 and words[-1][0].isupper() and words[-2][0].isupper():
                    markers.update(part.strip() for part in mark.split(","))
                    names += 1
            if names == count_before:
                break
            last = line
        return False

    def _bold_opening_title(self, heading_top: float | None) -> str | None:
        """Read a body-sized bold cover title identified by an SI heading or byline.

        Parameters
        ----------
        heading_top : float | None
            Top of a prominent SI heading. Without one, require a body-sized
            SI heading before the title or a marked byline immediately after.

        Returns
        -------
        str | None
            Title if the page opens with a title-like run in bold, else None.
        """
        blocks = self._text_cache[0]
        # Without an SI heading or a superscript, neither fallback can match.
        # Rule that out before header_rect loads graphics from every page.
        if heading_top is None and not any(
            self.SUPPLEMENT_HEADING_PATTERN.fullmatch(line.text.strip())
            or any(span.flags & pymupdf.TEXT_FONT_SUPERSCRIPT for span in line.spans)
            for block in blocks for line in block.lines if line.rotation == 0
        ):
            return None

        header = self.header_rect
        lines = sorted((
            line for block in blocks
            if (header.is_empty or block.rect.y1 > header.y1)
            and not self._is_running_matter(block.rect)
            for line in block.lines
            if line.rotation == 0 and line.text.strip()
            and (heading_top is None or line.rect.y1 <= heading_top)
        ), key=lambda line: (line.rect.y0, line.rect.x0))
        max_gap = self.TITLE_MAX_LINE_GAP
        if not lines:
            return None
        needs_byline = heading_top is None and not self.SUPPLEMENT_HEADING_PATTERN.fullmatch(
            lines[0].text.strip()
        )
        if heading_top is None and not needs_byline:
            if len(lines) < 2:
                return None
            heading, first = lines[:2]
            heading_font = self._block_font(TextBlockPDF(rect=heading.rect, lines=[heading]))
            gap = self._line_core(first).y0 - self._line_core(heading).y1
            if (
                heading_font is None
                or abs(heading_font[1] - self.body_font[1]) > self.FONT_SIZE_TOLERANCE
                or not 0 <= gap <= max_gap * heading_font[1]
            ):
                return None
            lines = lines[1:]
            # A body-sized title on a manuscript cover may be double-spaced.
            max_gap = 2.0
        first = lines[0]
        if (first.rect.y0 > self._title_start_limit
                or self._caption_opening(first, self.CAPTION_PATTERN)
                or self.TABLE_CAPTION_PATTERN.match(first.text.strip())):
            return None

        opening: list[TextLinePDF] = []
        opening_font: tuple[str, float] | None = None
        opening_emphasis = 0
        for line in lines:
            styles: Counter[tuple[str, float, int]] = Counter()
            for span in line.spans:
                if span.text.strip() and not span.flags & pymupdf.TEXT_FONT_SUPERSCRIPT:
                    emphasis = span.flags & (pymupdf.TEXT_FONT_BOLD | pymupdf.TEXT_FONT_ITALIC)
                    style = self._font_family(span.font), round(span.size, 1), emphasis
                    styles[style] += len(span.text.strip())
            if not styles:
                break
            family, size_pt, emphasis = styles.most_common(1)[0][0]
            if (
                not emphasis & pymupdf.TEXT_FONT_BOLD
                or abs(size_pt - self.body_font[1]) > self.FONT_SIZE_TOLERANCE
            ):
                break
            if opening_font is None:
                opening_font, opening_emphasis = (family, size_pt), emphasis
            elif not self._same_font(opening_font, (family, size_pt)) or emphasis != opening_emphasis:
                break
            opening.append(line)
        if opening_font is None:
            return None
        group = self._title_line_groups(opening, opening_font[1], max_gap=max_gap)[0]
        if needs_byline and not self._has_affiliated_byline(group[-1], lines[len(group):]):
            return None
        return self._clean_metadata_title(
            self._join_caption_lines(group, keep_hyphens=True, mark_controls=False)
        )

    def _title_line_groups(
        self, lines: list[TextLinePDF], size: float, *, max_gap: float = TITLE_MAX_LINE_GAP
    ) -> list[list[TextLinePDF]]:
        """
        Internal method to group lines of one font into runs that read as one text.

        A line joins the run above it if it overlaps the run horizontally and
        either sits on the same baseline as its last line or follows it: the
        second line at most `max_gap` font sizes below, every later
        one at the pitch of the first two. That keeps an author list set in the
        title's font a little further down out of the title.

        Parameters
        ----------
        lines : list[TextLinePDF]
            Lines set in one font.
        size : float
            Size of that font.
        max_gap : float
            Largest blank gap between the first two lines, in font sizes.

        Returns
        -------
        list[list[TextLinePDF]]
            Runs of lines, each in reading order.
        """

        groups: list[list[TextLinePDF]] = []
        pitch: float | None = None
        reading_order = sorted(
            lines, key=lambda line: (round(self._baseline(line)), line.rect.x0)
        )
        for line in reading_order:
            if groups:
                group = groups[-1]
                last = group[-1]
                delta = self._baseline(line) - self._baseline(last)
                overlaps = any(
                    line.rect.x0 < other.rect.x1 and other.rect.x0 < line.rect.x1
                    for other in group
                )
                if abs(delta) <= size / 2:
                    group.append(line)
                    continue
                if pitch is None:
                    gap = line.rect.y0 - last.rect.y1
                    follows = gap <= size * max_gap
                else:
                    follows = abs(delta - pitch) <= pitch * self.LINE_PITCH_TOLERANCE
                if overlaps and follows:
                    pitch = pitch if pitch is not None else delta
                    group.append(line)
                    continue
            groups.append([line])
            pitch = None
        return groups

    def _figure_dpi(self, page_index: int, figure: FigurePDF) -> int:
        """
        Resolution to rasterize a figure at, derived from the images it holds.

        The sharpest raster image in the figure sets the rate: rendering below
        its native resolution throws away detail that is present in the PDF,
        rendering above it only enlarges pixels. The result is clamped to
        `MIN_FIGURE_DPI`..`MAX_FIGURE_DPI`; a figure drawn entirely in vectors
        and text has no raster to measure and gets `VECTOR_FIGURE_DPI`.

        Parameters
        ----------
        page_index : int
            Page containing the figure.
        figure : FigurePDF
            Selected figure on that page.

        Returns
        -------
        int
            DPI to rasterize the figure at.
        """

        raster_dpi = self._raster_dpi(
            self._components_in_figure(figure, self._images_cache[page_index])
        )
        return self.VECTOR_FIGURE_DPI if raster_dpi is None else raster_dpi

    def region_dpi(self, page_index: int, rect: Rect) -> int:
        """
        Resolution to rasterize an arbitrary region of a page at.

        The region is given as the page is displayed: in the coordinates of
        `page.rect` and `Page.get_pixmap(clip=...)`, which on a rotated page
        differ from those of the page's text, drawings and images. A region
        overlapped by any visible drawing is rendered at `VECTOR_FIGURE_DPI`,
        so a plot's axes and tick labels keep their sharpness even beside a
        coarser raster. Otherwise the images it intersects set the rate, as
        in `_figure_dpi`, and a region holding neither, such as text alone,
        gets `VECTOR_FIGURE_DPI`.

        A drawing overlaps when the two rectangles meet as closed intervals
        on both axes: a straight axis line or tick has a rectangle of zero
        width or height, which `Rect.intersects` never reports, and a long
        rule may cross the region without lying inside it.

        Parameters
        ----------
        page_index : int
            Page number (0-indexed).
        rect : Rect
            Region in the page's displayed coordinates, in points.

        Returns
        -------
        int
            DPI to rasterize the region at.
        """

        region = Rect(rect) * self._page(page_index).derotation_matrix
        region.normalize()
        if self._has_visible_drawing(page_index, region):
            return self.VECTOR_FIGURE_DPI
        raster_dpi = self._raster_dpi(
            image
            for image in self._images_cache[page_index]
            if image.rect.intersects(region)
        )
        return self.VECTOR_FIGURE_DPI if raster_dpi is None else raster_dpi

    def _has_visible_drawing(self, page_no: int, region: Rect, *, ignore_furniture: bool = False) -> bool:
        """Include visible clipped paths and zero-area axes touching an unrotated region."""
        def touches(bounds: Rect) -> bool:
            return (
                bounds.x0 <= region.x1 and bounds.x1 >= region.x0
                and bounds.y0 <= region.y1 and bounds.y1 >= region.y0
            )

        if ignore_furniture:
            return next(self._figure_drawing_rects(page_no, touches, visible_only=True), None) is not None
        return any(
            touches(drawing.visible_rect) and self._is_visible_drawing(drawing)
            for drawing in self._drawings_cache[page_no]
        )

    def _raster_dpi(self, images: Iterable[ImageInfoPDF]) -> int | None:
        """
        Resolution of the sharpest of some raster images, clamped.

        An image is measured over its whole placement box, not over the part
        its clipping path leaves visible — the pixels are spread over the box —
        so a cropped one reads at its true resolution.

        Parameters
        ----------
        images : Iterable[ImageInfoPDF]
            Images to measure.

        Returns
        -------
        int | None
            The highest native resolution, clamped to
            `MIN_FIGURE_DPI`..`MAX_FIGURE_DPI`, or None when no image has a
            measurable placement.
        """

        dpis = []
        for image in images:
            placement = Rect(0, 0, 1, 1) * image.transform
            if (
                image.width
                and image.height
                and placement.width > 0
                and placement.height > 0
            ):
                dpis.append(
                    max(
                        image.width * self.POINTS_PER_INCH / placement.width,
                        image.height * self.POINTS_PER_INCH / placement.height,
                    )
                )
        if not dpis:
            return None
        return int(
            min(self.MAX_FIGURE_DPI, max(self.MIN_FIGURE_DPI, round(max(dpis))))
        )

    def extract_figure_drawings(
        self,
        figure_label: str | None = None,
        page_index: int | None = None,
        highlight_white: bool = True,
        output_path: PathLike | str = Path("figures"),
        dpi: int | Literal["auto"] = "auto",
    ) -> list[Path]:
        """
        Extract vector graphics component of a figure as a separate image.

        Parameters
        ----------
        figure_label : str | None, optional
            Label of the figure to extract. If None, extracts all figures.
        page_index : int | None, optional
            Page index to extract figures from. If None, extracts all figures
            specified by figure_label.
        highlight_white : bool, default=True
            Whether to highlight white drawings by placing a border around them.
        output_path : PathLike | str, default=Path("figures")
            Path to save the extracted figure images.
        dpi : int | "auto", default="auto"
            DPI for the output images. `"auto"` derives it per figure from the
            native resolution of the raster images inside it, see
            `_figure_dpi`.

        Returns
        -------
        list[Path]
            Paths to the saved figure images.
        """

        paths = self._export_figure_pngs(
            "vectors", figure_label, page_index, output_path, dpi, highlight_white=highlight_white
        )
        return list(paths.values())

    def extract_figure_text(
        self,
        figure_label: str | None = None,
        page_index: int | None = None,
        output_path: PathLike | str = Path("figures"),
        dpi: int | Literal["auto"] = "auto",
    ) -> list[Path]:
        """
        Extract text component of a figure as a separate image.

        Parameters
        ----------
        figure_label : str | None, optional
            Label of the figure to extract. If None, extracts all figures.
        page_index : int | None, optional
            Page index to extract figures from. If None, extracts all figures
            specified by figure_label.
        output_path : PathLike | str, default=Path("figures")
            Path to save the extracted figure images.
        dpi : int | "auto", default="auto"
            DPI for the output images. `"auto"` derives it per figure from the
            native resolution of the raster images inside it, see
            `_figure_dpi`.

        Returns
        -------
        list[Path]
            Paths to the saved figure images.
        """

        paths = self._export_figure_pngs(
            "text", figure_label, page_index, output_path, dpi
        )
        return list(paths.values())

    def extract_figure_images(
        self,
        figure_label: str | None = None,
        page_index: int | None = None,
        output_path: PathLike | str = Path("figures"),
        dpi: int | Literal["auto"] = "auto",
    ) -> list[Path]:
        """
        Extract images component of a figure as a separate image.

        Parameters
        ----------
        figure_label : str | None, optional
            Label of the figure to extract. If None, extracts all figures.
        page_index : int | None, optional
            Page index to extract figures from. If None, extracts all figures
            specified by figure_label.
        output_path : PathLike | str, default=Path("figures")
            Path to save the extracted figure images.
        dpi : int | "auto", default="auto"
            DPI for the output images. `"auto"` derives it per figure from the
            native resolution of the raster images inside it, see
            `_figure_dpi`.

        Returns
        -------
        list[Path]
            Paths to the saved figure images.
        """

        paths = self._export_figure_pngs(
            "image", figure_label, page_index, output_path, dpi
        )
        return list(paths.values())

    def extract_figures(
        self,
        figure_label: str | None = None,
        page_index: int | None = None,
        output_path: PathLike | str = Path("figures"),
        extract_bases: bool = False,
        dpi: int | Literal["auto"] = "auto",
    ) -> dict[str, Path]:
        """
        Export one PNG per figure, stacking split figures in page order at one scale.

        A page selection refers to the primary crop, not an earlier panel page.
        Earlier parts are included even when exporting only that primary page.

        Parameters
        ----------
        figure_label : str | None, optional
            Label of the figure to extract. If None, extracts all figures.
        page_index : int | None, optional
            Page index to extract figures from. If None, extracts all figures
            specified by figure_label.
        output_path : PathLike | str, default=Path("figures")
            Path to save the extracted figure images.
        extract_bases : bool, default=False
            Whether to also extract the base components (drawings, images, text)
        dpi : int | "auto", default="auto"
            DPI for the output images. `"auto"` derives it per figure from the
            native resolution of the raster images inside it, see
            `_figure_dpi`.

        Returns
        -------
        dict[str, Path]
            Paths to the saved figure images, keyed by figure label.
        """

        return self._export_figure_pngs(
            "figure", figure_label, page_index, output_path, dpi, extract_bases=extract_bases
        )

    def _export_figure_pngs(
        self,
        layer: _FigureLayer,
        figure_label: str | None,
        page_index: int | None,
        output_path: PathLike | str,
        dpi: int | Literal["auto"],
        *,
        extract_bases: bool = False,
        highlight_white: bool = True,
    ) -> dict[str, Path]:
        """Write the requested PNGs, resolving each figure and its DPI once.

        Parameters
        ----------
        layer : _FigureLayer
            Primary output: the whole figure or one component layer.
        figure_label : str | None
            Label to export, or None for all selected figures.
        page_index : int | None
            Physical page to search, or None for the whole document.
        output_path : PathLike | str
            Destination directory, created only for a nonempty selection.
        dpi : int | Literal["auto"]
            Explicit resolution or the selected figure's native rate.
        extract_bases : bool
            Write the three component PNGs alongside the whole figure.
        highlight_white : bool
            Outline white fills in the vectors layer.

        Returns
        -------
        dict[str, Path]
            Primary PNG paths by figure label. Empty component layers are omitted.
        """
        figures = self._located_figures(page_index, figure_label=figure_label)
        if not figures:
            warn("No figures found to extract.")
            return {}

        directory = Path(output_path)
        directory.mkdir(parents=True, exist_ok=True)
        layers: tuple[_FigureLayer, ...] = (
            (layer, "vectors", "image", "text") if extract_bases else (layer,)
        )
        # Duplicate labels can put figures out of physical page order. Keep a
        # page's inline bytes only until its final selected figure is rendered.
        inline_images: dict[int, _InlinePayloads] = KeyedDict(self._inline_image_payloads)
        selected = {label: tuple(self._figure_fragments(n, f)) for label, (n, f) in figures.items()}
        last_on_page = {n: label for label, parts in selected.items() for n, _ in parts
                        } if "image" in layers else {}
        paths: dict[str, Path] = {}
        for label, fragments in selected.items():
            resolution = max(self._figure_dpi(n, f) for n, f in fragments) if dpi == "auto" else dpi
            crops = [self._render_crop(n, f) for n, f in fragments]
            stack = self._stack_layout(crops, resolution) if len(crops) > 1 else None
            for part in layers:
                if stack is None:
                    pixmap = self._figure_layer_pixmap(
                        part, crops[0], resolution, highlight_white, inline_images
                    )
                else:
                    pixmap = self._stacked_figure_layer(
                        part, crops, stack, resolution, highlight_white, inline_images
                    )
                if pixmap is None:
                    continue
                suffix = "" if part == "figure" else f"_{part}"
                path = directory / f"{self.identifier}_fig_{label}{suffix}.png"
                pixmap.save(path, output="PNG")
                del pixmap  # Do not hold this canvas while building the next layer.
                if part == layer:
                    paths[label] = path
            for n, _ in fragments:
                if last_on_page.get(n) == label:
                    inline_images.pop(n, None)
        return paths

    @staticmethod
    def _figure_fragments(page_no: int, figure: FigurePDF) -> Iterator[tuple[int, FigurePDF]]:
        """Yield each page-local crop of the selected figure, in reading order."""
        for n, rect in figure.preceding_parts:
            yield n, FigurePDF(rect, figure.caption)
        yield page_no, figure
        for n, rect in figure.following_parts:
            yield n, FigurePDF(rect, figure.caption)

    def _render_crop(self, page_no: int, figure: FigurePDF) -> _RenderCrop:
        """Resolve a fragment's physical page and displayed clip once per export."""
        page = self._page(page_no)
        return _RenderCrop(page, figure, figure.rect * page.rotation_matrix)

    def _stack_layout(self, crops: list[_RenderCrop], dpi: int) -> _StackLayout:
        """Place the displayed crops on a common pixel grid for all output layers."""
        scale = dpi / self.POINTS_PER_INCH
        matrix = pymupdf.Matrix(scale, scale)
        boxes = [((crop.clip & crop.page.rect) * matrix).irect for crop in crops]
        gap = max(1, round(self.FIGURE_PART_GAP * scale))
        width = max(box.width for box in boxes)
        height = sum(box.height for box in boxes) + gap * (len(boxes) - 1)
        origins = []
        y = 0
        for box in boxes:
            origins.append(((width - box.width) // 2, y))
            y += box.height + gap
        return _StackLayout(pymupdf.IRect(0, 0, width, height), origins)

    def _stacked_figure_layer(
        self, layer: _FigureLayer, crops: list[_RenderCrop], stack: _StackLayout, dpi: int,
        highlight_white: bool, inline_images: dict[int, _InlinePayloads],
    ) -> Pixmap | None:
        """Render one crop at a time, leaving missing components' slots blank."""
        canvas: Pixmap | None = None
        for crop, origin in zip(crops, stack.origins, strict=True):
            pixels = self._figure_layer_pixmap(layer, crop, dpi, highlight_white, inline_images)
            if pixels is None:
                continue
            if canvas is None:
                canvas = Pixmap(pymupdf.csRGB, stack.bounds, False)
                canvas.clear_with(255)
                canvas.set_dpi(dpi, dpi)
            pixels.set_origin(*origin)
            canvas.copy(pixels, pixels.irect)
            del pixels  # Release this source before rendering the next crop.
        return canvas

    def _figure_layer_pixmap(
        self, layer: _FigureLayer, crop: _RenderCrop, dpi: int,
        highlight_white: bool, inline_images: dict[int, _InlinePayloads],
    ) -> Pixmap | None:
        """Render a figure or one of its layers in the physical page's orientation.

        Parameters
        ----------
        layer : _FigureLayer
            Whole figure or the component layer to render.
        crop : _RenderCrop
            Physical page, unrotated figure geometry, and displayed clip.
        dpi : int
            Output resolution.
        highlight_white : bool
            Outline white fills on copies of the cached drawings.
        inline_images : dict[int, _InlinePayloads]
            Lazy page-to-payload lookup scoped to the current export.

        Returns
        -------
        Pixmap | None
            Cropped pixels in displayed coordinates, or None for an empty layer.
        """
        source, figure, clip = crop
        page_no = source.number
        if layer == "figure":
            return source.get_pixmap(dpi=dpi, clip=clip)

        draw: Callable[[Page], None]
        if layer == "vectors":
            drawings = self._components_in_figure(
                figure, self._drawings_cache[page_no], copy_objects=highlight_white
            )
            if not drawings:
                return None
            if highlight_white:
                for drawing in drawings:
                    if drawing.fill == (1.0, 1.0, 1.0):
                        drawing.width = 1
            draw = partial(self._make_drawings, drawings)
        elif layer == "image":
            images = self._components_in_figure(figure, self._images_cache[page_no])
            if not images:
                return None
            draw = partial(self._make_image, images, page_no, inline_images)
        else:
            texts = self._components_in_figure(figure, self._text_cache[page_no])
            if not texts:
                return None
            draw = partial(self._make_text, texts)

        # Only a nonempty layer needs a scratch page. Draw before rotating it.
        with pymupdf.open() as scratch:
            page = scratch.new_page(width=source.cropbox.width, height=source.cropbox.height)
            draw(page)
            page.set_rotation(source.rotation)
            return page.get_pixmap(dpi=dpi, clip=clip)

    def mark(
        self,
        elements: list[str] | str | None,
        page_number: int | None = None,
        output_path: PathLike | str | None = None,
        stroke_color: tuple[float, ...] = (1.0, 0.0, 0.0),
        stroke_width: float = 2.0,
    ) -> str:
        """
        Mark specified document elements on the PDF pages.

        Parameters
        ----------
        elements : list[str] | str | None
            Document elements to mark, e.g. 'figures', 'figure_captions',
            'text', 'drawings', 'images', or 'all'. If None, marks all elements.
        page_number : int | None, optional
            Page number (0-indexed) to mark. If None, marks all pages.
        output_path : PathLike | str | None, optional
            Path to save the marked PDF. If None, saves as 'marked_<original_filename>.pdf'.
        stroke_color : tuple[float, ...], default=(1.0, 0.0, 0.0)
            Color of the stroke used for marking.
        stroke_width : float, default=2.0
            Width of the stroke used for marking.

        Raises
        ------
        ValueError
            If the marked file would overwrite the source PDF.

        Returns
        -------
        str
            Path to the saved marked PDF.
        """

        requested = ["all"] if elements is None else (
            [elements] if isinstance(elements, str) else elements
        )
        allowed = {e.value for e in DocumentElementsPDF}
        elements = []
        for element in requested:
            if element in allowed:
                elements.append(element)
            else:
                warn(f"Unknown document element: '{element}'. Allowed elements are: {sorted(allowed)}.")

        if output_path is None:
            output_path = Path(f"marked_{self.identifier}").resolve()
        else:
            output_path = Path(output_path).resolve()
            output_path.mkdir(parents=True, exist_ok=True)
            file_id = self.identifier.split(".pdf")[0]
            output_path = output_path / Path(
                f"{file_id}_{'_'.join(elements)}.pdf"
            )

        if hasattr(self, "path") and output_path.exists() and output_path.samefile(self.path):
            raise ValueError("Cannot write diagnostic marks over the source PDF.")

        with self._marked_copy(output_path) as marked:
            pages = range(self.file.page_count) if page_number is None else (page_number,)
            overrides = self._part_overrides() if "all" in elements or "figures" in elements else None
            for index in pages:
                page = cast(Page, marked[index])
                page_no = page.number
                rects = []
                for element in elements:
                    if element in [DocumentElementsPDF.ALL, DocumentElementsPDF.TEXT]:
                        rects.extend(self.get_text_rects(page_no, copy_rects=False))
                    if element in [DocumentElementsPDF.ALL, DocumentElementsPDF.DRAWING]:
                        rects.extend(self.get_drawing_rects(page_no, copy_rects=False))
                    if element in [DocumentElementsPDF.ALL, DocumentElementsPDF.IMAGE]:
                        rects.extend(self.get_image_rects(page_no, copy_rects=False))
                    if element in [
                        DocumentElementsPDF.ALL,
                        DocumentElementsPDF.FIGURE_CAPTION,
                    ]:
                        rects.extend(
                            self.get_figure_caption_rects(page_no, copy_rects=False)
                        )
                    if element in [DocumentElementsPDF.ALL, DocumentElementsPDF.PARAGRAPH]:
                        rects.extend(
                            self.get_paragraph_rects(page_no, copy_rects=False)
                        )
                    if element in [DocumentElementsPDF.ALL, DocumentElementsPDF.HEADER]:
                        rects.append(self.header_rect)
                    if element in [DocumentElementsPDF.ALL, DocumentElementsPDF.FOOTER]:
                        if not self.footer_rect.is_empty:
                            rects.append(self.footer_rect)
                    if element in [DocumentElementsPDF.ALL, DocumentElementsPDF.FIGURE]:
                        assert overrides is not None
                        rects.extend(self._physical_figure_rects(page_no, overrides))
                    if element in [DocumentElementsPDF.ALL, DocumentElementsPDF.TABLE]:
                        rects.extend(
                            self.get_table_rects(page_no, copy_rects=False)
                        )
                    if element in [
                        DocumentElementsPDF.ALL,
                        DocumentElementsPDF.TABLE_CAPTION,
                    ]:
                        rects.extend(
                            self.get_table_caption_rects(page_no, copy_rects=False)
                        )

                for rect in rects:
                    shape = page.new_shape()
                    shape.draw_rect(rect)
                    shape.finish(color=stroke_color, width=stroke_width)
                    shape.commit()

        return str(output_path)

    @contextmanager
    def _marked_copy(self, destination: Path) -> Iterator[pymupdf.Document]:
        """Stage the live PDF on disk and publish the copy only after marking succeeds.

        Parameters
        ----------
        destination : Path
            Output file, on the same filesystem as the staging directory.

        Yields
        ------
        pymupdf.Document
            Isolated, file-backed snapshot to mark.
        """
        with TemporaryDirectory(dir=destination.parent) as directory:
            staged = Path(directory) / "snapshot.pdf"
            self.file.save(str(staged), encryption=_KEEP_ENCRYPTION)
            with pymupdf.open(str(staged)) as marked:
                yield marked
                if marked.is_dirty:
                    if marked.can_save_incrementally():
                        marked.saveIncr()
                    else:
                        staged = Path(directory) / "marked.pdf"
                        marked.save(str(staged), encryption=_KEEP_ENCRYPTION)
            if destination.exists():
                copymode(destination, staged)
            staged.replace(destination)

    # Private methods

    def _get_rects_by_type(
        self,
        rect_type: str,
        page_no: Page | int | None = None,
        clip: Rect | None = None,
        copy_rects: bool = True,
        *,
        caption_lines: bool = False,
    ) -> list[Rect]:

        req_blocks = getattr(self, rect_type + "_cache")

        if isinstance(page_no, Page):
            page_no = cast(int, page_no.number)

        result: list[Rect] = []
        if page_no is None:
            blocks = chain.from_iterable(
                [req_blocks[i] for i in range(self.file.page_count)]
            )
        else:
            blocks = req_blocks[page_no]
        for block in blocks:
            if caption_lines and isinstance(block, FigureCaptionPDF) and block._line_rects:
                result.extend(copy(rect) if copy_rects else rect for rect in block._line_rects
                              if clip is None or clip.contains(rect))
                continue
            rect = block.visible_rect if isinstance(block, DrawingObjectPDF) else block.rect
            if clip is None or clip.contains(rect):
                result.append(copy(rect) if copy_rects else rect)
        if rect_type in {"_figure_captions", "_table_captions"}:
            # _join_caption_pages only carries a caption to the very next page.
            openings = req_blocks.values() if page_no is None else (req_blocks.get(page_no - 1, ()),)
            for captions in openings:
                for caption in captions:
                    for continuation_page, rect in caption.continuations:
                        if page_no is not None and continuation_page != page_no:
                            continue
                        if clip is None or clip.contains(rect):
                            result.append(copy(rect) if copy_rects else rect)
        return result

    @staticmethod
    def _components_in_figure(
        figure: FigurePDF, components: Iterable[_Component], copy_objects: bool = False
    ) -> list[_Component]:
        """Return the components belonging to a figure on its physical page.

        Parameters
        ----------
        figure : FigurePDF
            Selected figure.
        components : Iterable[_Component]
            Images, drawings or text blocks from the same page.
        copy_objects : bool
            Whether to return copies rather than cached objects.

        Returns
        -------
        list[_Component]
            Matching components, including the source image of a raster caption.
        """
        return [
            deepcopy(component) if copy_objects else component
            for component in components
            if figure.rect.contains(component.rect)
            or (
                isinstance(component, ImageInfoPDF)
                and figure.caption.raster_figure_rect is not None
                and component.rect.contains(figure.rect)
                and component.rect.contains(figure.caption.rect)
            )
        ]

    def _get_figure_components(
        self,
        cache: dict[int, tuple[_Component, ...]],
        figure_label: str | None,
        page_index: int | None,
        copy_objects: bool,
    ) -> list[_Component]:
        """Collect components without resolving a selected figure's label again.

        Parameters
        ----------
        cache : dict[int, tuple[_Component, ...]]
            Page cache for the requested component type.
        figure_label : str | None
            Label to select, or None for all matching figures.
        page_index : int | None
            Page to search, or None for the whole document.
        copy_objects : bool
            Whether to return copies rather than cached objects.

        Returns
        -------
        list[_Component]
            Components of the selected figures.
        """
        figures = self._located_figures(page_index, figure_label=figure_label)
        if not figures:
            warn("No figures found to extract.")
        return [
            component
            for primary, figure in figures.values()
            for page, fragment in self._figure_fragments(primary, figure)
            for component in self._components_in_figure(fragment, cache[page], copy_objects)
        ]

    @staticmethod
    def _text_layout(page: Page) -> pymupdf.TextPage:
        """Choose a layout that avoids serializing images without losing text breaks.

        Parameters
        ----------
        page : Page
            Page to extract.

        Returns
        -------
        pymupdf.TextPage
            The image-free layout if its text blocks agree with the native layout,
            otherwise the native layout.
        """
        native = page.get_textpage(flags=pymupdf.TEXTFLAGS_DICT)
        blocks = native.extractBLOCKS()  # Image descriptions, not image bytes.
        if not any(b[6] == 1 for b in blocks):
            return native

        text_only = page.get_textpage(
            flags=pymupdf.TEXTFLAGS_DICT & ~pymupdf.TEXT_PRESERVE_IMAGES
        )
        # An intervening image can separate adjacent lines. Compare ordered
        # (bbox, text including line breaks), ignoring the block numbers that
        # count the images too. Only pay for native image payloads on mismatch.
        native_text = [b[:5] for b in blocks if b[6] == 0]
        if native_text == [b[:5] for b in text_only.extractBLOCKS()]:
            return text_only
        return native

    @staticmethod
    def _recover_text_glyphs(page: Page, blocks: list[dict]) -> bool:
        """Recover invalid characters from aligned drawn text where possible.

        Leave unrecoverable controls in place until caption assembly so that
        repeated glyphs across tile seams can still be recognized.

        Parameters
        ----------
        page : Page
            Source for a second text extraction if controls were found.
        blocks : list[dict]
            Text block dictionaries to update in place.

        Returns
        -------
        bool
            Whether any span was recovered and retained its original seam text.
        """
        def spans(blocks: list[dict]) -> Iterator[tuple[dict, dict]]:
            for block in blocks:
                for line in block["lines"]:
                    for span in line["spans"]:
                        yield line, span

        def anchor(line: dict, span: dict) -> _TextSpanAnchor:
            return (span["font"], span["size"], span["origin"], line["dir"],
                    span["color"], span.get("alpha", 255))

        damaged = [
            (anchor(line, span), span) for line, span in spans(blocks)
            if INVALID_TEXT_CONTROLS.search(span["text"])
        ]
        if not damaged:
            return False
        ignore_actual = getattr(pymupdf, "TEXT_IGNORE_ACTUALTEXT", 0)
        if not ignore_actual:
            return False

        # Malformed /ActualText can hide correctly encoded drawn glyphs.
        # Never use raw CID values as Unicode evidence for a replacement.
        flags = pymupdf.TEXTFLAGS_DICT & ~(
            pymupdf.TEXT_PRESERVE_IMAGES | pymupdf.TEXT_CID_FOR_UNKNOWN_UNICODE
        )
        drawn = page.get_textpage(flags=flags | ignore_actual).extractRAWDICT()
        alternatives: dict[_TextSpanAnchor, list[list[dict]]] = {key: [] for key, _ in damaged}
        for line, span in spans(drawn["blocks"]):
            if (key := anchor(line, span)) in alternatives:
                alternatives[key].append(span["chars"])

        proposed: list[tuple[dict, dict[int, dict]]] = []
        evidence: dict[tuple[float, float], set[str]] = {}
        for key, span in damaged:
            # Reject overprints before comparing text. Span widths themselves
            # can differ because MuPDF lays out /ActualText independently.
            if len(alternatives[key]) != 1:
                continue
            other, = alternatives[key]
            text = span["text"]
            if len(other) != len(text):
                continue
            glyphs: dict[int, dict] = {}
            for i, (original, char) in enumerate(zip(text, other)):
                glyph = char["c"]
                if original == glyph:
                    continue
                if not INVALID_TEXT_CONTROLS.fullmatch(original):
                    break
                if (len(glyph) == 1 and glyph.isprintable() and not glyph.isspace()
                        and glyph != "\ufffd" and not char.get("synthetic", False)):
                    glyphs[i] = char
            else:
                if glyphs:
                    proposed.append((span, glyphs))
                    for char in glyphs.values():
                        evidence.setdefault(char["origin"], set())

        if not evidence:
            return False
        # An overprint can start inside the damaged span, so its own span
        # anchor differs even though the candidate glyph originates there.
        for _, span in spans(drawn["blocks"]):
            for char in span["chars"]:
                if char["origin"] in evidence and not char.get("synthetic", False):
                    evidence[char["origin"]].add(char["c"])
        recovered = False
        for span, glyphs in proposed:
            original_text = span["text"]
            restored = list(original_text)
            for i, char in glyphs.items():
                if evidence[char["origin"]] == {char["c"]}:
                    restored[i] = char["c"]
            text = "".join(restored)
            if text != original_text:
                span["_original_text"] = original_text
                span["text"] = text
                recovered = True
        return recovered

    def _get_raw_text_blocks_from_page(self, page_no: int) -> tuple[TextBlockPDF, ...]:
        """
        Internal method to get all non blank text blocks from a page.

        Line numbers are still present here. Use `_get_text_blocks_from_page`
        unless line numbers are what is being looked for.

        Parameters
        ----------
        page_no : int
            Page number (0-indexed).

        Returns
        -------
        tuple[TextBlockPDF, ...]
            Non-blank text blocks on the page.
        """

        page = self._page(page_no)
        blocks = [
            block for block in self._text_layout(page).extractDICT()["blocks"]
            if block["type"] == 0
        ]
        recovered = self._recover_text_glyphs(page, blocks)
        joined = self._join_tile_fragments(tuple(
            block for block in map(TextBlockPDF.from_dict, blocks) if block.lines
        ))
        if recovered:
            for block in joined:
                for line in block.lines:
                    for span in line.spans:
                        span._original_text = None
        return tuple(
            part
            for block in joined
            for part in self._normalize_caption_block(self._join_word_lines(block))
        )

    @classmethod
    def _normalize_caption_block(cls, block: TextBlockPDF) -> tuple[TextBlockPDF, ...]:
        """
        Separate figure content grouped before a figure or table caption.

        Recognize two layouts: parenthesized panel letters beside the caption,
        outside its horizontal span; and short plot labels wholly above it,
        each less than half the opening line's width. Other leading text is
        left alone so references embedded in prose do not become captions.

        Keep all text available to downstream figure clustering. Side panel
        letters become individual blocks so they cannot bridge separate panels;
        stacked axis-title lines stay together. Further layouts can share this
        caption-opening scan and block reconstruction.

        Parameters
        ----------
        block : TextBlockPDF
            Text block that may contain figure content before a caption.

        Returns
        -------
        tuple[TextBlockPDF, ...]
            Separate figure-content and caption blocks, or the original block.
        """

        def opening(line: TextLinePDF) -> re.Match[str] | None:
            text = line.text.strip()
            return cls._caption_opening(line, cls.CAPTION_PATTERN, text) or (
                cls.TABLE_CAPTION_PATTERN.match(text)
            )

        parts: list[TextBlockPDF] = []
        for i, line in enumerate(block.lines):
            if not opening(line):
                continue
            if not i:
                break
            leading = block.lines[:i]
            caption_lines = block.lines[i:]
            caption_rect = Rect()
            for remaining in caption_lines:
                caption_rect.include_rect(remaining.rect)

            side_panels = all(
                re.fullmatch(r"\([A-Za-z]\)", previous.text.strip())
                and (
                    previous.rect.x1 <= caption_rect.x0
                    or previous.rect.x0 >= caption_rect.x1
                )
                and cls._is_beside(previous.rect, caption_rect)
                for previous in leading
            )
            labels_above = all(
                len(previous.text.strip()) <= cls.MAX_TABLE_CELL_CHARS
                and previous.rect.width < 0.5 * line.rect.width
                and previous.rect.y1 <= line.rect.y0
                for previous in leading
            )
            if side_panels or labels_above:
                groups = [[label] for label in leading] if side_panels else [leading]
                parts.extend(_caption_part(lines) for lines in groups)
                block = replace(block, rect=caption_rect, lines=caption_lines)
                break
            return (block,)
        else:
            return (block,)

        # The caption portion can itself contain several openings, whether
        # or not there were plot labels in front of it.
        candidates: set[int] = set()
        for j, later in enumerate(block.lines[1:], start=1):
            match = opening(later)
            if match and cls._caption_delimiter(match.group()):
                candidates.add(j)
        if candidates:
            starts = [0, *cls._paragraph_breaks(block, before=candidates)]
            if len(starts) > 1:
                parts.extend(
                    _caption_part(block.lines[start:end], separated=start > 0)
                    for start, end in zip(starts, [*starts[1:], len(block.lines)])
                )
                return tuple(parts)
        return (*parts, block)

    @classmethod
    def _join_word_lines(cls, block: TextBlockPDF) -> TextBlockPDF:
        """
        Internal method to put back together the lines of a block drawn word by word.

        Elsevier can draw every word on its own, behind a zero-size space, and
        extraction then makes each word a line of its own. A block of running
        text reads as a column of one-word lines — no block passes for prose,
        no paragraph is found, and an equation beside a figure is taken in as
        its labels. A line on the same row as the one before, starting exactly
        where it ends, is joined to it: a table cell or the line of the other
        column starts past a gap, and a fragment of a tiled page starts before
        it.

        Parameters
        ----------
        block : TextBlockPDF
            Block to join the lines of.

        Returns
        -------
        TextBlockPDF
            The block with its words joined into lines, or the block itself
            when none were split.
        """

        lines: list[TextLinePDF] = []
        for line in block.lines:
            if lines:
                last = lines[-1]
                if (
                    last.dir[0] > 0.99
                    and line.dir[0] > 0.99
                    and line.rect.x0 >= last.rect.x1 - 1
                    and cls._continues_line(last.rect, last.rect.x1, line.rect)
                ):
                    rect = Rect(last.rect)
                    rect.include_rect(line.rect)
                    lines[-1] = replace(last, rect=rect, spans=last.spans + line.spans)
                    continue
            lines.append(line)
        if len(lines) == len(block.lines):
            return block
        return replace(block, lines=lines)

    def _join_tile_fragments(
        self, blocks: tuple[TextBlockPDF, ...]
    ) -> tuple[TextBlockPDF, ...]:
        """
        Internal method to put back together the lines of a page drawn in tiles.

        A PDF post-processor can redraw a page as a row of narrow vertical
        strips, each clipped to its own rectangle. Every line of text is then cut
        into a fragment per strip, and each strip becomes blocks of its own: a
        caption comes out as its first few words, is narrow enough to pass for a
        side caption, and no block is wide enough for a paragraph. A glyph
        crossing a seam is drawn once in each strip, so the fragment that
        continues a line starts on the same baseline with the glyph the line
        ends in — which no untiled page does. Such a page has its fragments
        joined into whole lines, the repeated glyph dropped, and its blocks put
        in reading order, as the order of the strips is not.

        Parameters
        ----------
        blocks : tuple[TextBlockPDF, ...]
            Non-blank text blocks of a page, in the order they were drawn.

        Returns
        -------
        tuple[TextBlockPDF, ...]
            The same blocks, or on a tiled page, blocks of whole lines.
        """

        # Fragments as (block number, line number, line), bucketed by baseline.
        by_baseline: dict[int, list[tuple[int, int, TextLinePDF]]] = {}
        for block_no, block in enumerate(blocks):
            for line_no, line in enumerate(block.lines):
                if line.wmode == 0 and line.dir[0] > 0.99 and line.spans:
                    by_baseline.setdefault(round(self._baseline(line)), []).append(
                        (block_no, line_no, line)
                    )

        def neighbours(line: TextLinePDF) -> Iterable[tuple[int, int, TextLinePDF]]:
            key = round(self._baseline(line))
            for near_key in (key - 1, key, key + 1):
                yield from by_baseline.get(near_key, ())

        repeated_glyphs = sum(
            1
            for fragments in by_baseline.values()
            for block_no, _, line in fragments
            if any(
                other_no != block_no and self._repeats_last_glyph(other, line)
                for other_no, _, other in neighbours(line)
            )
        )
        if repeated_glyphs < self.TILE_MIN_REPEATED_GLYPHS:
            return blocks

        # Grow each line from its leftmost fragment, strip by strip. Every line
        # is a candidate: a superscript cut by a seam goes on above the baseline.
        joined: dict[tuple[int, int], TextLinePDF] = {}
        consumed: set[tuple[int, int]] = set()
        fragments = sorted(
            chain.from_iterable(by_baseline.values()),
            key=lambda fragment: fragment[2].rect.x0,
        )
        for block_no, line_no, line in fragments:
            continued = [
                head for head in joined if self._is_tile_seam(joined[head], line)
            ]
            if continued:
                head = min(
                    continued, key=lambda head: abs(joined[head].rect.x1 - line.rect.x0)
                )
                joined[head] = self._join_fragments(joined[head], line)
                consumed.add((block_no, line_no))
            else:
                joined[(block_no, line_no)] = line

        result: list[TextBlockPDF] = []
        for block_no, block in enumerate(blocks):
            lines = [
                joined.get((block_no, line_no), line)
                for line_no, line in enumerate(block.lines)
                if (block_no, line_no) not in consumed
            ]
            if not lines:
                continue
            rect = Rect()
            for line in lines:
                rect.include_rect(line.rect)
            result.append(TextBlockPDF(rect=rect, lines=lines))
        result.sort(key=lambda block: (block.rect.y0, block.rect.x0))
        return tuple(result)

    @staticmethod
    def _baseline(line: TextLinePDF) -> float:
        """
        Internal method to get the baseline of a line.

        It is the baseline of the line's largest span: a line or a fragment of
        one can start with a superscript, or with a symbol set in an equation
        font on a baseline of its own.

        Parameters
        ----------
        line : TextLinePDF
            Line with at least one span.

        Returns
        -------
        float
            Vertical coordinate of the baseline.
        """

        return max(line.spans, key=lambda span: span.size).origin[1]

    @classmethod
    def _is_tile_seam(cls, line: TextLinePDF, fragment: TextLinePDF) -> bool:
        """
        Internal method to decide whether a fragment can continue a line.

        The fragment sits on the line's baseline, or goes on at the height the
        line breaks off at — a superscript can be cut by a seam — and starts where
        the line ends: at most a glyph before its end, where the strips overlap,
        and not past a word space after it.

        Parameters
        ----------
        line : TextLinePDF
            Line, possibly joined from several fragments already.
        fragment : TextLinePDF
            Fragment that may continue it.

        Returns
        -------
        bool
            Whether the fragment continues the line.
        """

        return (
            min(
                abs(cls._baseline(fragment) - cls._baseline(line)),
                abs(fragment.spans[0].origin[1] - line.spans[-1].origin[1]),
            )
            <= cls.TILE_SEAM_TOLERANCE
            and line.rect.x0 < fragment.rect.x0
            and line.rect.x1 - line.rect.height
            <= fragment.rect.x0
            <= line.rect.x1
            + max(cls.TILE_SEAM_TOLERANCE, cls.TILE_MAX_WORD_SPACE * line.rect.height)
        )

    @classmethod
    def _repeats_last_glyph(cls, line: TextLinePDF, fragment: TextLinePDF) -> bool:
        """
        Internal method to decide whether a fragment redraws a line's last glyph.

        Parameters
        ----------
        line : TextLinePDF
            Line that may end in the glyph.
        fragment : TextLinePDF
            Fragment that may start with it.

        Returns
        -------
        bool
            Whether the fragment continues the line starting with its last glyph.
        """

        last = line.spans[-1]._seam_text[-1:]
        return (
            cls._is_tile_seam(line, fragment)
            and fragment.rect.x0 < line.rect.x1 - cls.TILE_SEAM_TOLERANCE
            and last != ""
            and fragment.spans[0]._seam_text[:1] == last
        )

    @classmethod
    def _join_fragments(cls, line: TextLinePDF, fragment: TextLinePDF) -> TextLinePDF:
        """
        Internal method to append a fragment of a tiled page to its line.

        The glyph the two share is kept once, and the fragment's first span is
        merged into the line's last one when set in the same font: `text`
        separates spans with a space, which would split a word at the seam; a
        seam falling between two words in a gap no strip draws a space into
        gets one of its own.
        Whether a span is a superscript is not a font property but guessed by
        MuPDF from its neighbours, and the copies on either side of a seam can
        be guessed differently.

        Parameters
        ----------
        line : TextLinePDF
            Line the fragment continues.
        fragment : TextLinePDF
            Fragment to append.

        Returns
        -------
        TextLinePDF
            The joined line.
        """

        spans = list(fragment.spans)
        joined_spans = list(line.spans)
        if cls._repeats_last_glyph(line, fragment):
            last, first = joined_spans[-1], spans[0]
            original = first._seam_text[0]
            left, right = last.text[-1], first.text[0]
            if right != original and left != right:
                # Retain a corroborated copy, but never choose between two
                # conflicting recoveries of the same decoded glyph.
                glyph = right if left == original else original
                joined_spans[-1] = replace(
                    last, text=last.text[:-1] + glyph, _original_text=last._seam_text
                )
            spans[0] = replace(
                first, text=first.text[1:],
                _original_text=first._seam_text[1:] if first._original_text is not None else None,
            )
            if not spans[0].text:
                spans.pop(0)
        if spans:
            last, first = joined_spans[-1], spans[0]
            if (
                last.font == first.font
                and last.size == first.size
                and last.flags & ~pymupdf.TEXT_FONT_SUPERSCRIPT
                == first.flags & ~pymupdf.TEXT_FONT_SUPERSCRIPT
                and last.color == first.color
                and abs(last.origin[1] - first.origin[1]) <= cls.TILE_SEAM_TOLERANCE
            ):
                span_rect = Rect(last.rect)
                span_rect.include_rect(first.rect)
                gap = fragment.rect.x0 - line.rect.x1
                separator = (
                    " "
                    if gap > cls.TILE_MIN_WORD_SPACE * first.size
                    and not last.text[-1:].isspace()
                    and not first.text[:1].isspace()
                    else ""
                )
                joined_spans[-1] = replace(
                    last, rect=span_rect, text=last.text + separator + first.text,
                    _original_text=(
                        last._seam_text + separator + first._seam_text
                        if last._original_text is not None or first._original_text is not None
                        else None
                    ),
                )
                spans.pop(0)
        rect = Rect(line.rect)
        rect.include_rect(fragment.rect)
        return replace(line, rect=rect, spans=joined_spans + spans)

    def _get_text_blocks_from_page(self, page_no: int) -> tuple[TextBlockPDF, ...]:
        """
        Internal method to get all non blank text blocks from a page,
        without manuscript line numbers or plot labels merged into captions.

        A line number is a layout artifact rather than content: it corrupts the
        text of a block it was merged into, and its rectangle is a spurious
        neighbour for every heuristic that looks for the nearest element above
        or beside something. Blocks that consist only of line numbers are
        dropped; blocks that merely contain one keep their remaining lines and
        get a rectangle recomputed from them.

        Parameters
        ----------
        page_no : int
            Page number (0-indexed).

        Returns
        -------
        tuple[TextBlockPDF, ...]
            Non-blank text blocks on the page, free of line numbers.
        """

        line_number_rects = self._line_number_rects[page_no]
        blocks = self._raw_text_cache[page_no]
        if not line_number_rects:
            return blocks

        result: list[TextBlockPDF] = []
        for block in blocks:
            kept = [
                line
                for line in block.lines
                if self._rect_key(line.rect) not in line_number_rects
            ]
            if len(kept) == len(block.lines):
                result.append(block)
                continue
            if not kept:
                continue
            rect = Rect()
            for line in kept:
                rect.include_rect(line.rect)
            result.append(replace(block, rect=rect, lines=kept))
        return tuple(result)

    @staticmethod
    def _rect_key(rect: Rect) -> tuple[float, float, float, float]:
        """
        Internal method to make a hashable key out of a rectangle.

        Parameters
        ----------
        rect : Rect
            Rectangle to convert.

        Returns
        -------
        tuple[float, float, float, float]
            Corner coordinates of the rectangle.
        """

        return (rect.x0, rect.y0, rect.x1, rect.y1)

    def _find_line_numbers(
        self,
    ) -> dict[int, frozenset[tuple[float, float, float, float]]]:
        """
        Internal method to find manuscript line numbers in the document.

        A line number belongs to a column of bare integers, narrow, aligned on
        one of its edges, whose values grow down each page. Numbering marks
        several lines of a page, which is what separates it from a page number
        in the footer; and it never restarts within a page, which is what
        separates it from a numbered list.

        Returns
        -------
        dict[int, frozenset[tuple[float, float, float, float]]]
            Coordinates of the line number rectangles, keyed by page number.
        """

        page_count = self.file.page_count
        candidates: list[tuple[int, int, TextLinePDF]] = []
        for page_no in range(page_count):
            page_width = cast(Rect, self._page(page_no).rect).width
            max_width = page_width * self.LINE_NUMBER_MAX_WIDTH
            for block in self._raw_text_cache[page_no]:
                for line in block.lines:
                    text = line.text.strip()
                    if (
                        self.LINE_NUMBER_PATTERN.fullmatch(text)
                        and line.rect.width < max_width
                    ):
                        candidates.append((page_no, int(text), line))

        found: dict[int, set[tuple[float, float, float, float]]] = {
            page_no: set() for page_no in range(page_count)
        }
        # Line numbers can be aligned on either edge: a column of right-aligned
        # numbers shares x1, a column of left-aligned ones shares x0.
        for align_right in (False, True):
            for column in self._group_aligned_lines(candidates, align_right):
                if not self._is_line_number_column(column, page_count):
                    continue
                for page_no, _, line in column:
                    found[page_no].add(self._rect_key(line.rect))
        return {page_no: frozenset(rects) for page_no, rects in found.items()}

    def _line_number_gutter(self, page_no: int) -> tuple[float, float]:
        """
        Internal method to get the horizontal search bounds of a page.

        A line number column occupies a strip of the margin that no figure can
        reach — printed content there would collide with the numbers. Excluding
        that strip keeps it out of a figure rectangle that could not be narrowed
        down to its contents, and so out of the image `extract_figures` renders
        from that rectangle.

        Parameters
        ----------
        page_no : int
            Page number (0-indexed).

        Returns
        -------
        tuple[float, float]
            Left and right bounds of the searchable area of the page.
        """

        page_rect = cast(Rect, self._page(page_no).rect)
        left_bound = page_rect.x0
        right_bound = page_rect.x1

        line_number_rects = self._line_number_rects[page_no]
        if not line_number_rects:
            return left_bound, right_bound

        middle = (page_rect.x0 + page_rect.x1) / 2
        left_column = [rect for rect in line_number_rects if rect[2] <= middle]
        right_column = [rect for rect in line_number_rects if rect[0] > middle]
        if left_column:
            left_bound = max(rect[2] for rect in left_column) + self.MARGIN
        if right_column:
            right_bound = min(rect[0] for rect in right_column) - self.MARGIN
        return left_bound, right_bound

    @classmethod
    def _group_aligned_lines(
        cls,
        candidates: list[tuple[int, int, TextLinePDF]],
        align_right: bool,
    ) -> list[list[tuple[int, int, TextLinePDF]]]:
        """
        Internal method to group candidate lines sharing an aligned edge.

        Parameters
        ----------
        candidates : list[tuple[int, int, TextLinePDF]]
            Candidate lines as (page number, value, line).
        align_right : bool
            Whether to group by the right edge of the line instead of the left.

        Returns
        -------
        list[list[tuple[int, int, TextLinePDF]]]
            Candidates grouped into columns.
        """

        if not candidates:
            return []

        def edge(candidate: tuple[int, int, TextLinePDF]) -> float:
            rect = candidate[2].rect
            return rect.x1 if align_right else rect.x0

        ordered = sorted(candidates, key=edge)
        columns: list[list[tuple[int, int, TextLinePDF]]] = []
        column = [ordered[0]]
        for candidate in ordered[1:]:
            if edge(candidate) - edge(column[-1]) <= cls.LINE_NUMBER_ALIGN_TOLERANCE:
                column.append(candidate)
            else:
                columns.append(column)
                column = [candidate]
        columns.append(column)
        return columns

    @classmethod
    def _is_line_number_column(
        cls,
        column: list[tuple[int, int, TextLinePDF]],
        page_count: int,
    ) -> bool:
        """
        Internal method to decide whether a column of numbers is line numbering.

        Parameters
        ----------
        column : list[tuple[int, int, TextLinePDF]]
            Candidates of one column, as (page number, value, line).
        page_count : int
            Number of pages in the document.

        Returns
        -------
        bool
            Whether the column is a line number column.
        """

        if len(column) < cls.LINE_NUMBER_MIN_COUNT:
            return False

        numbers_per_page: dict[int, int] = {}
        for page_no in {page for page, _, _ in column}:
            values = [
                value
                for page, value, _ in sorted(column, key=lambda item: item[2].rect.y0)
                if page == page_no
            ]
            # A numbered list restarts its count, line numbering never does.
            if any(
                later <= earlier for earlier, later in zip(values, values[1:])
            ):
                return False
            numbers_per_page[page_no] = len(values)

        multiline_pages = sum(1 for count in numbers_per_page.values() if count >= 2)
        return multiline_pages >= max(
            2, page_count * cls.LINE_NUMBER_MULTILINE_PAGE_FRACTION
        )

    def _get_drawing_objs_from_page(self, page_no: int) -> tuple[DrawingObjectPDF, ...]:
        """
        Internal method to get drawing objects bounded by their active clips.

        A plotted curve may extend far outside the axes it is clipped to.
        Ordinary `get_drawings` reports the whole path, so its bounds can
        bridge separate figures. Extended extraction supplies clip scopes;
        a clip applies only to subsequent records at deeper levels.

        Parameters
        ----------
        page_no : int
            Page number (0-indexed).

        Returns
        -------
        tuple[DrawingObjectPDF, ...]
            Drawing objects on the page.
        """

        page = self._page(page_no)
        drawings: list[DrawingObjectPDF] = []
        clips: list[tuple[int, Rect]] = []
        for dr in page.get_drawings(extended=True):
            level = cast(int, dr["level"])
            while clips and clips[-1][0] >= level:
                clips.pop()
            if dr["type"] == "clip":
                clip = copy(cast(Rect, dr["scissor"]))
                if clips:
                    clip &= clips[-1][1]
                clips.append((level, clip))
                continue
            if dr["type"] == "group":
                continue
            if clips:
                clip = clips[-1][1]
                if clip.is_empty:
                    continue
                rect = cast(Rect, dr["rect"])
                # Rect.intersect leaves zero-area paths unchanged. Clip them
                # too, but keep valid bounds for axes and tick marks.
                bounds = Rect(
                    max(rect.x0, clip.x0), max(rect.y0, clip.y0),
                    min(rect.x1, clip.x1), min(rect.y1, clip.y1),
                )
                if not bounds.is_valid:
                    continue
                if bounds != rect:
                    # Keep the original geometry for component extraction,
                    # which replays the paths without their clipping scopes.
                    dr["clipped_rect"] = bounds
            drawings.append(
                DrawingObjectPDF(**{k: v for k, v in dr.items() if v is not None})
            )
        return tuple(drawings)

    def _get_image_info_from_page(self, page_no: int) -> tuple[ImageInfoPDF, ...]:
        """
        Internal method to get all image info from a page.

        An image is measured by the part of it left visible by the clipping path
        it is drawn through, not by its whole placement box: a word processor
        can place a panel letter as a page-sized picture clipped down to the
        letter, and its placement box then reaches past the caption and keeps
        the letter out of every figure.

        Parameters
        ----------
        page_no : int
            Page number (0-indexed).

        Returns
        -------
        tuple[ImageInfoPDF, ...]
            Image info for images on the page, excluding oversized ones (see
            `MAX_IMAGE_AREA`).
        """

        page = self._page(page_no)
        page_area = abs(page.rect)
        # What `Page.get_image_info(hashes=True, xrefs=True)` does, with clipping.
        textpage = page.get_textpage(flags=self._IMAGE_INFO_FLAGS)
        infos = cast(list[dict], textpage.extractIMGINFO(hashes=True))
        xrefs = {
            Pixmap(self.file, item[0]).digest: item[0]
            for item in self.file.get_page_images(page_no)
        }
        for info in infos:
            info["xref"] = xrefs.get(info["digest"], 0)
            # A clip trimming no more than a margin off a side of the image — a
            # frame, the page edge — says nothing about where it is; that side
            # keeps its placement.
            placement = Rect(0, 0, 1, 1) * pymupdf.Matrix(info["transform"])
            info["bbox"] = tuple(
                shown if abs(shown - placed) > self.MARGIN else placed
                for placed, shown in zip(tuple(placement), info["bbox"])
            )
        all_images = tuple([ImageInfoPDF.from_dict(info) for info in infos])
        page_size_images = tuple(
            image.rect for image in all_images
            if abs(image.rect) >= page_area * self.MAX_IMAGE_AREA
        )
        if page_size_images:
            self._oversized_image_bounds[page_no] = page_size_images
            warn("Too large images detected. Figure extraction unreliable")
        return tuple(
            image
            for image in all_images
            if abs(image.rect) < page_area * self.MAX_IMAGE_AREA
        )

    @staticmethod
    def _make_drawings(
        drawings: Iterable[DrawingObjectPDF], page: Page
    ) -> None:
        """
        Internal method to render drawing objects.

        Parameters
        ----------
        drawings : Iterable[DrawingObjectPDF]
            Drawing objects to render.
        page : Page
            Scratch page to render drawings on.

        Raises
        ------
        ValueError
            If a drawing contains an unknown drawing item type.
        """

        shape = page.new_shape()
        for drawing in drawings:
            for item in drawing.items:
                if item[0] == "l":  # line
                    shape.draw_line(item[1], item[2])
                elif item[0] == "re":  # rectangle
                    shape.draw_rect(item[1])
                elif item[0] == "c":  # curve
                    shape.draw_bezier(item[1], item[2], item[3], item[4])
                elif item[0] == "qu":  # quad
                    shape.draw_quad(item[1])
                else:
                    raise ValueError(f"Unknown drawing item type: {item[0]}")
            shape.finish(**drawing.finishing_opts())
        shape.commit()

    @staticmethod
    def _make_text(
        text_blocks: Iterable[TextBlockPDF], page: Page
    ) -> None:
        """
        Internal method to render text objects.

        Parameters
        ----------
        text_blocks : Iterable[TextBlockPDF]
            Text blocks to render.
        page : Page
            Scratch page to render text on.
        """

        shape = page.new_shape()
        for block in text_blocks:
            for text_span in block.insert_text_dicts():
                shape.insert_text(**text_span)
        shape.commit()

    def _inline_image_payloads(self, page_no: int) -> _InlinePayloads:
        """Read image bytes only on a page where a selected image lacks an xref.

        Parameters
        ----------
        page_no : int
            Physical page containing inline images.

        Returns
        -------
        _InlinePayloads
            Image and optional mask bytes keyed by extractIMGINFO block number.
        """
        numbers = {im.number for im in self._images_cache[page_no] if not im.xref}
        blocks = self._page(page_no).get_text("dict", flags=self._IMAGE_INFO_FLAGS)["blocks"]
        return {
            b["number"]: (b["image"], b.get("mask"))
            for b in blocks if b["type"] == 1 and b["number"] in numbers
        }

    def _make_image(
        self, images: Iterable[ImageInfoPDF], page_no: int,
        inline_images: dict[int, _InlinePayloads], page: Page,
    ) -> None:
        """Replay image placements, including inline images with no PDF xref.

        Parameters
        ----------
        images : Iterable[ImageInfoPDF]
            Selected images from the source page.
        page_no : int
            Source page owning the image blocks.
        inline_images : dict[int, _InlinePayloads]
            Lazy inline payloads shared by figures on this page.
        page : Page
            Unrotated scratch page to draw on.
        """
        for image in images:
            if image.xref:
                page.insert_image(image.rect, pixmap=Pixmap(self.file, image.xref))
                continue
            data, mask = inline_images[page_no][image.number]
            page.insert_image(image.rect, stream=data, mask=mask)

    def _calc_paragraph_width(self, eps: float = 4.0) -> Size:
        """
        Internal method to calculate paragraph width. Mutates self.

        To calculate width all text paragraphs are clustered based on their width.
        DBSCAN is used for clustering.

        Only running text takes part. The rows of a table cluster at a width of
        their own, and a tall table can carry more total height than the body
        text it is printed among, which would leave no block on any page matching
        the "paragraph" width. Selecting on prose keeps them out without needing
        the tables to have been found first — which would be circular, since
        finding them uses this width.

        Only horizontal text takes part — within a few degrees, as a scanned
        page is often slightly skewed. A publisher's download stamp printed
        up the page margin ("Downloaded from pubs.acs.org/...") is a block of
        the same few points' width on every page; on a short document it
        outweighs the body text and becomes the "paragraph" width.

        Parameters
        ----------
        eps : float
            The maximum distance between two samples for one to be considered as
            in the neighborhood of the other.

        Returns
        -------
        Size
            Mean, min, max width of the paragraph-width cluster. All zero when
            the document has no running text, or too little of it for any width
            to repeat — `_get_paragraphs_from_page` then falls back to prose.
        """

        rects: list[Rect] = [
            block.rect
            for page_no in range(self.file.page_count)
            for block in self._text_cache[page_no]
            if self._is_prose(block)
            and all(line.dir[0] > 0.99 for line in block.lines)
        ]
        if not rects:
            logger.debug(
                f"No running text found in {self}."
                + " Paragraphs fall back to prose, of which there is none."
            )
            return Size(mean=0.0, min=0.0, max=0.0)

        text_blocks = pd.DataFrame(
            [[rect.x0, rect.y0, rect.x1, rect.y1] for rect in rects],
            columns=["x0", "y0", "x1", "y1"],
        )
        text_blocks["width"] = text_blocks["x1"] - text_blocks["x0"]
        text_blocks["height"] = text_blocks["y1"] - text_blocks["y0"]

        clustering = DBSCAN(eps=eps)
        text_blocks["groups"] = clustering.fit_predict(text_blocks[["width"]])

        valid_blocks = text_blocks[text_blocks["groups"] != -1]
        if valid_blocks.empty:
            logger.debug(
                f"No block width repeats often enough to cluster in {self}."
                + " Paragraphs fall back to prose."
            )
            return Size(mean=0.0, min=0.0, max=0.0)

        clusters = valid_blocks.pivot_table(
            index="groups",
            aggfunc={"width": ["mean", "min", "max", "count"], "height": "sum"},  # type: ignore
        ).sort_values(by=("height", "sum"), ascending=False)

        largest_cluster = clusters.iloc[0]
        width_mean = largest_cluster[("width", "mean")]
        width_min = largest_cluster[("width", "min")]
        width_max = largest_cluster[("width", "max")]
        return Size(mean=width_mean, min=width_min, max=width_max)

    @classmethod
    def _caption_opening(
        cls, line: TextLinePDF, pattern: re.Pattern[str], text: str | None = None
    ) -> re.Match[str] | None:
        """
        Match an opening, admitting panel labels only when set apart in bold.

        A bare `Figure 2a shows ...` can be a paragraph referring to a panel.
        A bold `Fig. 2a` followed by regular text is a separately set caption.

        Parameters
        ----------
        line : TextLinePDF
            Opening line carrying the font information.
        pattern : re.Pattern[str]
            Ordinary figure or table caption pattern.
        text : str | None, default=None
            Text to match, when matching the entire block rather than the line.

        Returns
        -------
        re.Match[str] | None
            The matched opening, if any.
        """

        if text is None:
            text = line.text.strip()
        match = pattern.match(text)
        if match is not None or pattern is not cls.CAPTION_PATTERN:
            return match
        panel = cls._PANEL_CAPTION_PATTERN.match(text)
        if panel is not None:
            bold: list[str] = []
            for span in line.spans:
                if not span.text.strip():
                    continue
                if not span.flags & pymupdf.TEXT_FONT_BOLD:
                    return panel if cls._PANEL_CAPTION_PATTERN.fullmatch(" ".join(bold)) else None
                bold.append(span.text)
        return None

    @staticmethod
    def _caption_label(match: re.Match[str]) -> str:
        """
        Build a canonical label from a caption opening.

        Each numeric component loses its leading zeros, and an explicit letter
        prefix is uppercased and preserved. Without one, a supplementary word
        or trailing `S` supplies the prefix `S`: `Supplementary Fig. S1` and
        `Figure 1S` both become `S1`. Appendix labels such as `A2.1` stay distinct
        from `A2.2`, `B2.1` and ordinary figure `2.1`.

        Parameters
        ----------
        match : re.Match[str]
            A figure, panel or table caption opening.

        Returns
        -------
        str
            Caption label, e.g. `1`, `S1`, `A2.1` or `1a`.
        """

        groups = match.groupdict()
        prefix = (match.group("prefix") or "").upper()
        if not prefix and (match.group("supp") or groups.get("suffix")):
            prefix = "S"
        number = ".".join(str(int(part)) for part in match.group("number").split("."))
        panel = (groups.get("panel") or "").lower()
        return f"{prefix}{number}{panel}"

    @staticmethod
    def _normalize_caption_whitespace(text: str) -> str:
        """
        Collapse whitespace runs and fix spacing around punctuation.

        Depending on the installed pymupdf version, a text line can be split
        into many single-word spans plus dedicated whitespace-only spans
        instead of fewer, coarser spans with whitespace embedded in their
        text. A naive per-span join then inserts extra spaces at those
        boundaries, producing double/triple spaces and stray spaces before
        punctuation or after an opening parenthesis. This is used only when
        assembling figure caption text.

        Parameters
        ----------
        text : str
            Text to normalize.

        Returns
        -------
        str
            Normalized text.
        """

        # Collapse any run of whitespace (space, tab, thin space, nbsp, ...) to one space.
        text = re.sub(r"\s+", " ", text)
        # Drop the space before a closing punctuation mark, e.g. "word ." -> "word.".
        text = re.sub(r"\s+([.,;:!?)])", r"\1", text)
        # Drop the space right after an opening parenthesis, e.g. "( word" -> "(word".
        text = re.sub(r"([(])\s+", r"\1", text)
        return text.strip()

    @classmethod
    def _caption_line_text(cls, line: TextLinePDF, *, mark_controls: bool = False) -> str:
        """
        Assemble a single line's text from its spans for figure captions.

        A soft hyphen (U+00AD) marks an optional break point and is never
        real content. One in the middle of the line never took effect and
        is dropped outright; one at the very end reflects an actual
        line-wrap and is kept as a single trailing marker for
        `_join_caption_lines` to resolve, the same way a plain "-" is.

        Parameters
        ----------
        line : TextLinePDF
            Line to assemble text from.
        mark_controls : bool, optional
            Mark unrecoverable glyphs before normalizing layout whitespace.

        Returns
        -------
        str
            Normalized line text (see `_normalize_caption_whitespace`).
        """

        pieces: list[str] = []
        for i, span in enumerate(line.spans):
            if i:
                prev = line.spans[i - 1]
                # A font change between two prose runs can fall inside a
                # word. Don't infer word spacing around isolated math glyphs.
                if not (prev.text[-1:].islower() and span.text[:1].islower()
                        and prev.font != span.font and prev.size == span.size
                        and prev.origin[1] == span.origin[1]
                        and abs(prev.rect.x1 - span.rect.x0) <= 0.25
                        and " " in prev.text.strip() and " " in span.text.strip()):
                    pieces.append(" ")
            pieces.append(span.text)
        raw = "".join(pieces)
        if mark_controls:
            raw = INVALID_TEXT_CONTROLS.sub(UNKNOWN_GLYPH, raw)
        text = cls._normalize_caption_whitespace(raw)
        ends_with_soft_hyphen = text.endswith("\xad")
        text = text.replace("\xad", "").rstrip()
        if ends_with_soft_hyphen:
            text += "\xad"
        return text

    @cached_property
    def _compound_hyphen_pairs(self) -> frozenset[tuple[str, str]]:
        """
        Word pairs confirmed to be genuine hyphenated compounds.

        Built by scanning every line of the document for hyphen-joined word
        chains (e.g. "Si-NPs") that occur away from the end of a physical
        PDF line. If a pair only ever appears where its hyphen coincides
        with a line end, it is more likely a line-wrap artifact than a real
        compound, so it is excluded here; `_join_caption_lines` then merges
        it (dropping the hyphen) instead of keeping it when assembling
        figure captions.

        Returns
        -------
        frozenset[tuple[str, str]]
            Lowercased (word1, word2) pairs confirmed to appear hyphenated
            somewhere other than a line-wrap point.
        """

        # Matches a hyphen-joined chain of word characters, e.g. "Si-NPs" or
        # "DARPin_9-29-tagRFP" (each dash-separated segment on its own).
        token_pattern = re.compile(r"[^\W_]+(?:-[^\W_]+)*")
        pairs: set[tuple[str, str]] = set()
        for page_no in range(self.file.page_count):
            for block in self._text_cache[page_no]:
                for line in block.lines:
                    text = self._caption_line_text(line)
                    stripped = text.rstrip()
                    for tok_match in token_pattern.finditer(text):
                        token = tok_match.group(0)
                        if "-" not in token:
                            continue
                        is_line_final_token = (
                            tok_match.end() == len(stripped) and stripped.endswith("-")
                        )
                        parts = token.split("-")
                        for i in range(len(parts) - 1):
                            is_last_pair = i == len(parts) - 2
                            if is_last_pair and is_line_final_token:
                                continue
                            pairs.add((parts[i].lower(), parts[i + 1].lower()))
        return frozenset(pairs)

    def _join_caption_lines(
        self, lines: Iterable[TextLinePDF], keep_hyphens: bool = False, *, mark_controls: bool = True
    ) -> str:
        """
        Join a figure caption's lines into clean text.

        Mirrors the usual per-line join, but additionally collapses
        whitespace artifacts introduced by span-splitting (see
        `_caption_line_text`) and resolves hyphens at line-wrap boundaries.
        A soft hyphen (U+00AD) is always dropped, since it never carries
        content. A plain "-" is resolved using `_compound_hyphen_pairs`:
        dropped when it looks like a wrapped word (e.g. "nanopar-" /
        "ticles" -> "nanoparticles") and kept when the pair is a confirmed
        compound elsewhere in the document (e.g. "Si-" / "NPs" -> "Si-NPs").

        Parameters
        ----------
        lines : Iterable[TextLinePDF]
            Lines to join, in reading order.
        keep_hyphens : bool, optional
            Keep every plain "-" at a line end, for text that is not hyphenated
            to wrap, such as a title set ragged.
        mark_controls : bool, optional
            Mark unrecoverable glyphs in captions, not page-derived titles.

        Returns
        -------
        str
            Assembled caption text.
        """

        # Matches the last run of word characters in a string, e.g. the "NPs"
        # in "...Si-NPs" -- used to get the word right before a line-final hyphen.
        word_end_pattern = re.compile(r"[^\W_]+$")
        # Matches the first run of word characters in a string, e.g. the
        # "ticles" in "ticles from..." -- the word right after the line break.
        word_start_pattern = re.compile(r"[^\W_]+")
        compound_pairs = self._compound_hyphen_pairs

        result = ""
        for line in lines:
            text = self._caption_line_text(line, mark_controls=mark_controls)
            if not text:
                continue
            if not result:
                result = text
                continue
            # A line-leading replacement is not proof of a word split.
            separator = " " if mark_controls and text.startswith("\ufffd") else ""
            if result.endswith("\xad"):
                result = result[:-1] + separator + text
            elif result.endswith("-"):
                w1_match = word_end_pattern.search(result[:-1])
                w2_match = word_start_pattern.match(text)
                # A dash separated from the preceding span (e.g. a subscript
                # in a panel range) isn't splitting a word at the line break.
                keep_hyphen = keep_hyphens or result.endswith(" -") or (
                    w1_match is not None
                    and w2_match is not None
                    and (w1_match.group(0).lower(), w2_match.group(0).lower())
                    in compound_pairs
                )
                if not keep_hyphen:
                    result = result[:-1]
                result += separator + text
            else:
                result += " " + text
        return result

    def _find_figure_captions(self) -> dict[int, tuple[FigureCaptionPDF, ...]]:
        """Find native captions and recover captions baked into figure images.

        Returns
        -------
        dict[int, tuple[FigureCaptionPDF, ...]]
            Captions keyed by the page where they are printed.
        """

        captions = self._find_captions(self.CAPTION_PATTERN)
        executable = which("tesseract")
        if executable is None:
            return captions

        # A punctuated or typographically distinct opening is good native
        # evidence. A bare 'Fig. 1 shows ...' in the body font is not: keep it
        # unless a caption actually printed in a figure carries the same label.
        def clear_opening(caption: FigureCaptionPDF) -> bool:
            _, flags, name, size = caption.font_props
            return (
                self._caption_delimiter(caption.matched_pattern)
                or bool(flags & pymupdf.TEXT_FONT_BOLD)
                or not self._same_font((self._font_family(name), size), self.body_font)
            )

        clear = {
            page_no: tuple(caption for caption in page_captions if clear_opening(caption))
            for page_no, page_captions in captions.items()
        }
        # A marker identifies a local crop, not the full legend: the latter
        # may still need to be read from pixels on another page.
        clear_labels = {
            caption.label for page_captions in clear.values() for caption in page_captions
            if not self._is_continuation_marker(caption)
        }
        raster_labels: set[str] = set()
        recovered: dict[int, list[FigureCaptionPDF]] = {}
        images = (
            (page_no, info.rect, key)
            for page_no in range(self.file.page_count)
            for info, key in self._keyed_images(page_no)
        )
        for page_no, image, key in images:
            if (
                min(image.width, image.height) < self.MIN_FIGURE_SIDE
                or any(
                    self._gap_between(image, caption.rect) <= self.FIGURE_LABEL_GAP
                    for caption in clear[page_no]
                )
                or image.intersects(self.header_rect)
                or image.intersects(self.footer_rect)
                or self._is_graphic_furniture(key)
            ):
                continue
            try:
                raster = read_raster_caption(
                    self._page(page_no), image, executable,
                    lambda text: self._raster_caption_opening(text) is not None,
                )
            except subprocess.TimeoutExpired:
                logger.debug(f"Raster caption OCR timed out on page {page_no + 1}")
                continue
            except (OSError, subprocess.CalledProcessError) as exc:
                logger.debug(f"Raster caption OCR unavailable: {exc}")
                break  # Merge captions recovered before the OCR engine failed.
            if raster is None or any(
                block.rect.intersects(raster.rect)
                and INVALID_TEXT_CONTROLS.sub("", block.text).strip()
                for block in self._text_cache[page_no]
            ):
                continue
            match = self._raster_caption_opening(raster.text)
            if match is None:
                continue
            label = self._caption_label(match)
            text = self._normalize_caption_whitespace(
                INVALID_TEXT_CONTROLS.sub(UNKNOWN_GLYPH, raster.text[match.end():])
            )
            if label in clear_labels or label in raster_labels or not text:
                continue
            raster_labels.add(label)
            recovered.setdefault(page_no, []).append(
                FigureCaptionPDF(
                    matched_pattern=_DAMAGED_CAPTION_SEPARATOR.sub(" ", match.group()),
                    label=label, text=text,
                    font_props=(0, 0, "", 0.0), lines_no=raster.lines_no,
                    rect=raster.rect, raster_figure_rect=raster.figure_rect,
                )
            )
        if not recovered:
            return captions
        for page_no, page_captions in captions.items():
            native = tuple(caption for caption in page_captions
                           if caption.label not in raster_labels or self._is_continuation_marker(caption))
            raster_captions = recovered.get(page_no)
            captions[page_no] = (
                tuple(sorted(
                    (*native, *raster_captions), key=lambda c: (c.rect.y0, c.rect.x0)
                ))
                if raster_captions else native
            )
        return captions

    @staticmethod
    def _caption_delimiter(opening: str) -> bool:
        """Tell a punctuated label apart from a reference opening a sentence."""
        return opening.rstrip().endswith((".", ":", "–", "—"))

    @classmethod
    def _raster_caption_opening(cls, text: str) -> re.Match[str] | None:
        """Require a label delimiter when no usable font properties are present."""
        match = cls.CAPTION_PATTERN.match(text) or cls._PANEL_CAPTION_PATTERN.match(text)
        if match is not None and cls._caption_delimiter(match.group()):
            return match
        return None

    @classmethod
    def _cut_at_table_row(cls, block: TextBlockPDF) -> tuple[TextBlockPDF, bool]:
        """
        Internal method to end a caption block before a row of table cells.

        A word processor can put a table caption and the header row and first
        column of its table in one block. Below its opening line a caption never
        has two lines side by side on one baseline more than `MIN_CELL_GAP` line
        heights apart — the tail of a line split off at a superscript abuts it,
        the words of a justified line split into lines of their own are a space
        apart — so the first such row is where the caption ends. The opening
        line is left alone: a label is often set apart from the caption text.
        Left in, the cells pass for caption text and the table body, which must
        start beneath its caption, is never found.

        Parameters
        ----------
        block : TextBlockPDF
            Block opening with a caption.

        Returns
        -------
        tuple[TextBlockPDF, bool]
            The block cut before the first row of cells, and whether it was cut.
        """

        def same_baseline(a: TextLinePDF, b: TextLinePDF) -> bool:
            overlap = min(a.rect.y1, b.rect.y1) - max(a.rect.y0, b.rect.y0)
            return overlap > 0.5 * min(a.rect.height, b.rect.height)

        def in_cells(line: TextLinePDF) -> bool:
            # Gaps are measured between neighbours: the first and last words
            # of a justified line split word by word are far apart too.
            row = sorted(
                (other for other in lines[1:] if same_baseline(line, other)),
                # At a shared left edge, measure from the full-height text.
                key=lambda other: (other.rect.x0, -other.rect.height),
            )
            if not row:
                return False
            edge = row[0].rect
            for other in row[1:]:
                rect = other.rect
                if rect.x0 - edge.x1 > cls.MIN_CELL_GAP * min(edge.height, rect.height):
                    return True
                # A subscript nested inside a wider fragment doesn't move
                # the occupied right edge of the row back to its own end.
                if rect.x1 > edge.x1 or (rect.x1 == edge.x1 and rect.height > edge.height):
                    edge = rect
            return False

        lines = block.lines
        for k in range(1, len(lines)):
            if in_cells(lines[k]):
                return _caption_part(lines[:k]), True
        return block, False

    @staticmethod
    def _printed_line_rect(line: TextLinePDF) -> Rect:
        """Bound the non-blank spans; synthesized gutter spaces can be very tall."""
        bounds = Rect()
        for span in line.spans:
            if span.text.strip():
                bounds.include_rect(span.rect)
        return line.rect if bounds.is_empty else bounds

    @staticmethod
    def _line_core(line: TextLinePDF) -> Rect:
        """
        Internal method to find the part of a line set at its main size.

        A superscript raises the top of a line's rectangle and a subscript
        lowers its bottom — Elsevier sets the space after an exponent raised
        too — so two lines of one caption, one carrying `10⁻⁴`, measure further
        apart or closer together than their leading. Spans flagged superscript
        and spans smaller than the largest are left out; what remains spans
        the line's own ascent and descent.

        Parameters
        ----------
        line : TextLinePDF
            Line to measure.

        Returns
        -------
        Rect
            Rectangle of the line's main-size spans, or of the whole line when
            every span is a superscript.
        """

        spans = [
            span
            for span in line.spans
            if not span.flags & pymupdf.TEXT_FONT_SUPERSCRIPT and span.text.strip()
        ]
        if not spans:
            return Rect(line.rect)
        size = max(span.size for span in spans)
        core = Rect()
        for span in spans:
            if span.size >= size - 0.5:
                core.include_rect(span.rect)
        return core

    @staticmethod
    def _continues_line(row: Rect, end: float, line: Rect, *, max_gap: float = 1.0) -> bool:
        """
        Internal method to tell whether a line continues a line of text.

        A line split into blocks keeps its pieces on one row, each starting
        where the one before ends; the line of the other column starts on the
        same row past a gutter.

        Parameters
        ----------
        row : Rect
            Rectangle of the line continued, setting the row it lies on.
        end : float
            Right edge of the text so far on that row.
        line : Rect
            Rectangle of the candidate continuation.
        max_gap : float
            Horizontal space allowed after the previous fragment.

        Returns
        -------
        bool
            True when `line` lies on the row and starts where the text so far
            ends.
        """

        same_row = min(line.y1, row.y1) - max(line.y0, row.y0) > 0.5 * min(
            line.height, row.height
        )
        return same_row and line.x0 <= end + max_gap and line.x1 > end

    @classmethod
    def _cut_at_paragraph_break(cls, block: TextBlockPDF) -> tuple[TextBlockPDF, bool]:
        """Keep the first paragraph in a block opening with a caption."""
        end = next(cls._paragraph_breaks(block), None)
        if end is None:
            return block, False
        return _caption_part(block.lines[:end]), True

    @classmethod
    def _paragraph_breaks(
        cls, block: TextBlockPDF, *, before: set[int] | None = None
    ) -> Iterator[int]:
        """
        Internal method to end a caption block before the paragraph that follows.

        A word processor can put a caption and the paragraph beneath it in one
        block, separated by an empty line, which is dropped with the other blank
        lines. What is left of it is a gap: the next line sits two lines below
        rather than one. Once the caption's leading is known from its first two
        lines, the first line set more than that leading and
        `MAX_SINGLE_SPACING` line heights below the one before it is where the
        caption ends — the same test that keeps a following block out of it.
        Lines are compared by their `_line_core`: a superscript raises the top
        of its line and a subscript lowers its bottom, and on the caption's
        second line either one would misread its leading. Without a blank line,
        a short, centered final sentence followed by a first-line indent at
        the margin also marks a paragraph break.

        Parameters
        ----------
        block : TextBlockPDF
            Block opening with a caption.
        before : set[int] or None
            Only split at these candidate line indices when separating two captions.

        Yields
        ------
        int
            Starting line index of each new paragraph.
        """

        lines = block.lines
        pitch: float | None = None
        start = 0
        last = cls._line_core(lines[0])
        for k in range(1, len(lines)):
            rect = cls._line_core(lines[k])
            gap = rect.y1 - last.y1
            # A piece of the same line, split off at a change of font.
            if gap < 0.5 * min(rect.height, last.height):
                continue
            if pitch is None or (k == start + 1 and before is not None and k not in before):
                pitch = gap
                last = rect
                continue
            if before is not None and k not in before:
                last = rect
                continue
            # A Word export can center the caption and justify the body at
            # exactly the same leading. Check the full line boxes (not just
            # their main-size spans) for alignment and a first-line indent.
            tail = lines[k - 1].rect
            new = lines[k].rect
            indented = False
            if (
                k >= start + 2 and k + 1 < len(lines)
                and lines[k - 2].rect.x0 + tail.height < tail.x0
                and new.x0 + tail.height < tail.x0
                and lines[k - 1].text.rstrip().endswith((".", "!", "?"))
            ):
                following = lines[k + 1].rect
                indented = (
                    abs(cls._line_core(lines[k + 1]).y1 - rect.y1 - pitch)
                    <= max(1.0, cls.LINE_PITCH_TOLERANCE * pitch)
                    and following.x0 + 0.5 * new.height < new.x0
                    and abs(new.x1 - following.x1) <= cls.MARGIN
                    and all(
                        abs(line.rect.x0 + line.rect.x1 - tail.x0 - tail.x1) <= 2 * cls.MARGIN
                        for line in lines[start:k - 1]
                    )
                )
            # Font metrics can move a line's core edge by a fraction of
            # a point even at constant leading; allow 1 pt of measurement
            # slack before treating the gap as an empty line.
            if indented or gap > max(
                cls.MAX_SINGLE_SPACING * last.height,
                (1 + cls.LINE_PITCH_TOLERANCE) * pitch,
            ) + 1:
                yield k
                start = k
            last = rect

    @classmethod
    def _strip_overlaid_caption_title(
        cls, block: TextBlockPDF, pattern: re.Pattern[str]
    ) -> TextBlockPDF:
        """
        Skip white title text overprinted at a caption opening's position.

        Some PDFs put a white copy of the caption title before the visible
        label in the same text block. Only discard those leading lines when
        they overlap the label on the same row; white text elsewhere, including
        labels on dark backgrounds, must remain intact.

        Parameters
        ----------
        block : TextBlockPDF
            Block that may contain an overprinted title.
        pattern : re.Pattern[str]
            Pattern of the figure or table caption opening.

        Returns
        -------
        TextBlockPDF
            The caption block without the overprint, or the unchanged block.
        """

        for i, line in enumerate(block.lines):
            if cls._caption_opening(line, pattern):
                if i and all(
                    abs(previous.rect.y0 - line.rect.y0) < 1
                    and previous.rect.intersects(line.rect)
                    for previous in block.lines[:i]
                ):
                    lines = block.lines[i:]
                    rect = Rect()
                    for remaining in lines:
                        rect.include_rect(remaining.rect)
                    return replace(block, rect=rect, lines=lines)
                break
            if not line.spans or not all(
                all(value >= cls.WHITE_LEVEL for value in span.color)
                for span in line.spans
            ):
                break
        return block

    @classmethod
    def _continues_caption_column(
        cls, caption: TextBlockPDF, following: TextBlockPDF
    ) -> bool:
        """
        Recognize an unfinished caption balanced across two adjacent columns.

        Both columns must have matching fonts, widths and line rows, separated
        by a narrow gutter. The left column fills its last line and ends mid-
        sentence; the right starts in lowercase. This keeps an independent
        caption or neighbouring body paragraph out of the caption.

        Parameters
        ----------
        caption : TextBlockPDF
            Caption column already recognized.
        following : TextBlockPDF
            Next block in extraction order.

        Returns
        -------
        bool
            Whether the following block continues the caption in a new column.
        """

        if len(caption.lines) < 2 or len(caption.lines) != len(following.lines):
            return False
        following_text = cls._CAPTION_CONTINUATION_PREFIX.sub("", following.text)
        if (
            caption.text.rstrip().endswith((".", "!", "?"))
            or not following_text[:1].islower()
            or cls._caption_opening(following.lines[0], cls.CAPTION_PATTERN)
            or cls.TABLE_CAPTION_PATTERN.match(following_text)
        ):
            return False
        height = cls._line_core(caption.lines[-1]).height
        gap = following.rect.x0 - caption.rect.x1
        return (
            0 < gap <= 0.25 * min(caption.rect.width, following.rect.width)
            and abs(caption.rect.width - following.rect.width) <= height
            and caption.rect.x1 - caption.lines[-1].rect.x1 <= height
            and cls._same_font(cls._block_font(caption), cls._block_font(following))
            and all(
                abs(cls._line_core(left).y1 - cls._line_core(right).y1) < 1
                for left, right in zip(caption.lines, following.lines)
            )
        )

    def _join_caption_pages(
        self, captions: dict[int, tuple[FigureCaptionPDF, ...]]
    ) -> dict[int, tuple[FigureCaptionPDF, ...]]:
        """
        Join unfinished bottom-of-page captions to matching text on the next page.

        The opening remains on its own page for figure matching. Continuation
        rectangles are kept separately so marking never draws a rectangle
        spanning coordinates from two pages. Both margins, font, and leading
        must agree, with no intervening content or new caption opening.

        Parameters
        ----------
        captions : dict[int, tuple[FigureCaptionPDF, ...]]
            Captions found independently on each page.

        Returns
        -------
        dict[int, tuple[FigureCaptionPDF, ...]]
            Captions with their continuation text and page-local rectangles.
        """

        for page_no in range(self.file.page_count - 1):
            if not captions[page_no]:
                continue
            page_rect = self._page(page_no).rect
            blocks = sorted(
                (
                    b for b in self._text_cache[page_no]
                    if not self._is_running_matter(b.rect)
                ),
                key=lambda b: (b.rect.y0, b.rect.x0),
            )
            following = sorted(
                (
                    b for b in self._text_cache[page_no + 1]
                    if not self._is_running_matter(b.rect)
                ),
                key=lambda b: (b.rect.y0, b.rect.x0),
            )
            for index, caption in enumerate(captions[page_no]):
                if (
                    caption.rect.y1
                    < page_rect.y1 - self.CAPTION_PAGE_EDGE_FRACTION * page_rect.height
                    or caption.text.rstrip().endswith((".", "!", "?"))
                    or any(b.rect.y0 >= caption.rect.y1 for b in blocks)
                    or not following
                    or following[0].rect.y0
                    > self.CAPTION_PAGE_EDGE_FRACTION * self._page(page_no + 1).rect.height
                ):
                    continue
                lines = [
                    line
                    for b in blocks
                    for line in b.lines
                    if caption.rect.contains(line.rect)
                ]
                if len(lines) < 2:
                    continue
                # A full final line and a lowercase/digit opening are evidence
                # of a sentence carried across the page, not a new paragraph.
                last = self._line_core(lines[-1])
                first_text = self._CAPTION_CONTINUATION_PREFIX.sub("", following[0].text)
                if (
                    caption.rect.x1 - last.x1 > last.height
                    or not first_text
                    or not (first_text[0].islower() or first_text[0].isdigit())
                ):
                    continue
                font = self._block_font(
                    TextBlockPDF(rect=lines[0].rect, lines=[lines[0]])
                )
                pitch = last.y1 - self._line_core(lines[-2]).y1
                extra: list[TextLinePDF] = []
                rect = Rect()
                for b in following:
                    for line in b.lines:
                        core = self._line_core(line)
                        gap = core.y1 - self._line_core(extra[-1]).y1 if extra else pitch
                        if (
                            abs(core.x0 - caption.rect.x0) > 1
                            or core.x1 > caption.rect.x1 + 1
                            or self._block_font(
                                TextBlockPDF(rect=line.rect, lines=[line])
                            ) != font
                            or abs(gap - pitch) > max(1, self.LINE_PITCH_TOLERANCE * pitch)
                            or self._caption_opening(line, self.CAPTION_PATTERN)
                            or self.TABLE_CAPTION_PATTERN.match(line.text.strip())
                        ):
                            break
                        extra.append(line)
                        rect.include_rect(line.rect)
                    else:
                        continue
                    break
                if extra:
                    text = self._join_caption_lines(lines + extra)
                    opening = self._caption_opening(
                        lines[0], self.CAPTION_PATTERN, text
                    ) or self.TABLE_CAPTION_PATTERN.match(text)
                    if opening is not None:
                        updated = replace(
                            caption,
                            text=text[opening.end() :].strip(),
                            lines_no=caption.lines_no + len(extra),
                            continuations=((page_no + 1, rect),),
                        )
                        captions[page_no] = (
                            captions[page_no][:index]
                            + (updated,)
                            + captions[page_no][index + 1 :]
                        )
        return captions

    def _drop_listed_figure_copies(
        self, captions: dict[int, tuple[FigureCaptionPDF, ...]]
    ) -> None:
        """Drop entries in a headed caption list that repeat an inline caption.

        Parameters
        ----------
        captions : dict[int, tuple[FigureCaptionPDF, ...]]
            Native candidates by page, before voting on caption typography.
        """
        labels = [c.label for candidates in captions.values() for c in candidates]
        if len(labels) == len(set(labels)):
            return
        headings: dict[int, float] = {}
        for page, candidates in captions.items():
            for block in self._text_cache[page]:
                if len(block.lines) != 1:
                    continue
                if re.fullmatch(
                    r"(?:figure (?:captions|legends)|list of figures)\s*:?",
                    block.text.strip(), re.IGNORECASE,
                ):
                    headings[page] = block.rect.y1
                    break
            else:
                # Carry a list onto a caption-only page. A page containing a
                # figure or intervening prose is not a continuation of the list.
                if (
                    page - 1 in headings and candidates
                    and all(
                        any(c.rect.contains(b.rect) for c in candidates)
                        or self._is_running_matter(b.rect) for b in self._text_cache[page]
                    )
                    and not self._get_figure_graphics(
                        page, [c.rect for c in candidates],
                        self.get_paragraph_rects(page, copy_rects=False),
                    )
                ):
                    headings[page] = -inf
        if not headings:
            return

        # The list may have editorial differences from the printed caption.
        # Require a delimited inline label as well as matching opening words:
        # even 'Figure 2 shows the effect of ...' can open both a body reference
        # and a legend. Do not let the bare reference suppress the legend.
        def signature(caption: FigureCaptionPDF) -> tuple[tuple[str, tuple[str, ...]], list[str]]:
            words = caption.text.casefold().split()
            return (caption.label, tuple(words[:4])), words[4:]

        inline: dict[tuple[str, tuple[str, ...]], list[list[str]]] = {}
        for page, candidates in captions.items():
            for c in candidates:
                if page in headings and c.rect.y0 >= headings[page]:
                    continue
                if self._caption_delimiter(c.matched_pattern):
                    key, tail = signature(c)
                    inline.setdefault(key, []).append(tail)

        def repeats(caption: FigureCaptionPDF) -> bool:
            key, tail = signature(caption)
            # Opening words index candidates; they do not establish that the
            # remaining caption describes the same thing. Allow light edits
            # in long legends, but keep ambiguous, nonidentical short ones.
            return any(
                tail == other or (
                    min(len(tail), len(other)) >= 5
                    and SequenceMatcher(None, tail, other, autojunk=False).ratio() >= 0.8
                )
                for other in inline.get(key, [])
            )

        for page, top in headings.items():
            captions[page] = tuple(
                c for c in captions[page] if c.rect.y0 < top or not repeats(c)
            )

    def _hanging_legend_start(
        self, page_no: int, label: Rect, first: TextLinePDF, following: TextLinePDF | None,
    ) -> bool:
        """Confirm a tab after a label by the legend's second row at the same indent."""
        if following is None or not self._continues_line(label, label.x1, first.rect, max_gap=4 * label.height):
            return False
        gap = following.rect.y1 - first.rect.y1
        if (abs(following.rect.x0 - first.rect.x0) > self.MARGIN
                or not 0.5 * first.rect.height <= gap <= self.MAX_SINGLE_SPACING * first.rect.height
                or self.CAPTION_PATTERN.match(first.text.strip()) or self.TABLE_CAPTION_PATTERN.match(first.text.strip())):
            return False
        if self.columns_number == 1:
            return True
        gutter = self._column_gutter_middle(page_no)
        return gutter is not None and not self._across_column_gutter(label, first.rect, gutter)

    def _inline_symbol_row(
        self, page_no: int, first: TextBlockPDF, second: TextBlockPDF, previous: Rect,
        pitch: float,
    ) -> TextLinePDF | None:
        """Recover a caption row whose inline picture separates text and increases leading.

        Parameters
        ----------
        page_no : int
            Page containing the caption and candidate image.
        first, second : TextBlockPDF
            Consecutive text fragments on either side of the image.
        previous : Rect
            Last confirmed caption row.
        pitch : float
            Measured caption leading, before inserting the image.

        Returns
        -------
        TextLinePDF | None
            The native text of both fragments with bounds enclosing the symbol,
            or None if the image does not account for the gap in both directions.
        """
        if len(first.lines) != 1 or len(second.lines) != 1 or isinstance(second, _SeparatedCaption):
            return None
        left, right = first.lines[0], second.lines[0]
        a, b = left.rect, right.rect
        h = a.height
        if not (abs(a.y1 - b.y1) <= self.MARGIN and 0 < b.x0 - a.x1 <= 3 * h
                and previous.x0 - self.MARGIN <= a.x0 < b.x1 <= previous.x1 + self.MARGIN
                and a.y0 >= previous.y1 - self.MARGIN and a.y1 - previous.y1 <= pitch + h):
            return None
        for image in self._images_cache[page_no]:
            r = image.rect
            if (not r.is_empty and self._is_beside(r, a)
                    and abs(r.x0 - a.x1) <= h / 2 and abs(b.x0 - r.x1) <= h / 2
                    and max(r.height, r.width) <= 2 * h
                    and a.y1 - previous.y1 - max(0.0, a.y0 - r.y0) <= pitch + self.MARGIN):
                return replace(left, rect=a | r | b, spans=left.spans + right.spans)
        return None

    def _find_captions(
        self, pattern: re.Pattern[str]
    ) -> dict[int, tuple[FigureCaptionPDF, ...]]:
        """
        Internal method to find the captions matching a pattern.

        Figure and table captions are laid out the same way — a label, then the
        caption text, possibly split over several blocks — and are found the same
        way, by the pattern that opens them.

        Parameters
        ----------
        pattern : re.Pattern[str]
            Pattern of the caption opening, with the groups of `CAPTION_PATTERN`.

        Returns
        -------
        dict[int, tuple[FigureCaptionPDF, ...]]
            Captions keyed by page number.
        """

        def _find_figure_captions_in_page(
            page: Page,
        ) -> dict[int, tuple[FigureCaptionPDF, ...]]:
            vertical_thr = 1
            fig_captures = []
            text_blocks = self._text_cache[page.number]
            num_blocks = len(text_blocks)
            i = 0
            while i < num_blocks:
                block = self._strip_overlaid_caption_title(text_blocks[i], pattern)
                text = block.text.strip()
                match = (
                    self._caption_opening(block.lines[0], pattern, text)
                    if text else None
                )
                # The opening itself can be split into blocks: Elsevier sets
                # `Fig.` in a block of its own and starts the next one with
                # `10.` on the same line. The pieces are joined when the
                # opening matches only across them.
                if match is None and text and i + 1 < num_blocks:
                    next_block = text_blocks[i + 1]
                    last_line = block.lines[-1]
                    if next_block.lines and self._continues_line(
                        last_line.rect, last_line.rect.x1, next_block.lines[0].rect
                    ) and pattern.match(f"{text} {next_block.lines[0].text.strip()}"):
                        i += 1
                        block = block + next_block
                        text = block.text.strip()
                        match = pattern.match(text)
                if match and i and ")" in match.group():
                    # A wrapped reference can open a block: '(see circuit –' /
                    # 'Fig. S9) and ...'. The parenthesis belongs to the line above.
                    previous = text_blocks[i - 1].lines[-1]
                    first = block.lines[0]
                    if (
                        previous.text.rfind("(") > previous.text.rfind(")")
                        and abs(previous.rect.x0 - first.rect.x0) <= self.MARGIN
                        and 0 <= first.rect.y0 - previous.rect.y1 <= previous.rect.height
                    ):
                        match = None
                if match:
                    # Some paragraphs can also begin with `pattern`, but in almost all cases
                    # font or size of the opening differs from body text.
                    # Keep both for the document-wide filter below.
                    font_props = (
                        block.lines[0].spans[0].char_flags,
                        block.lines[0].spans[0].flags,
                        block.lines[0].spans[0].font,
                        round(block.lines[0].spans[0].size, 1),
                    )

                    # I have encountered three possible cases:
                    # 1. Block contains full figure caption. This is the easiest case.
                    # We just take its text and bounding box.
                    # 2. Block contains only the pattern (e.g., "Fig. 1"). In this case,
                    # we need to look for subsequent blocks to complete the caption.
                    # 3. Block contains some lines of the capture, but not all of them.
                    # Cases 2 and 3 can occur simultaneously.

                    # A printed label can be the entire caption. Extend it
                    # only if the usual caption continuation checks succeed.
                    pattern_text = match.group(0)
                    label_line = block.lines[-1] if text == pattern_text else None

                    block, cut = self._cut_at_table_row(block)
                    if not cut:
                        block, cut = self._cut_at_paragraph_break(block)

                    # Case 3: caption split in several blocks. Check if the first line
                    # of the next block is one line down from the last line of current block.
                    # Once two lines of the caption are known, their distance is
                    # its leading, and a line set at any other is not part of
                    # it: a single-spaced caption is followed by the paragraph
                    # of a double-spaced body one `line_pitch` below.
                    caption_pitch: float | None = None
                    if len(block.lines) > 1:
                        caption_pitch = (
                            block.lines[-1].rect.y1 - block.lines[-2].rect.y1
                        )
                    # The next line is measured from the last full line of the
                    # caption, not from the last line joined: that can be the
                    # tail of a line, raised above it by a superscript.
                    last_rect = block.lines[-1].rect
                    caption_font = self._block_font(block)
                    font_pitch = (
                        self._font_line_pitches.get(caption_font)
                        if caption_font else None
                    )
                    # An internal cut ends this caption without inspecting
                    # the next block. Leave it for the outer loop.
                    if not cut:
                        i += 1
                    while not cut and i < num_blocks:
                        next_block = text_blocks[i]
                        if isinstance(next_block, _SeparatedCaption):
                            i -= 1  # The outer loop must visit the confirmed opening.
                            break
                        if i + 1 < num_blocks:
                            # On the second row the caption has no measured pitch yet.
                            pitch = caption_pitch or min(font_pitch or last_rect.height,
                                                         self.MAX_SINGLE_SPACING * last_rect.height)
                            symbol_row = self._inline_symbol_row(
                                page.number, next_block, text_blocks[i + 1], last_rect, pitch
                            )
                            if symbol_row is not None:
                                block = block + symbol_row
                                caption_pitch = pitch
                                # Keep the glyph in the crop but measure subsequent
                                # leading from the native text, not the taller glyph.
                                last_rect = next_block.rect | text_blocks[i + 1].rect
                                i += 2
                                continue
                        if self._continues_caption_column(block, next_block):
                            block = block + next_block
                            last_rect = next_block.lines[-1].rect
                            i += 1
                            continue
                        # Blocks can include inner empty lines, so we should add lines by one.
                        capture_extended = False
                        lines_consumed = 0
                        for j in range(len(next_block.lines)):
                            next_line = next_block.lines[j]
                            # The tail of the last line, split off into a block
                            # of its own: a symbol or equation font breaks a line
                            # at a Greek letter or a superscript (the β of β-CD,
                            # the 1 of E¹₂g), possibly more than once. It sits on
                            # the same line and starts where the line so far
                            # ends — the line of the other column starts past a
                            # gutter. It is merged into that line rather than
                            # added as a line of its own, which would break the
                            # caption's text and its line count at the tail.
                            line_so_far = block.lines[-1]
                            max_gap = last_rect.height if line_so_far is label_line else 1.0
                            gap_x = next_line.rect.x0 - line_so_far.rect.x1
                            continues = self._continues_line(last_rect, line_so_far.rect.x1, next_line.rect,
                                                            max_gap=max_gap)
                            if line_so_far is label_line and max_gap < gap_x <= 4 * max_gap:
                                following = next_block.lines[j + 1:j + 2]
                                if not following and i + 1 < num_blocks:
                                    following = text_blocks[i + 1].lines[:1]
                                continues = self._hanging_legend_start(
                                    page.number, last_rect, next_line, following[0] if following else None
                                )
                            if continues:
                                line_rect = Rect(line_so_far.rect)
                                line_rect.include_rect(next_line.rect)
                                # A hanging indent can start under the joined text
                                # rather than under its label; keep the baseline.
                                last_rect = Rect(line_rect.x0, last_rect.y0, line_rect.x1, last_rect.y1)
                                block_rect = Rect(block.rect)
                                block_rect.include_rect(next_line.rect)
                                block = TextBlockPDF(
                                    rect=block_rect,
                                    lines=block.lines[:-1]
                                    + [
                                        replace(
                                            line_so_far,
                                            rect=line_rect,
                                            spans=line_so_far.spans
                                            + next_line.spans,
                                        )
                                    ],
                                )
                                capture_extended = True
                                lines_consumed += 1
                                continue
                            gap = next_line.rect.y1 - last_rect.y1
                            # Beneath the caption, and one pitch below or
                            # single-spaced: a caption is often set single-spaced
                            # under a body set at one and a half or double
                            # spacing, its lines anywhere from one line height
                            # to `MAX_SINGLE_SPACING` line heights apart.
                            # Once the caption's own spacing is known, a line set
                            # wider is not part of it, but one set single-spaced
                            # still is: a word processor can close up the last
                            # line of a paragraph set at one and a half spacing.
                            height = last_rect.height
                            single_spaced = (
                                (1 - self.LINE_PITCH_TOLERANCE) * height
                                <= gap
                                <= self.MAX_SINGLE_SPACING * height
                            )
                            if caption_pitch is not None:
                                consecutive = (
                                    abs(gap - caption_pitch)
                                    < max(
                                        vertical_thr,
                                        self.LINE_PITCH_TOLERANCE * caption_pitch,
                                    )
                                    or single_spaced
                                )
                            else:
                                consecutive = (
                                    abs(gap - self.line_pitch)
                                    < max(
                                        vertical_thr,
                                        self.LINE_PITCH_TOLERANCE * self.line_pitch,
                                    )
                                    or single_spaced
                                )
                                # Intermediate leading is accepted only when
                                # matching-font lines elsewhere corroborate it.
                                # Do not widen the spacing limit for body text.
                                if not consecutive and font_pitch is not None:
                                    next_font = self._block_font(
                                        TextBlockPDF(rect=next_line.rect, lines=[next_line])
                                    )
                                    core_gap = (
                                        self._line_core(next_line).y1
                                        - self._line_core(block.lines[-1]).y1
                                    )
                                    consecutive = (
                                        next_font == caption_font
                                        and abs(core_gap - font_pitch)
                                        < max(
                                            vertical_thr,
                                            self.LINE_PITCH_TOLERANCE * font_pitch,
                                        )
                                    )
                            if consecutive and min(
                                next_line.rect.x1, last_rect.x1
                            ) > max(next_line.rect.x0, last_rect.x0):
                                caption_pitch = gap
                                block = block + next_line
                                last_rect = next_line.rect
                                capture_extended = True
                                lines_consumed += 1
                            else:
                                break
                        # Full block was consumed, check the next block
                        if lines_consumed == len(next_block.lines):
                            i += 1
                            continue
                        # If we did not extend caption, do not consume next block
                        if not capture_extended:
                            i -= 1
                        break
                    # Assemble clean caption text (whitespace-normalized,
                    # line-wrap hyphens resolved) and remove the matched pattern.
                    clean_text = self._join_caption_lines(block.lines)
                    clean_match = match.re.match(clean_text)
                    text = (
                        clean_text[clean_match.end() :].strip()
                        if clean_match is not None
                        else clean_text.replace(pattern_text, "").strip()
                    )
                    fig_captures.append(
                        FigureCaptionPDF(
                            matched_pattern=_DAMAGED_CAPTION_SEPARATOR.sub(" ", pattern_text),
                            label=self._caption_label(match),
                            font_props=font_props,
                            text=text,
                            lines_no=len(block.lines),
                            rect=copy(block.rect),
                            _line_rects=tuple(self._printed_line_rect(line) for line in block.lines),
                        )
                    )
                i += 1
            return {page.number: tuple(fig_captures)}

        captions: dict[int, tuple[FigureCaptionPDF, ...]] = {}
        for page_no in range(self.file.page_count):
            captions.update(_find_figure_captions_in_page(self._page(page_no)))
        captions = self._join_caption_pages(captions)
        if pattern is self.CAPTION_PATTERN:
            self._drop_listed_figure_copies(captions)
        # Body references can start like captions. Their opening font or size
        # usually differs from the dominant caption font.
        # Count each label once per style: several paragraphs can refer to
        # the same figure. For equal coverage prefer the style with more
        # delimited labels ("Figure 1." rather than "Figure 1 shows ...").
        openings = tuple(chain.from_iterable(captions.values()))
        label_counts = Counter(item.label for item in openings)
        if len(label_counts) == len(openings) or len({item.font_props for item in openings}) <= 1:
            return captions  # No candidate could be removed by the vote.

        def same_style(a: CaptionFont, b: CaptionFont) -> bool:
            # A PDF transform can vary the nominal size between pages.
            return a[:3] == b[:3] and abs(a[3] - b[3]) <= self.FONT_SIZE_TOLERANCE

        # A standalone continuation marker is not a competing full legend.
        # Keep it even when a publisher changes fonts between parts; it can
        # corroborate a style only when that style also has the full opening.
        markers: set[int] = set()
        continued: dict[CaptionFont, set[str]] = {}
        by_font: dict[CaptionFont, list[FigureCaptionPDF]] = {}
        for item in openings:
            if pattern is self.CAPTION_PATTERN and self._is_continuation_marker(item):
                markers.add(id(item))
                continued.setdefault(item.font_props, set()).add(item.label)
                label_counts[item.label] -= 1
            else:
                by_font.setdefault(item.font_props, []).append(item)
        if len(by_font) <= 1 or (markers and all(count <= 1 for count in label_counts.values())):
            return captions

        evidence = {
            font: ({item.label for item in group},
                   {item.label for item in group if self._caption_delimiter(item.matched_pattern)})
            for font, group in by_font.items()
        }

        def coverage(font: CaptionFont) -> tuple[int, int, int]:
            labels: set[str] = set()
            punctuated: set[str] = set()
            parts: set[str] = set()
            for other, (full, punct) in evidence.items():
                if same_style(font, other):
                    labels.update(full)
                    punctuated.update(punct)
            for other, marked in continued.items():
                if same_style(font, other):
                    parts.update(marked)
            return len(labels), len(punctuated), len(parts & labels)

        dominant_font = max(by_font, key=coverage)
        # A caption set in another font is still kept when it is the only
        # opening anywhere with its label: an author can type `Figure 1.` in
        # bold and `Fig. 2` in the body font. A paragraph starting with
        # `Fig. N` refers to a figure whose own caption carries the same label.
        return {
            page_no: tuple(
                caption for caption in page_captions
                if (label_counts[caption.label] == 1 or id(caption) in markers
                    or same_style(caption.font_props, dominant_font))
            )
            for page_no, page_captions in captions.items()
        }

    @staticmethod
    def _font_family(font: str) -> str:
        """
        Internal method to reduce a font name to the family it belongs to.

        Parameters
        ----------
        font : str
            Font name as the PDF gives it, possibly with a subset prefix
            (`ABCDEF+Arial-BoldMT`).

        Returns
        -------
        str
            Lowercased family name, e.g. `arial` or `timesnewroman`.
        """

        name = font.rsplit("+", 1)[-1].lower()
        return ArticlePDF.FONT_STYLE_PATTERN.sub("", name, count=1)

    @staticmethod
    def _block_font(block: TextBlockPDF) -> tuple[str, float] | None:
        """
        Internal method to find the font most of a block is set in.

        Parameters
        ----------
        block : TextBlockPDF
            Block to measure.

        Returns
        -------
        tuple[str, float] | None
            Font family, as `_font_family` gives it, and size, or None for a
            block with no visible text.
        """

        chars: Counter[tuple[str, float]] = Counter()
        for line in block.lines:
            for span in line.spans:
                font = (ArticlePDF._font_family(span.font), round(span.size, 1))
                chars[font] += len(span.text.strip())
        most_common = chars.most_common(1)
        if not most_common or most_common[0][1] == 0:
            return None
        return most_common[0][0]

    @staticmethod
    def _same_font(
        font: tuple[str, float] | None, other: tuple[str, float] | None
    ) -> bool:
        """
        Internal method to tell whether two fonts are the same, in any cut.

        Parameters
        ----------
        font, other : tuple[str, float] | None
            Font family and size, as `_block_font` gives them.

        Returns
        -------
        bool
            Whether both are known, of one family and of one size within
            `FONT_SIZE_TOLERANCE`.
        """

        if font is None or other is None:
            return False
        return (
            font[0] == other[0]
            and abs(font[1] - other[1]) <= ArticlePDF.FONT_SIZE_TOLERANCE
        )

    def _is_body_text(self, block: TextBlockPDF) -> bool:
        """
        Internal method to tell whether a block is set in the body font.

        A block qualifies if most of it is set in the body family, in any cut,
        and no smaller than the body size: a heading is set larger or bold, and
        still reads as document text. The block is judged by the font most of it
        is set in, not by every span — the subscript of a chemical formula
        (`WS₂`) is set smaller, and a title merged into the block of the heading
        beneath it may be set in a typeface of its own, and neither makes the
        heading any less a heading.

        Parameters
        ----------
        block : TextBlockPDF
            Block to classify.

        Returns
        -------
        bool
            Whether the block is set in the body font.
        """

        family, size = self.body_font
        block_font = self._block_font(block)
        return (
            block_font is not None
            and block_font[0] == family
            and block_font[1] >= size - self.FONT_SIZE_TOLERANCE
        )

    @staticmethod
    def _is_prose(block: TextBlockPDF) -> bool:
        """
        Internal method to tell running text from the cells of a table.

        Parameters
        ----------
        block : TextBlockPDF
            Block to classify.

        Returns
        -------
        bool
            Whether the block reads as running text.
        """

        lengths = [len(line.text.strip()) for line in block.lines]
        if not lengths:
            return False
        return median(lengths) > ArticlePDF.MAX_TABLE_CELL_CHARS

    def _get_tables_from_page(self, page_no: int) -> tuple[TablePDF, ...]:
        """
        Internal method to find the tables of a page from their captions.

        A table is found through its caption, the way a figure is. Which side of
        the caption the body is printed on is not fixed — both conventions are in
        use — so it is decided per caption: the body is on the side where the
        nearest block is closer. The body then grows away from the caption, block
        by block, for as long as the blocks follow each other closely and read as
        cells rather than as running text.

        Note that the side is decided on distance alone, deliberately:
        `paragraph_width` is computed with the tables excluded, so consulting it
        here would be circular.

        Parameters
        ----------
        page_no : int
            Page number (0-indexed).

        Returns
        -------
        tuple[TablePDF, ...]
            Tables of the page.
        """

        captions = self._table_captions_cache[page_no]
        if not captions:
            return ()

        max_gap = self.MAX_CAPTION_DISTANCE * self.line_pitch
        caption_rects = [caption.rect for caption in captions]

        result: list[TablePDF] = []
        for caption in captions:
            page_blocks: list[TextBlockPDF] = []
            for block in self._text_cache[page_no]:
                # A word processor can put the caption and the first cells of
                # its table in one block (see `_cut_at_table_row`); the cells
                # left out of the caption are the start of the body.
                if block.rect.intersects(caption.rect):
                    rest = [
                        line
                        for line in block.lines
                        if not line.rect.intersects(caption.rect)
                    ]
                    if not rest:
                        continue
                    rest_rect = Rect()
                    for line in rest:
                        rest_rect.include_rect(line.rect)
                    block = TextBlockPDF(rect=rest_rect, lines=rest)
                page_blocks.append(block)
            blocks = [
                block
                for block in page_blocks
                if not block.rect.intersects(caption.rect)
                # A table is printed in the column of its caption.
                and block.rect.x1 > caption.rect.x0
                and block.rect.x0 < caption.rect.x1
                # Page furniture is not part of anything: what repeats at the
                # same place on many pages, and whatever sits in the footer.
                and not self._is_running_matter(block.rect)
                and not (
                    not self.footer_rect.is_empty
                    and block.rect.y0 >= self.footer_rect.y0
                )
                and not any(
                    block.rect.intersects(rect)
                    for rect in caption_rects
                    if rect != caption.rect
                )
            ]
            above = sorted(
                (b for b in blocks if b.rect.y1 <= caption.rect.y0),
                key=lambda b: -b.rect.y1,
            )
            below = sorted(
                (b for b in blocks if b.rect.y0 >= caption.rect.y1),
                key=lambda b: b.rect.y0,
            )
            gap_above = (
                caption.rect.y0 - above[0].rect.y1 if above else float("inf")
            )
            gap_below = (
                below[0].rect.y0 - caption.rect.y1 if below else float("inf")
            )
            if min(gap_above, gap_below) > max_gap:
                continue

            caption_above = gap_below <= gap_above
            body = self._walk_table_body(
                below if caption_above else above, caption.rect, caption_above, max_gap
            )
            if not body:
                continue

            table_rect = copy(body[0].rect)
            for block in body[1:]:
                table_rect.include_rect(block.rect)
            # The rules above and below the cells lie outside them: a rule
            # across the table, on its side of the caption and no farther from
            # the cells than they are from each other.
            text_rect = copy(table_rect)
            for rect in self.get_drawing_rects(page_no, copy_rects=False):
                if (
                    rect.height < self.MAX_HAIRLINE_WIDTH
                    and min(rect.x1, text_rect.x1) - max(rect.x0, text_rect.x0)
                    > 0.5 * rect.width
                    and self._gap_between(rect, text_rect) <= max_gap
                    and (
                        rect.y0 >= caption.rect.y1
                        if caption_above
                        else rect.y1 <= caption.rect.y0
                    )
                ):
                    table_rect = self._span(table_rect, rect)
            # The ruling and the shading of a table are drawn, not written, so
            # they lie outside the blocks the body was walked over.
            for rect in chain(
                self.get_drawing_rects(page_no, copy_rects=False),
                self.get_image_rects(page_no, copy_rects=False),
            ):
                overlap = Rect(rect) & table_rect
                if (
                    not overlap.is_empty
                    and overlap.get_area()
                    > self.MIN_TABLE_RULING_OVERLAP * Rect(rect).get_area()
                ):
                    table_rect.include_rect(rect)
            result.append(
                TablePDF(
                    rect=table_rect, caption=caption, caption_above=caption_above
                )
            )
        return tuple(result)

    @classmethod
    def _walk_table_body(
        cls,
        blocks: list[TextBlockPDF],
        caption_rect: Rect,
        caption_above: bool,
        max_gap: float,
    ) -> list[TextBlockPDF]:
        """
        Internal method to collect the blocks of a table body.

        Parameters
        ----------
        blocks : list[TextBlockPDF]
            Blocks on the table's side of the caption, nearest first.
        caption_rect : Rect
            Rectangle of the caption.
        caption_above : bool
            Whether the caption is above the body.
        max_gap : float
            Largest vertical gap between consecutive blocks of one table.

        Returns
        -------
        list[TextBlockPDF]
            Blocks making up the table body.
        """

        body: list[TextBlockPDF] = []
        edge = caption_rect.y1 if caption_above else caption_rect.y0
        for block in blocks:
            gap = (block.rect.y0 - edge) if caption_above else (edge - block.rect.y1)
            # Blocks side by side in one row do not move the edge apart.
            if gap > max_gap:
                break
            if cls._is_prose(block):
                break
            body.append(block)
            edge = (
                max(edge, block.rect.y1) if caption_above else min(edge, block.rect.y0)
            )
        return body

    @staticmethod
    def _gap_between(rect: Rect, other: Rect) -> float:
        """
        Internal method to measure the blank space between two rectangles.

        Parameters
        ----------
        rect : Rect
            One rectangle. It may be degenerate — a hairline.
        other : Rect
            The other rectangle.

        Returns
        -------
        float
            The larger of the horizontal and vertical gaps between them, 0 if they
            touch or overlap.
        """

        return max(
            rect.x0 - other.x1,
            other.x0 - rect.x1,
            rect.y0 - other.y1,
            other.y0 - rect.y1,
            0.0,
        )

    @staticmethod
    def _span(rect: Rect, other: Rect) -> Rect:
        """
        Internal method to get the rectangle spanning two others.

        Unlike `Rect.include_rect`, it takes a degenerate rectangle — a
        hairline — into account.

        Parameters
        ----------
        rect : Rect
            One rectangle.
        other : Rect
            The other rectangle.

        Returns
        -------
        Rect
            The smallest rectangle holding both.
        """

        return Rect(
            min(rect.x0, other.x0),
            min(rect.y0, other.y0),
            max(rect.x1, other.x1),
            max(rect.y1, other.y1),
        )

    @staticmethod
    def _fraction_inside(rect: Rect, bounds: Rect) -> float:
        """
        Internal method to measure how much of a rectangle lies within bounds.

        Parameters
        ----------
        rect : Rect
            Rectangle to measure. A degenerate one — a hairline — lies either
            wholly within or not at all.
        bounds : Rect
            Bounds to measure against.

        Returns
        -------
        float
            Fraction of the area of `rect` inside `bounds`.
        """

        if rect.is_empty:
            inside = (
                bounds.x0 <= rect.x0
                and rect.x1 <= bounds.x1
                and bounds.y0 <= rect.y0
                and rect.y1 <= bounds.y1
            )
            return 1.0 if inside else 0.0
        if not rect.intersects(bounds):
            return 0.0
        return Rect(rect).intersect(bounds).get_area() / rect.get_area()

    def _is_visible_paint(self, color: Sequence[float] | None, opacity: float) -> bool:
        """White and transparent paint do not anchor figure graphics."""
        return (
            color is not None and opacity > 0
            and not all(value >= self.WHITE_LEVEL for value in color)
        )

    def _visible_fill(self, drawing: DrawingObjectPDF) -> tuple[int, ...] | None:
        """Return a drawing's fill color only if the fill itself is visible."""
        if drawing.type in ("f", "fs") and self._is_visible_paint(
            drawing.fill, drawing.fill_opacity
        ):
            return drawing.fill
        return None

    def _has_visible_stroke(self, drawing: DrawingObjectPDF) -> bool:
        """Whether a drawing's stroke leaves a visible mark."""
        return drawing.type in ("s", "fs") and self._is_visible_paint(
            drawing.color, drawing.stroke_opacity
        )

    def _is_visible_drawing(self, drawing: DrawingObjectPDF) -> bool:
        """
        Internal method to tell whether a drawing shows on the page.

        A drawing painted white or fully transparent is a background, a mask
        or a spacer — often laid under a caption or the whole of a figure —
        and would join whatever lies near it into one figure.

        Parameters
        ----------
        drawing : DrawingObjectPDF
            Drawing to check.

        Returns
        -------
        bool
            Whether the drawing leaves a mark on the page.
        """

        return self._has_visible_stroke(drawing) or self._visible_fill(drawing) is not None

    def _frame_pieces(
        self, drawing_rects: Sequence[Rect], text_rects: Sequence[Rect]
    ) -> set[int]:
        """
        Internal method to find the drawings that together frame text.

        A frame can be drawn as separate shapes: BMC draws the rounded box
        around a figure and its caption as four hairline edges and four corner
        arcs. No piece contains the caption, so none passes for a frame, and
        the bottom edge with its corners, just under the caption, is nearer to
        it than the figure is. Pieces are hairlines or shapes too small to be
        a figure on their own; those touching end to end make one outline,
        which frames text if it holds a caption or paragraph and every piece
        lies on its border.

        Parameters
        ----------
        drawing_rects : Sequence[Rect]
            Drawings of the page.
        text_rects : Sequence[Rect]
            Captions and paragraphs of the page.

        Returns
        -------
        set[int]
            Indices into `drawing_rects` of the pieces of such frames.
        """

        if not text_rects:
            return set()
        pieces = [
            i
            for i, rect in enumerate(drawing_rects)
            if min(rect.width, rect.height) < self.MAX_HAIRLINE_WIDTH
            or max(rect.width, rect.height) < self.MIN_FIGURE_SIDE
        ]
        # A connected frame cannot cross a blank strip wider than MARGIN.
        # Discard whole bands that cannot enclose even one text rectangle on
        # this axis. In particular, don't compare all the short vector strokes
        # of a dense plot to each other just to discover it contains no caption.
        if len(pieces) < 2:
            return set()

        def frame_bands(
            intervals: list[tuple[float, float, int]], text_spans: list[tuple[float, float]]
        ) -> list[tuple[float, float, int]]:
            intervals.sort()
            retained: list[tuple[float, float, int]] = []
            first = 0
            while first < len(intervals):
                low, high, _ = intervals[first]
                stop = first + 1
                while stop < len(intervals) and intervals[stop][0] - high <= self.MARGIN:
                    high = max(high, intervals[stop][1])
                    stop += 1
                if stop - first >= 2 and any(low <= a and b <= high for a, b in text_spans):
                    if first == 0 and stop == len(intervals):
                        return intervals
                    retained.extend(intervals[first:stop])
                first = stop
            return retained

        y_intervals = frame_bands(
            [(drawing_rects[i].y0, drawing_rects[i].y1, i) for i in pieces],
            [(r.y0, r.y1) for r in text_rects],
        )
        if not y_intervals:
            return set()
        x_intervals = frame_bands(
            [(drawing_rects[i].x0, drawing_rects[i].x1, i) for _, _, i in y_intervals],
            [(r.x0, r.x1) for r in text_rects],
        )
        if not x_intervals:
            return set()

        # Union-find over the survivors; keep both projection orders for the sweep.
        parent = {i: i for _, _, i in x_intervals}
        if len(y_intervals) != len(x_intervals):
            y_intervals = [interval for interval in y_intervals if interval[2] in parent]

        def root(i: int) -> int:
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        # Sweep along the axis with fewer overlapping intervals. A stack of
        # horizontal strokes is cheap along y, but all-pairs along x (and vice versa).
        def sweep_cost(intervals: list[tuple[float, float, int]]) -> int:
            starts = [start for start, _, _ in intervals]
            # Count later starts within reach; earlier starts add the same
            # constant to both axes, so need not be subtracted.
            return sum(bisect_right(starts, end + self.MARGIN) for _, end, _ in intervals)

        intervals = min(x_intervals, y_intervals, key=sweep_cost)
        for n, (_, end, i) in enumerate(intervals):
            rect = drawing_rects[i]
            for pos in range(n + 1, len(intervals)):
                start, _, j = intervals[pos]
                if start - end > self.MARGIN:
                    break
                if self._gap_between(rect, drawing_rects[j]) <= self.MARGIN:
                    parent[root(i)] = root(j)
        outlines: dict[int, list[int]] = {}
        for i in parent:
            outlines.setdefault(root(i), []).append(i)

        result: set[int] = set()
        for members in outlines.values():
            if len(members) < 2:
                continue
            outline = drawing_rects[members[0]]
            for i in members[1:]:
                outline = self._span(outline, drawing_rects[i])
            if not any(outline.contains(text) for text in text_rects):
                continue
            if all(
                min(
                    rect.x0 - outline.x0,
                    rect.y0 - outline.y0,
                    outline.x1 - rect.x1,
                    outline.y1 - rect.y1,
                )
                <= self.MARGIN
                for rect in (drawing_rects[i] for i in members)
            ):
                result.update(members)
        return result

    def _get_figure_graphics(
        self,
        page_no: int,
        caption_rects: Sequence[Rect],
        paragraph_rects: Sequence[Rect],
    ) -> list[Rect]:
        """
        Internal method to get the drawings and images a figure can be made of.

        Left out are what only looks like part of a figure: the page furniture
        in the header and footer bands, recurring sidebars, background raster
        strips and margin rules, a table's ruling, a rule of the page
        (a hairline most of the page wide), decoration bleeding off the page
        edge, a frame drawn around text — whole or in pieces (see
        `_frame_pieces`) — the edges of a box fitted around a
        caption or a border beside a caption, anything invisible (see `_is_visible_drawing`) and a background lying mostly
        under a caption.
        An image whose blank margin runs under its caption is cut short at the
        caption instead.

        Parameters
        ----------
        page_no : int
            Page number (0-indexed).
        caption_rects : Sequence[Rect]
            Figure and table captions of the page.
        paragraph_rects : Sequence[Rect]
            Paragraphs of the page.

        Returns
        -------
        list[Rect]
            Rectangles of the drawings and images, as copies.
        """

        page = self._page(page_no)
        page_rect = cast(Rect, page.rect)
        page_area = page_rect.get_area()
        box = page.cropbox  # Drawing bounds are unrotated.
        width, height = box.width, box.height
        can_repeat = self.file.page_count >= self.header_min_pages
        candidates: list[tuple[Rect, float, _FilledFurnitureKey | _RasterFurnitureKey | None]] = []
        for drawing in self._drawings_cache[page_no]:
            fill = self._visible_fill(drawing)
            if fill is None and not self._has_visible_stroke(drawing):
                continue
            # A plot line can be painted thicker than its path is wide.
            stroke_width = drawing.width if drawing.type in ("s", "fs") else 0.0
            key = (
                self._filled_furniture_key(drawing, width, height, fill)
                if can_repeat and fill is not None else None
            )
            candidates.append((copy(drawing.visible_rect), stroke_width, key))
        frame_pieces = self._frame_pieces(
            [rect for rect, _, _ in candidates], [*caption_rects, *paragraph_rects]
        )
        candidates = [
            candidate for i, candidate in enumerate(candidates) if i not in frame_pieces
        ]
        candidates.extend((copy(im.rect), 0.0, key) for im, key in self._keyed_images(page_no))
        if not candidates:
            return []
        table_rects = self.get_table_rects(page_no, copy_rects=False)
        # A box drawn around a caption, too close to it on every side to hold a
        # figure. Its edges can be drawn as separate shapes as thick as a
        # hairline, and one lying just under the caption is nearer to it than
        # the figure is.
        caption_frames = [
            rect
            for rect, _, _ in candidates
            for caption in caption_rects
            if rect.contains(caption)
            and max(
                caption.x0 - rect.x0,
                caption.y0 - rect.y0,
                rect.x1 - caption.x1,
                rect.y1 - caption.y1,
            )
            < self.MIN_FIGURE_SIDE
        ]

        # All the detailed tests below the page filters require vertical
        # overlap with a box, except for a separator just below a caption.
        # Index the intervals once, rather than walking every caption/paragraph
        # for each of the (sometimes thousands of) tiny strokes in a plot.
        bands = [(box.y0, box.y1) for box in chain(table_rects, paragraph_rects, caption_frames)]
        bands.extend((c.y0, c.y1 + self.FIGURE_GRAPHICS_GAP) for c in caption_rects)
        bands.sort()
        starts = [top for top, _ in bands]
        max_bottom = list(accumulate((bottom for _, bottom in bands), max, initial=-inf))

        result: list[Rect] = []
        possible_separators: set[int] = set()
        for rect, stroke_width, furniture_key in candidates:
            if rect.get_area() > page_area * self.MAX_IMAGE_AREA:
                continue
            if (
                rect.x0 < page_rect.x0 - self.MARGIN
                or rect.y0 < page_rect.y0 - self.MARGIN
                or rect.x1 > page_rect.x1 + self.MARGIN
                or rect.y1 > page_rect.y1 + self.MARGIN
            ):
                continue
            if (
                max(min(rect.width, rect.height), stroke_width) < self.MAX_HAIRLINE_WIDTH
                and max(rect.width, rect.height)
                > page_rect.width * self.MIN_PAGE_RULE_LENGTH
            ):
                continue
            # A band starting no lower than this stroke's bottom matters
            # only if it reaches the top of the stroke. Include edge contact.
            near_obstacle = max_bottom[bisect_right(starts, rect.y1)] >= rect.y0
            if near_obstacle:
                if any(
                    self._fraction_inside(rect, table) > self.MIN_TABLE_RULING_OVERLAP
                    for table in table_rects
                ):
                    continue
                if any(rect.contains(text) for text in chain(caption_rects, paragraph_rects)):
                    continue
                if any(self._fraction_inside(rect, frame) > 0.5 for frame in caption_frames):
                    continue
                if min(rect.width, rect.height) < self.MAX_HAIRLINE_WIDTH and any(
                    self._is_beside(rect, caption)
                    and self._gap_between(rect, caption) <= self.FIGURE_GRAPHICS_GAP
                    for caption in caption_rects
                ):
                    continue
                if any(
                    self._fraction_inside(rect, caption) > 0.5 for caption in caption_rects
                ):
                    continue
            # Before accepting or trimming a candidate, check page furniture:
            # a sidebar can join a plot, and a margin rule can outbid it.
            if not self.header_rect.is_empty and rect.y1 <= self.header_rect.y1 + self.MARGIN:
                continue
            if not self.footer_rect.is_empty and rect.y0 >= self.footer_rect.y0 - self.MARGIN:
                continue
            if furniture_key is not None and self._is_graphic_furniture(furniture_key):
                continue
            if not near_obstacle:
                result.append(rect)
                continue
            # A rule spanning just the caption can be shorter than a page rule.
            if max(rect.height, stroke_width) < self.MAX_HAIRLINE_WIDTH and any(
                0 <= rect.y0 - caption.y1 <= self.FIGURE_GRAPHICS_GAP
                and abs(rect.x0 - caption.x0) <= self.MARGIN
                and abs(rect.x1 - caption.x1) <= self.MARGIN
                for caption in caption_rects
            ):
                possible_separators.add(len(result))
            for caption in caption_rects:
                if not rect.intersects(caption):
                    continue
                if rect.y0 + rect.y1 < caption.y0 + caption.y1:
                    rect.y1 = min(rect.y1, caption.y0)
                else:
                    rect.y0 = max(rect.y0, caption.y1)
            result.append(rect)

        if not possible_separators:
            return result
        # Keep a possible axis only if another surviving graphic is within
        # reach. Discarded page furniture and text labels cannot anchor it.
        return [
            rect for i, rect in enumerate(result)
            if i not in possible_separators or any(
                other is not rect and self._gap_between(rect, other) <= self.FIGURE_GRAPHICS_GAP
                for other in result
            )
        ]

    def _column_gutter_middle(self, page_no: int) -> float | None:
        """
        Internal method to locate the middle of the column gutter of a page.

        Parameters
        ----------
        page_no : int
            Page number (0-indexed).

        Returns
        -------
        float | None
            Middle of the gap between the right edge of the left column and
            the left edge of the right column, or None unless the document is
            set in two columns and the page carries paragraphs in both.
        """

        if self.columns_number != 2:
            return None
        page_width = cast(Rect, self._page(page_no).rect).width
        paragraph_rects = self.get_paragraph_rects(page_no, copy_rects=False)
        left_columns_x1 = [rect.x1 for rect in paragraph_rects if rect.x1 < page_width * 0.6]
        right_columns_x0 = [rect.x0 for rect in paragraph_rects if rect.x0 > page_width * 0.4]
        if not left_columns_x1 or not right_columns_x0:
            return None
        return (max(left_columns_x1) + min(right_columns_x0)) / 2

    def _is_figure_label(
        self,
        block: TextBlockPDF,
        caption_rects: Sequence[Rect],
        paragraph_rects: Sequence[Rect],
    ) -> bool:
        """
        Internal method to tell whether a text block could be set in a figure.

        Axis labels, legends and panel letters are short: running text is not,
        and neither is text belonging to a paragraph or a caption, nor the page
        furniture — a running head can be merged with what follows it into one
        block reaching below the header band. An axis title can be as long as a
        line of running text, but it is a single line set in a typeface other
        than the body's.

        Parameters
        ----------
        block : TextBlockPDF
            Block to check.
        caption_rects : Sequence[Rect]
            Figure and table captions of the page.
        paragraph_rects : Sequence[Rect]
            Paragraphs of the page.

        Returns
        -------
        bool
            Whether the block can be a label of a figure.
        """

        rect = block.rect
        if self._is_prose(block) and (
            len(block.lines) > 1 or self._is_body_text(block)
        ):
            return False
        if rect.intersects(self.header_rect) or rect.intersects(self.footer_rect):
            return False
        if self._is_running_matter(rect):
            return False
        if any(rect.intersects(caption) for caption in caption_rects):
            return False
        return not any(
            self._fraction_inside(rect, paragraph) > 0.5 for paragraph in paragraph_rects
        )

    def _merge_clusters(
        self, bounds: list[Rect], *, caption_rects: Sequence[Rect] = (),
    ) -> list[Rect]:
        """
        Merge clusters lying within `FIGURE_GRAPHICS_GAP` of each other.

        Parameters
        ----------
        bounds : list[Rect]
            Graphic or cluster bounds, including zero-area paths.
        caption_rects : Sequence[Rect]
            Captions to protect when merging clusters brought together by labels.
            Leave empty for the initial graphics-only merger.

        Returns
        -------
        list[Rect]
            The remaining bounds after all eligible merges.
        """

        merged = True
        while merged:
            merged = False
            kept: list[Rect] = []
            for rect in sorted(bounds, key=lambda r: (r.y0, r.x0)):
                for i, other in enumerate(kept):
                    if self._gap_between(other, rect) > self.FIGURE_GRAPHICS_GAP:
                        continue
                    span = self._span(other, rect)
                    if caption_rects and any(
                        self._expands_into_caption(other, span, caption, second=rect)
                        for caption in caption_rects
                    ):
                        continue
                    kept[i] = span
                    merged = True
                    break
                else:
                    kept.append(rect)
            bounds = kept
        return bounds

    @classmethod
    def _expands_into_caption(
        cls, reach: Rect, span: Rect, caption: Rect, *, second: Rect | None = None,
    ) -> bool:
        """Tell whether a label attachment or resulting merge adds caption overlap.

        Parameters
        ----------
        reach : Rect
            Cluster bounds before attaching the label.
        span : Rect
            Bounds enclosing the cluster and the proposed label or second cluster.
        caption : Rect
            Caption that the expanded cluster could cover.
        second : Rect | None
            Other existing bounds if this is a merge rather than a label attachment.

        Returns
        -------
        bool
            Whether the expanded cluster overlaps the caption beyond the font-box
            tolerance on both axes and covers caption area outside the old bounds.
        """
        left, right = max(span.x0, caption.x0), min(span.x1, caption.x1)
        if right - left <= cls.MAX_CAPTION_FIGURE_OVERLAP:
            return False
        top, bottom = max(span.y0, caption.y0), min(span.y1, caption.y1)
        if bottom - top <= cls.MAX_CAPTION_FIGURE_OVERLAP or (
            reach.x0 <= left <= right <= reach.x1 and reach.y0 <= top <= bottom <= reach.y1
        ):
            return False
        if second is None:
            return True
        # A merge may leave the overlap unchanged even when neither input
        # covers it alone. Compare with their union, not the bounding rectangle.
        overlap = Rect(left, top, right, bottom)
        first_part, second_part = reach & overlap, second & overlap
        covered = first_part.get_area() + second_part.get_area() - (first_part & second_part).get_area()
        return not isclose(covered, overlap.get_area())

    def _get_figure_clusters_from_page(
        self, page_no: int
    ) -> tuple[FigureClusterPDF, ...]:
        """
        Internal method to group the graphics of a page into clusters.

        Graphics (see `_get_figure_graphics`) lying within `FIGURE_GRAPHICS_GAP`
        of each other are one cluster. A cluster then takes in individual lines
        of text set within `FIGURE_LABEL_GAP` of it whose block can be a label
        (see `_is_figure_label`). A PDF text block can group panel letters from
        neighbouring figures: its empty span between lines must not join them.
        Lines belonging to detected tables are also left out: a row of cells
        can stretch across the page and pull a one-column figure into the
        opposite column. The cluster also skips text in the body font above it
        (a section heading), text across the gutter from a one-column cluster,
        and text that would expand the cluster into a caption. A nearby
        equation can sit just off the corner of the artwork, so the text alone
        can clear the caption while the enlarged crop does not. Clusters too
        small to be a figure are dropped.

        Parameters
        ----------
        page_no : int
            Page number (0-indexed).

        Returns
        -------
        tuple[FigureClusterPDF, ...]
            Clusters of the page.
        """

        caption_rects = [
            *self.get_figure_caption_rects(page_no, copy_rects=False),
            *self.get_table_caption_rects(page_no, copy_rects=False),
        ]
        paragraph_rects = self.get_paragraph_rects(page_no, copy_rects=False)
        bounds = self._merge_clusters(
            self._get_figure_graphics(page_no, caption_rects, paragraph_rects)
        )

        gutter = self._column_gutter_middle(page_no)
        table_rects = self.get_table_rects(page_no, copy_rects=False)
        labels = [
            (block, line)
            for block in self._text_cache[page_no]
            if self._is_figure_label(block, caption_rects, paragraph_rects)
            for line in block.lines
            if not any(
                self._fraction_inside(line.rect, table) > 0.5 for table in table_rects
            )
        ]
        # Protect the printed spans in each row, not empty corners of a tall
        # caption rectangle or of a space extracted across the column gutter.
        caption_lines = [
            rect for kind in ("_figure_captions", "_table_captions")
            for rect in self._get_rects_by_type(kind, page_no, copy_rects=False, caption_lines=True)
        ] if labels else []
        # A label can bring a cluster within reach of the next label, or of
        # another cluster: a few rounds settle it.
        for _ in range(3):
            added = False
            for block, line in labels:
                rect = line.rect
                for i, reach in enumerate(bounds):
                    if reach.contains(rect):
                        break
                    gap_limit = self.FIGURE_LABEL_GAP
                    # A rotated y-axis title may sit more than 15 pt outside the
                    # tick labels. Allow 1.5 line heights only beside the plot.
                    if line.dir[0] == 0 and reach.y0 <= rect.y0 and rect.y1 <= reach.y1:
                        gap_limit = max(gap_limit, 1.5 * rect.width)
                    if self._gap_between(reach, rect) > gap_limit:
                        continue
                    if self._across_column_gutter(reach, rect, gutter):
                        continue
                    if self._is_body_text(block) and rect.y1 <= reach.y0:
                        continue
                    span = self._span(reach, rect)
                    # Test the crop, not just the candidate text. An existing
                    # overlap must not prevent a label growing the opposite edge.
                    if any(self._expands_into_caption(reach, span, c) for c in caption_lines):
                        continue
                    bounds[i] = span
                    added = True
                    break
            if not added:
                break
            bounds = self._merge_clusters(bounds, caption_rects=caption_lines)

        result: list[FigureClusterPDF] = []
        for reach in bounds:
            if max(reach.width, reach.height) < self.MIN_FIGURE_SIDE:
                continue
            if min(reach.width, reach.height) < self.MAX_HAIRLINE_WIDTH:
                continue
            # Only the surviving clusters need a separate, mutable crop.
            # Start it at full reach so it includes zero-area axes and borders.
            result.append(FigureClusterPDF(reach=reach, rect=copy(reach)))
        return tuple(result)

    def _max_caption_distance(self, figure_rect: Rect, caption_rect: Rect) -> float:
        """
        Internal method to measure how far from a figure its caption may stand.

        A caption set above or below its figure is as far from it as
        `MAX_FIGURE_CAPTION_GAP` allows. Set beside it, the caption shares its
        row with the figure, and publishers park it in a column of its own:
        BMC sets every caption in a narrow column left of a figure filling the
        rest of the text width, which leaves nearly half the row blank between
        them. What lies there belongs to the layout rather than to the distance
        the pairing is weighed by, so the row is the limit instead.

        Parameters
        ----------
        figure_rect : Rect
            Rectangle of the figure.
        caption_rect : Rect
            Rectangle of the caption.

        Returns
        -------
        float
            The widest distance, in points, `_caption_distance` may report for
            the pair.
        """

        if not self._is_beside(figure_rect, caption_rect):
            return self.MAX_FIGURE_CAPTION_GAP
        # `_caption_distance` weighs the distance of a side caption, so the row
        # has to be weighed the same way for the two to be comparable.
        return max(
            self.MAX_FIGURE_CAPTION_GAP,
            float(self.paragraph_width.mean) * self.SIDE_CAPTION_WEIGHT,
        )

    def _caption_distance(self, figure_rect: Rect, caption_rect: Rect) -> float | None:
        """
        Internal method to measure how far a caption is from a figure it could belong to.

        Parameters
        ----------
        figure_rect : Rect
            Rectangle of the figure.
        caption_rect : Rect
            Rectangle of the caption.

        Returns
        -------
        float | None
            The blank space between them, weighted by how often a caption is set
            that way round (see `CAPTION_ABOVE_FIGURE_WEIGHT`,
            `SIDE_CAPTION_WEIGHT`), or None if the caption is neither above,
            below nor beside the figure.
        """

        overlaps_horizontally = min(figure_rect.x1, caption_rect.x1) > max(
            figure_rect.x0, caption_rect.x0
        )
        if overlaps_horizontally:
            if figure_rect.y1 <= caption_rect.y0 + self.MAX_CAPTION_FIGURE_OVERLAP:
                return max(caption_rect.y0 - figure_rect.y1, 0.0)
            if figure_rect.y0 >= caption_rect.y1 - self.MAX_CAPTION_FIGURE_OVERLAP:
                return (
                    max(figure_rect.y0 - caption_rect.y1, 0.0)
                    * self.CAPTION_ABOVE_FIGURE_WEIGHT
                )
        if self._is_beside(figure_rect, caption_rect):
            return (
                max(caption_rect.x0 - figure_rect.x1, figure_rect.x0 - caption_rect.x1, 0.0)
                * self.SIDE_CAPTION_WEIGHT
            )
        return None

    @staticmethod
    def _is_beside(figure_rect: Rect, caption_rect: Rect) -> bool:
        """
        Internal method to tell whether a caption is set beside a figure.

        Parameters
        ----------
        figure_rect : Rect
            Rectangle of the figure.
        caption_rect : Rect
            Rectangle of the caption.

        Returns
        -------
        bool
            Whether the two share most of the height of the shorter one.
        """

        shared_height = min(figure_rect.y1, caption_rect.y1) - max(
            figure_rect.y0, caption_rect.y0
        )
        return shared_height > 0.5 * min(figure_rect.height, caption_rect.height)

    @staticmethod
    def _across_column_gutter(rect: Rect, other: Rect, gutter: float | None) -> bool:
        """
        Internal method to tell whether two rectangles sit in different columns.

        Parameters
        ----------
        rect : Rect
            One rectangle.
        other : Rect
            The other rectangle.
        gutter : float | None
            Middle of the column gutter (see `_column_gutter_middle`), or None
            when the page is not set in two columns.

        Returns
        -------
        bool
            Whether `rect` lies in one column and `other` in the other one. An
            element running across the gutter is in neither column alone, so it
            is never across from anything.
        """

        if gutter is None or rect.x0 < gutter < rect.x1:
            return False
        return (rect.x1 <= gutter) != (other.x0 + other.x1 <= 2 * gutter)

    def _has_side_caption_marker(
        self, page_no: int, figure: Rect, caption: FigureCaptionPDF
    ) -> bool:
        """
        Check for a directional glyph beside the caption opening.

        A triangle or arrow in the gutter can explicitly point from a caption
        to a figure in the next column. It must be between the pair and close
        to the caption, not a symbol anywhere in the facing column. Use its
        baseline to locate the row: a symbol font can have a much taller box
        than the glyph it draws.

        Parameters
        ----------
        page_no : int
            Page holding both the caption and the figure.
        figure : Rect
            Bounds of the candidate graphics cluster.
        caption : FigureCaptionPDF
            Caption to test for a marker.

        Returns
        -------
        bool
            Whether a nearby glyph points at the figure beside the caption.
        """

        rect = caption.rect
        if not self._is_beside(figure, rect):
            return False
        if rect.x1 <= figure.x0:
            left, right, edge = rect.x1, figure.x0, rect.x1
            markers = ("▸", "▶", "►", "→")
        elif figure.x1 <= rect.x0:
            left, right, edge = figure.x1, rect.x0, rect.x0
            markers = ("◂", "◀", "◄", "←")
        else:
            return False

        em = caption.font_props[-1]
        top = max(figure.y0, rect.y0)
        bottom = min(figure.y1, rect.y1, rect.y0 + 2 * em)
        return any(
            span.alpha > 0
            and span.text.strip() in markers
            and top <= span.origin[1] <= bottom
            and left <= (x := (span.rect.x0 + span.rect.x1) / 2) <= right
            and abs(x - edge) <= em
            for block in self._text_cache[page_no]
            for line in block.lines
            for span in line.spans
        )

    @staticmethod
    def _is_separated(
        rect: Rect, other: Rect, obstacles: Iterable[Rect], *, same_row: bool = False
    ) -> bool:
        """
        Internal method to tell whether text stands between two rectangles.

        Parameters
        ----------
        rect : Rect
            One rectangle.
        other : Rect
            The other rectangle.
        obstacles : Iterable[Rect]
            Paragraphs and captions that can stand between them.
        same_row : bool, optional
            Only check the shared row of a marked side caption and its figure.
            Text below a short caption next to a tall figure is not between them.

        Returns
        -------
        bool
            Whether most of an obstacle touching neither lies in the area
            spanning both.
        """

        span = ArticlePDF._span(rect, other)
        if same_row:
            span.y0 = max(rect.y0, other.y0)
            span.y1 = min(rect.y1, other.y1)
        for obstacle in obstacles:
            if obstacle.intersects(rect) or obstacle.intersects(other):
                continue
            if ArticlePDF._fraction_inside(obstacle, span) > 0.5:
                return True
        return False

    def _within_figure_panel_gap(self, rect: Rect, other: Rect, caption: Rect) -> bool:
        """Tell whether two panels are close enough to belong to one figure.

        The absolute gap handles panels in any arrangement. Large plots in
        one row can be spaced further apart: allow up to half the narrower
        panel's width when they share most of the shorter panel's height and
        both sit above or both below the caption. Text and other figures are
        checked separately by the caller.

        Parameters
        ----------
        rect : Rect
            Bounds of the figure so far.
        other : Rect
            Bounds of an unclaimed graphics cluster.
        caption : Rect
            Caption of the figure.

        Returns
        -------
        bool
            Whether the absolute or scale-aware spacing limit is met.
        """
        gap = self._gap_between(rect, other)
        if gap <= self.MAX_FIGURE_PANEL_GAP:
            return True
        shared_height = min(rect.y1, other.y1) - max(rect.y0, other.y0)
        same_side = (
            max(rect.y1, other.y1) <= caption.y0 + self.MAX_CAPTION_FIGURE_OVERLAP
            or min(rect.y0, other.y0) >= caption.y1 - self.MAX_CAPTION_FIGURE_OVERLAP
        )
        return (
            same_side
            and shared_height > 0.5 * min(rect.height, other.height)
            and gap <= self.MAX_FIGURE_PANEL_GAP_RATIO * min(rect.width, other.width)
        )

    def _match_figures_on_page(self, page_no: int) -> dict[int, Rect]:
        """
        Internal method to pair the figure captions of a page with its graphics.

        Every caption takes a cluster of graphics above, below or beside it
        (see `_caption_distance`) that no paragraph or caption separates from
        it. The pairs are chosen together rather than nearest first: as many
        captions as possible get a figure, and among those pairings the one
        with the least distance in total wins. A caption set between two
        figures lies nearer to the figure it does not belong to often enough —
        the next figure starts right under it — and taking the nearest would
        leave the other caption with none. Each figure then takes in the clusters no
        caption claimed that lie within the absolute or scale-aware panel gap
        (see `_within_figure_panel_gap`), without taking graphics across the
        gutter from both its figure and caption or covering text, other figures
        or page furniture. A caption whose figure sits at the foot of the
        previous page takes part in neither.

        Parameters
        ----------
        page_no : int
            Page number (0-indexed).

        Returns
        -------
        dict[int, Rect]
            Figure rectangles keyed by the index of their caption among the
            figure captions of the page. A caption no cluster answers to is left
            out.
        """

        captions = self._figure_captions_cache[page_no]
        if not captions:
            # No local match. A figure captioned on the next page is bounded
            # separately by _figure_rect_on_previous_page, without these clusters.
            return {}
        clusters = self._figure_clusters_cache[page_no]
        gutter = self._column_gutter_middle(page_no)
        obstacles = [
            *self.get_paragraph_rects(page_no, copy_rects=False),
            *self.get_figure_caption_rects(page_no, copy_rects=False),
            *self.get_table_caption_rects(page_no, copy_rects=False),
        ]

        # A pair that cannot be made costs more than every pair that can put
        # together, so that as many captions as possible find a figure before
        # the distances are weighed at all. `_caption_distance` reports no more
        # than the widest gap a pair may stand apart, which is the row width
        # for a side caption and `MAX_FIGURE_CAPTION_GAP` for the others.
        unmatched = (len(captions) + 1) * max(
            self.MAX_FIGURE_CAPTION_GAP,
            float(self.paragraph_width.mean) * self.SIDE_CAPTION_WEIGHT,
        )
        costs = np.full((len(captions), len(clusters)), unmatched)
        for caption_index, caption in enumerate(captions):
            if caption.raster_figure_rect is not None:
                continue
            if self._figure_rect_on_previous_page(page_no, caption) is not None:
                continue
            marker = self._is_continuation_marker(caption)
            for cluster_index, cluster in enumerate(clusters):
                distance = self._caption_distance(cluster.reach, caption.rect)
                # A short continuation marker at the column margin may sit
                # below a centered plot without overlapping it horizontally.
                if (distance is None and marker
                        and 0 <= caption.rect.y0 - cluster.reach.y1 <= caption.rect.height):
                    offset = self._gap_between(cluster.reach, caption.rect)
                    if offset <= caption.rect.width:
                        distance = offset
                if (
                    distance is None
                    or distance > self._max_caption_distance(cluster.reach, caption.rect)
                ):
                    continue
                # A caption takes the figure in its own column unless a marker
                # explicitly points to the figure beside it in the next column.
                across_gutter = self._across_column_gutter(
                    cluster.reach, caption.rect, gutter
                )
                if across_gutter and not self._has_side_caption_marker(
                    page_no, cluster.reach, caption
                ):
                    continue
                if self._is_separated(
                    cluster.reach, caption.rect, obstacles, same_row=across_gutter
                ):
                    continue
                costs[caption_index, cluster_index] = distance

        # The caption and figure are parts of one image, so the match is
        # already known. The source image itself (containing a caption) was
        # excluded from the ordinary graphics candidates.
        figures = {
            index: FigureClusterPDF(copy(rect), copy(rect))
            for index, caption in enumerate(captions)
            if (rect := caption.raster_figure_rect) is not None
        }
        claimed: set[int] = set()
        for caption_index, cluster_index in zip(*linear_sum_assignment(costs)):
            if costs[caption_index, cluster_index] >= unmatched:
                continue
            cluster = clusters[cluster_index]
            figures[int(caption_index)] = FigureClusterPDF(
                reach=copy(cluster.reach), rect=copy(cluster.rect)
            )
            claimed.add(int(cluster_index))

        grown = True
        while grown:
            grown = False
            for cluster_index, cluster in enumerate(clusters):
                if cluster_index in claimed:
                    continue
                if cluster.reach.intersects(self.header_rect) or cluster.reach.intersects(
                    self.footer_rect
                ):
                    continue
                nearest: tuple[float, int] | None = None
                for caption_index, figure in figures.items():
                    if captions[caption_index].raster_figure_rect is not None:
                        continue
                    caption_rect = captions[caption_index].rect
                    if self._across_column_gutter(
                        figure.reach, cluster.reach, gutter
                    ) and self._across_column_gutter(caption_rect, cluster.reach, gutter):
                        continue
                    gap = self._gap_between(figure.reach, cluster.reach)
                    if not self._within_figure_panel_gap(
                        figure.reach, cluster.reach, caption_rect
                    ):
                        continue
                    span = self._span(figure.reach, cluster.reach)
                    if any(
                        self._fraction_inside(obstacle, span) > self.MAX_FIGURE_TEXT_OVERLAP
                        for obstacle in obstacles
                    ):
                        continue
                    if any(
                        other is not figure and span.intersects(other.reach)
                        for other in figures.values()
                    ):
                        continue
                    if nearest is None or gap < nearest[0]:
                        nearest = (gap, caption_index)
                if nearest is not None:
                    figure = figures[nearest[1]]
                    figure.reach = self._span(figure.reach, cluster.reach)
                    figure.rect.include_rect(cluster.rect)
                    claimed.add(cluster_index)
                    grown = True

        return {index: figure.rect for index, figure in figures.items()}

    def _panel_marks_on_page(self, page_no: int) -> tuple[list[PanelMark], list[PanelMark]]:
        """Separate explicit panel letters from bare letters (which can also be axis units)."""
        parenthesized: list[PanelMark] = []
        bare: list[PanelMark] = []
        for block in self._text_cache[page_no]:
            for line in block.lines:
                text = line.text.strip()
                if re.fullmatch(r"\([A-Za-z]\)|[A-Za-z]", text) and line.rotation == 0:
                    marks = bare if len(text) == 1 else parenthesized
                    marks.append((text.strip("()").lower(), line.rect))
        return parenthesized, bare

    def _split_barriers(self, page_no: int) -> list[Rect]:
        """Collect assigned content which a cross-page figure cannot cross or claim."""
        return [*self.get_paragraph_rects(page_no, copy_rects=False),
                *self.get_table_rects(page_no, copy_rects=False),
                *self.get_table_caption_rects(page_no, copy_rects=False),
                *self.get_figure_caption_rects(page_no, copy_rects=False),
                *(f.rect for f in self._local_figures_cache[page_no])]

    def _split_figure(self, page_no: int) -> tuple[int, Rect] | None:
        """Find an unclaimed panel sequence continued by a leading figure on this page.

        Parameters
        ----------
        page_no : int
            Candidate anchor page (zero-based). Only the adjacent boundary is examined.

        Returns
        -------
        tuple[int, Rect] | None
            Local caption index and preceding page crop, if ownership is unambiguous.
        """
        for idx in range(len(self._figure_captions_cache[page_no])):
            crop = self._split_crop(page_no, idx)
            if crop is not None:
                return idx, crop
        return None

    def _split_from_native_marks(self, page_no: int) -> tuple[int, Rect] | None:
        """Prefer readable panel letters over a split inferred from raster geometry."""
        prev = page_no - 1
        for style, marks in enumerate(self._panel_marks[page_no]):
            if not any(letter != "a" for letter, _ in marks):
                continue
            previous_marks = self._panel_marks[prev][style]
            if any(letter == "a" for letter, _ in previous_marks):
                split = self._split_from_marks(page_no, previous_marks, marks)
                if split is not None:
                    if style:  # Bare axis letters must not override explicit panel marks.
                        idx, crop = split
                        anchor = self._figure_matches_cache[page_no][idx]
                        if (any(crop.contains(r) for _, r in self._panel_marks[prev][0])
                                or any(anchor.contains(r) for _, r in self._panel_marks[page_no][0])):
                            continue
                    return split
        return None

    @classmethod
    def _above_split_caption(cls, rect: Rect, caption: FigureCaptionPDF) -> bool:
        """Only an above-caption crop can be the final row at a page break."""
        return rect.y1 <= caption.rect.y0 + cls.MARGIN

    def _split_raster_row(self, key: tuple[int, int]) -> Rect | None:
        """Check just the selected legend for two equal rows of raster panels."""
        page_no, idx = key
        caption = self._figure_captions_cache[page_no][idx]
        columns = raster_row_size(caption.text)
        # The row and boundary tests below use unrotated page coordinates.
        if not columns or self._page(page_no).rotation or len(self._images_cache[page_no]) < columns:
            return None
        rect = self._figure_matches_cache[page_no].get(idx)
        if rect is None or not self._above_split_caption(rect, caption):
            return None
        after = self._raster_row_panels(page_no, rect, columns)
        if not after or self._page(page_no - 1).rotation or len(self._images_cache[page_no - 1]) < columns:
            return None
        tail = self._unclaimed_split_tail(page_no, rect)
        if tail is None:
            return None
        _, crop = tail
        before = self._raster_row_panels(page_no - 1, crop, columns)
        return crop if aligned_panel_columns(before, after, tolerance=2 * self.MARGIN) else None

    def _raster_row_panels(self, page_no: int, crop: Rect, count: int) -> list[Rect]:
        """Return the individual images only if they account for the entire crop."""
        images = list(self._figure_image_rects(page_no, crop.intersects))
        if len(images) != count:
            return []
        row = ordered_panel_row(images, tolerance=2 * self.MARGIN)
        if not row:
            return []
        bounds = Rect()
        for image in row:
            bounds.include_rect(image)
        if (bounds != crop or any(crop.intersects(b.rect) for b in self._text_cache[page_no])
                or self._has_visible_drawing(page_no, crop, ignore_furniture=True)):
            return []
        return row

    def _split_from_marks(
        self, page_no: int, previous_marks: Sequence[PanelMark], marks: Sequence[PanelMark],
    ) -> tuple[int, Rect] | None:
        """Test an adjacent boundary using one panel-letter style throughout."""
        for idx, rect in self._figure_matches_cache[page_no].items():
            if not self._above_split_caption(rect, self._figure_captions_cache[page_no][idx]):
                continue
            inside = [(letter, box) for letter, box in marks if rect.contains(box)]
            if not inside or any(letter == "a" for letter, _ in inside):
                continue
            tail = self._unclaimed_split_tail(page_no, rect)
            if tail is None:
                continue
            trailing, crop = tail
            groups = [[mark for mark in previous_marks if cluster.contains(mark[1])]
                      for cluster in trailing]
            if all(groups) and continues_panel_sequence([m for group in groups for m in group], inside):
                return idx, crop
        return None

    def _unclaimed_split_tail(self, page_no: int, rect: Rect) -> tuple[list[Rect], Rect] | None:
        """Find trailing unclaimed clusters opposite a unique, unobstructed leading crop."""
        prev = page_no - 1
        if (sum(r == rect for r in self._figure_matches_cache[page_no].values()) != 1
                or any(b != rect and b.y0 < rect.y1 for b in self._split_barriers(page_no))
                or any(c.rect.y0 < rect.y1 and not rect.contains(c.rect)
                       for c in self._figure_clusters_cache[page_no])
                or self._has_outside_panel_text(page_no, [rect], top=-inf, bottom=rect.y1)):
            return None

        boundary = max((r.y1 for r in self._split_barriers(prev)), default=-inf)
        trailing = [c.rect for c in self._figure_clusters_cache[prev] if c.rect.y0 >= boundary]
        if not trailing:
            return None
        crop = Rect()
        for cluster in trailing:
            crop.include_rect(cluster)
        if (self._has_outside_panel_text(prev, trailing, top=crop.y0, bottom=inf)
                or any(c.rect.y0 < boundary and c.rect.intersects(crop)
                       for c in self._figure_clusters_cache[prev])):
            return None
        return trailing, crop

    def _has_outside_panel_text(
        self, page_no: int, parts: list[Rect], *, top: float, bottom: float
    ) -> bool:
        """Check the proposed run to the page break for text outside its panels."""
        return any(
            top < line.rect.y1 and line.rect.y0 < bottom
            and not any(part.contains(line.rect) for part in parts)
            # A centered folio widens at page 10 and stops matching the
            # repeated text rectangle, but is still in the running band.
            and not (line.text.strip().isdecimal() and (
                line.rect.intersects(self.footer_rect) or line.rect.intersects(self.header_rect)
            ))
            for block in self._text_cache[page_no] if not self._is_running_matter(block.rect)
            for line in block.lines
        )

    def _caption_indices_on_page(self, page_no: int) -> dict[str, int]:
        """Index labels once per candidate page; -1 marks an ambiguous label."""
        indices: dict[str, int] = {}
        for i, caption in enumerate(self._figure_captions_cache[page_no]):
            indices[caption.label] = -1 if caption.label in indices else i
        return indices

    @classmethod
    def _is_continuation_marker(cls, caption: FigureCaptionPDF) -> bool:
        """A short printed marker, not a full legend mentioning a continuation."""
        return cls._CONTINUED_CAPTION.fullmatch(caption.text.strip()) is not None

    def _marker_labels_on_page(self, page_no: int) -> dict[str, None]:
        """Index marker labels in reading order without indexing ordinary captions."""
        return dict.fromkeys(c.label for c in self._figure_captions_cache[page_no]
                             if self._is_continuation_marker(c))

    def _marker_anchor(self, page_no: int, label: str) -> int | None:
        """Find the unique full legend bordering this uninterrupted run of markers.

        Parameters
        ----------
        page_no : int
            Physical page with an unambiguous marker for the label.
        label : str
            Figure label shared by the markers and the full legend.

        Returns
        -------
        int | None
            Full legend's page, or None for a missing or ambiguous owner.
        """
        key = page_no, label
        if key not in self._marker_anchors:
            markers = [page_no]
            anchors = []
            ambiguous = False
            for step in (-1, 1):
                n = page_no + step
                while 0 <= n < self.file.page_count:
                    idx = self._caption_indices[n].get(label)
                    if idx is None:
                        break
                    if idx < 0:  # Two contenders on this boundary, not an absent label.
                        ambiguous = True
                        break
                    caption = self._figure_captions_cache[n][idx]
                    if not self._is_continuation_marker(caption):
                        anchors.append(n)
                        break
                    markers.append(n)
                    n += step
            owner = anchors[0] if not ambiguous and len(anchors) == 1 else None
            self._marker_anchors.update(((n, label), owner) for n in markers)
        return self._marker_anchors[key]

    def _continued_parts_on_page(self, page_no: int) -> dict[str, tuple[int, Rect]]:
        """Resolve only the matched page crops between a marker and its full legend.

        Parameters
        ----------
        page_no : int
            Physical page on which to look for continuation markers.

        Returns
        -------
        dict[str, tuple[int, Rect]]
            Owning page and crop on this page, by figure label.
        """
        return {label: part for label in self._marker_labels[page_no]
                if (part := self._marker_part(page_no, label)) is not None}

    def _marker_part(self, page_no: int, label: str) -> tuple[int, Rect] | None:
        """Resolve one label without matching unrelated figures on neighboring pages."""
        if label not in self._marker_labels[page_no] or self._caption_indices[page_no][label] < 0:
            return None
        owner = self._marker_anchor(page_no, label)
        if owner is None:
            return None
        step = 1 if page_no > owner else -1
        # Start at the nearest known boundary. A missing graphics match
        # breaks the chain even when all the printed labels agree.
        n = page_no
        while n != owner and (n, label) not in self._linked_markers:
            n -= step
        linked = (self._caption_indices[n][label] in self._figure_matches_cache[n]
                  if n == owner else self._linked_markers[n, label] is not None)
        for n in range(n + step, page_no + step, step):
            rect = self._figure_matches_cache[n].get(self._caption_indices[n][label]) if linked else None
            linked = rect is not None
            self._linked_markers[n, label] = (owner, copy(rect)) if rect is not None else None
        return self._linked_markers[page_no, label]

    def _marker_crops(self, pages: range, owner: int, label: str) -> Iterator[tuple[int, Rect]]:
        """Yield consecutive crops belonging to this figure, starting nearest the owner."""
        for n in pages:
            part = self._marker_part(n, label)
            if part is None or part[0] != owner:
                break
            # A marker can itself caption a panel sequence split at the
            # previous page break. Keep both in the direction of this walk.
            split = self._split_crop(n, self._caption_indices[n][label])
            if split is not None and n > owner:
                yield n - 1, split
            yield n, part[1]
            if split is not None and n < owner:
                yield n - 1, split

    def _split_crop(self, page_no: int, idx: int) -> Rect | None:
        """Resolve the page-wide native winner before probing one caption's raster split."""
        if page_no == 0:
            return None
        native = self._native_splits[page_no]
        if native is not None:
            return native[1] if native[0] == idx else None
        return self._raster_splits[page_no, idx]

    def _page_figures(
        self, page_no: int, figure_label: str | None = None, *, clip: Rect | None = None,
        publish: bool = True,
    ) -> tuple[FigurePDF, ...]:
        """Resolve only selected figures; physical marks need no assembly of unpublished parts."""
        captions = self._figure_captions_cache[page_no]
        if (figure_label is not None and page_no not in self._local_figures_cache
                and not any(c.label == figure_label for c in chain(
                    captions, self._figure_captions_cache.get(page_no + 1, ())
                ))):
            return ()  # No local or carried caption; no need to match graphics here.
        local = {id(c): i for i, c in enumerate(captions)}
        result = []
        for raw in self._local_figures_cache[page_no]:
            published = self._published_parts.get(id(raw))
            figure = published[0] if published else raw
            label = figure.caption.label
            if ((figure_label is not None and label != figure_label)
                    or (clip is not None and not clip.contains(figure.rect))):
                continue
            if published is None:
                if id(figure.caption) in local:  # Not a caption carried to the next page.
                    hidden = (label in self._continued_parts[page_no] if figure_label is None and clip is None
                              else self._marker_part(page_no, label) is not None)
                    if hidden:
                        continue
                    if publish:
                        before = tuple(self._marker_crops(range(page_no - 1, -1, -1), page_no, label))[::-1]
                        if (split := self._split_crop(page_no, local[id(figure.caption)])) is not None:
                            before += ((page_no - 1, split),)
                        after = tuple(self._marker_crops(range(page_no + 1, self.file.page_count), page_no, label))
                        if before or after:
                            figure = replace(figure, preceding_parts=before, following_parts=after)
                if publish:
                    self._published_parts[id(raw)] = figure, figure.preceding_parts, figure.following_parts
            result.append(figure)
        return tuple(result)

    def _get_figures_from_page(
        self,
        page_no: int,
    ) -> tuple[FigurePDF, ...]:
        """
        Internal method to get the figures of a single page.

        A figure is found from what it is made of: the clusters of graphics on
        the page are paired with the captions next to them (see
        `_match_figures_on_page`), whichever side of the figure the caption is
        set on. A caption no cluster answers to — on a scanned page, or under a
        figure drawn in text — is bounded from the caption instead
        (`_bound_figure_rect`): its lower bound is the caption, its upper bound
        the nearest paragraph, caption, figure or header above it, and its
        sides are narrowed to the caption's column in a two-column document.
        A figure whose caption was carried over to the top of the next page is
        stored on this page, where it is drawn.

        Parameters
        ----------
        page_no : int
            Page number (0-indexed).

        Returns
        -------
        tuple[FigurePDF, ...]
            Figures drawn on the page.
        """

        page = self._page(page_no)
        figure_captions = self._figure_captions_cache[page_no]
        matches = self._figure_matches_cache[page_no]
        matched = {
            index: FigurePDF(copy(rect), figure_captions[index])
            for index, rect in matches.items()
        }

        result: list[FigurePDF] = []
        for index, caption in enumerate(figure_captions):
            if index in matched:
                result.append(matched[index])
                continue
            # The figure was printed at the foot of the previous page, and is
            # bounded there.
            if self._figure_rect_on_previous_page(page_no, caption) is not None:
                continue
            if self.columns_number > 2:
                warn(
                    f"Document {page.parent} page {page.number} has more than 2 columns. "
                    "Only 2 columns are supported for figures bounded from their caption."
                )
                continue

            figure_rect, gutter = self._bound_figure_rect(
                page_no, caption, list(matched.values()), full_width=False
            )
            # A figure narrowed to one column that nevertheless holds an element
            # running across the gutter spans both columns after all — its caption
            # was merely too short to say so. Bound it again as a full-width
            # figure, so that its upper bound clears the paragraphs of both
            # columns rather than of one.
            if gutter is not None and self._crosses_column_gutter(
                page_no, figure_rect, gutter
            ):
                figure_rect, _ = self._bound_figure_rect(
                    page_no, caption, list(matched.values()), full_width=True
                )
            refined = self._refine_figure_rect(page_no, figure_rect)
            if refined is not None:
                result.append(FigurePDF(refined, caption))

        if page_no + 1 < self.file.page_count:
            for caption in self._figure_captions_cache[page_no + 1]:
                prev_page_rect = self._figure_rect_on_previous_page(
                    page_no + 1, caption
                )
                if prev_page_rect is not None:
                    refined = self._refine_figure_rect(page_no, prev_page_rect)
                    if refined is not None:
                        result.append(FigurePDF(refined, caption))
        return tuple(result)

    def _figure_rect_on_previous_page(
        self,
        page_no: int,
        caption: FigureCaptionPDF,
    ) -> Rect | None:
        """
        Bound the figure of a caption that opens its page, if it sits on the page before.

        A word processor that cannot fit a figure together with its caption
        leaves the figure at the foot of one page and carries the caption over
        to the top of the next. Such a caption has nothing above it but the
        running head, and the previous page ends in unclaimed graphics below
        its last paragraph, caption or matched figure. A figure already matched
        to a caption on that page cannot belong to this caption too. A caption
        with graphics beside it is a side caption at the top of its page instead,
        and belongs to them.

        Parameters
        ----------
        page_no : int
            Page number (0-indexed) the caption sits on.
        caption : FigureCaptionPDF
            Caption of the figure.

        Returns
        -------
        Rect | None
            Maximum bounds of the figure on page `page_no - 1`, or None if the
            figure is on the caption's own page.
        """

        if page_no == 0 or caption.raster_figure_rect is not None:
            return None
        if any(
            self._is_beside(cluster.reach, caption.rect)
            for cluster in self._figure_clusters_cache[page_no]
        ):
            return None

        page_rect = cast(Rect, self._page(page_no).rect)
        above_caption = Rect(
            page_rect.x0, self.header_rect.y1, page_rect.x1, caption.rect.y0
        )
        def blocks_carryover(rect: Rect) -> bool:
            return above_caption.contains(rect) and not self._is_running_matter(rect)

        if self._has_element_for_figure(page_no, blocks_carryover):
            return None

        prev_page_no = page_no - 1
        figure_rect = copy(
            cast(Rect, self._page(prev_page_no).rect)
        )
        figure_rect.x0, figure_rect.x1 = self._line_number_gutter(prev_page_no)
        if not self.footer_rect.is_empty:
            figure_rect.y1 = self.footer_rect.y0
        figure_rect.y0 = max(
            (
                rect.y1
                for rect in chain(
                    [self.header_rect],
                    self.get_paragraph_rects(prev_page_no, copy_rects=False),
                    self.get_figure_caption_rects(prev_page_no, copy_rects=False),
                    self.get_table_caption_rects(prev_page_no, copy_rects=False),
                    self.get_table_rects(prev_page_no, copy_rects=False),
                    self._figure_matches_cache[prev_page_no].values(),
                )
            ),
        )
        if figure_rect.is_empty:
            return None
        if next(chain(
            self._figure_drawing_rects(prev_page_no, figure_rect.contains),
            self._figure_image_rects(prev_page_no, figure_rect.contains),
        ), None) is None:
            return None
        return figure_rect

    def _bound_figure_rect(
        self,
        page_no: int,
        caption: FigureCaptionPDF,
        other_figures: Sequence[FigurePDF],
        full_width: bool,
    ) -> tuple[Rect, tuple[float, float] | None]:
        """
        Bound the figure belonging to one caption.

        Parameters
        ----------
        page_no : int
            Page number (0-indexed) the caption sits on.
        caption : FigureCaptionPDF
            Caption of the figure to bound.
        other_figures : Sequence[FigurePDF]
            Figures of the page already bounded from their graphics. Those above
            the caption and over part of its width take part as upper-bound
            candidates.
        full_width : bool
            Bound the figure as spanning every column: neither the upper bound
            nor the sides are restricted to the caption's own column.

        Returns
        -------
        tuple[Rect, tuple[float, float] | None]
            The figure rectangle, and the gutter the sides were narrowed to as
            `(right edge of the left column, left edge of the right column)`.
            The gutter is None whenever the sides were left alone — a
            single-column document, `full_width`, a caption spanning both
            columns, or a page carrying only one column of paragraphs.
        """

        page = self._page(page_no)
        page_width = page.rect.width
        figure_rect = cast(Rect, copy(page.rect))
        figure_rect.x0, figure_rect.x1 = self._line_number_gutter(page_no)

        # Lower boundary
        figure_rect.y1 = caption.rect.y0

        # Upper boundary
        upper_bound_candidates: list[Rect] = []
        paragraphs_above = self.get_paragraph_rects(page_no=page_no, clip=figure_rect)

        # Columns could be shifted horizontaly so that the right boundary of
        # the left column can be located more to the right than half of page width
        # and vice versa
        min_x0_right_col = page_width * 0.4
        max_x1_left_col = page_width * 0.6
        in_left_column = caption.rect.x1 < max_x1_left_col
        in_right_column = caption.rect.x0 > min_x0_right_col
        by_column = self.columns_number > 1 and not full_width

        # if we have two column layout we need to check if figure is
        # located in particular column and if so, check only paragraphs
        # in that column
        if by_column:
            # figure is in right column
            if in_right_column:
                paragraphs_above = [
                    rect for rect in paragraphs_above if rect.x0 > min_x0_right_col
                ]
            # Figure is in left column
            if in_left_column:
                paragraphs_above = [
                    rect for rect in paragraphs_above if rect.x1 < max_x1_left_col
                ]

        if paragraphs_above:
            lowest_paragraph = max(paragraphs_above, key=lambda x: x.y1)
            upper_bound_candidates.append(lowest_paragraph)

        # Search for figure caption above
        other_caption_rects = self.get_figure_caption_rects(page_no, clip=figure_rect)
        if by_column:
            # If figure is in right column, then we don't care
            # about other figures in left column
            if in_right_column:
                other_caption_rects = [
                    rect for rect in other_caption_rects if rect.x0 > min_x0_right_col
                ]
            # Figure is in left column, then we don't care
            # about other figures
            elif in_left_column:
                other_caption_rects = [
                    rect for rect in other_caption_rects if rect.x1 < max_x1_left_col
                ]

        if other_caption_rects:
            lowest_caption = max(other_caption_rects, key=lambda x: x.y1)
            upper_bound_candidates.append(lowest_caption)

        upper_bound_candidates.append(self.header_rect)
        upper_bound_candidates.extend(
            [
                figure.rect
                for figure in other_figures
                if figure.rect.y1 < caption.rect.y0
                and figure.rect.x0 < caption.rect.x1
                and caption.rect.x0 < figure.rect.x1
            ]
        )

        if upper_bound_candidates:
            lowest_bounding_rect = max(upper_bound_candidates, key=lambda x: x.y1)
            figure_rect.y0 = lowest_bounding_rect.y1

        # Side boundaries
        gutter: tuple[float, float] | None = None
        if by_column:
            paragraph_rects = self.get_paragraph_rects(page_no, copy_rects=False)
            left_columns_x1 = [
                rect.x1 for rect in paragraph_rects if rect.x1 < max_x1_left_col
            ]
            right_columns_x0 = [
                rect.x0 for rect in paragraph_rects if rect.x0 > min_x0_right_col
            ]
            narrowed = False

            # Left boundary for figure in right column
            if in_right_column:
                # First try to set it slightly to the right from the most right
                # position of the left column. But left column could be missing
                if left_columns_x1:
                    figure_rect.x0 = max(left_columns_x1) + self.MARGIN
                    narrowed = True
                elif right_columns_x0:
                    figure_rect.x0 = max(right_columns_x0) - self.MARGIN
                    narrowed = True

            # Right boundary for figure in left column
            if in_left_column:
                if right_columns_x0:
                    figure_rect.x1 = min(right_columns_x0) - self.MARGIN
                    narrowed = True
                elif left_columns_x1:
                    figure_rect.x1 = min(left_columns_x1) + self.MARGIN
                    narrowed = True

            if narrowed and left_columns_x1 and right_columns_x0:
                gutter = (max(left_columns_x1), min(right_columns_x0))

        return figure_rect, gutter

    def _crosses_column_gutter(
        self,
        page_no: int,
        figure_rect: Rect,
        gutter: tuple[float, float],
    ) -> bool:
        """
        Check whether anything beside the figure runs across the column gutter.

        The gutter is measured from the paragraphs themselves rather than taken
        as a fraction of the page: the thresholds separating the columns leave a
        fifth of the page between them, and a narrow element parked in that band
        — a panel letter, the rule under it — sits in one column while reading as
        if it spanned both.

        Parameters
        ----------
        page_no : int
            Page number (0-indexed).
        figure_rect : Rect
            Figure rectangle, narrowed to its column. Only its vertical span is
            used: the element that gives the figure away lies outside its sides,
            which is why it was not caught when the sides were set.
        gutter : tuple[float, float]
            Right edge of the left column and left edge of the right column.

        Returns
        -------
        bool
            True if an element of the page crosses the gutter within the
            figure's vertical span.
        """

        gutter_left, gutter_right = gutter

        def crosses(rect: Rect) -> bool:
            # Layout evidence has to span the gutter and not be running matter.
            return (
                rect.y1 > figure_rect.y0 and rect.y0 < figure_rect.y1
                and rect.x0 < gutter_left and rect.x1 > gutter_right
                and not (rect.intersects(self.header_rect) or rect.intersects(self.footer_rect))
                and not self._is_running_matter(rect)
            )

        return self._has_element_for_figure(page_no, crosses)

    def _refine_figure_rect(
        self,
        page_no: int,
        figure_rect: Rect,
    ) -> Rect | None:

        """
        Shrink a figure rectangle to the elements it holds.

        Text set in the body font above every image and drawing of the figure is
        left out: it is document text — a section heading or a short list with
        no paragraph between it and the figure — that the upper bound, drawn at
        the nearest paragraph, failed to exclude. The labels of a figure are
        either set in a typeface of their own or sit among its graphics.

        An image belongs to the figure when most of it lies within `figure_rect`
        and only its top sticks out, not only when all of it does:
        an image placed by a word processor can reach a few points up past the
        heading above it, the bound the rectangle stops at, and would otherwise
        be lost to the figure.

        Parameters
        ----------
        page_no : int
            Page number (0-indexed) the figure sits on.
        figure_rect : Rect
            Maximum bounds of the figure.

        Returns
        -------
        Rect | None
            Bounds of the remaining elements, or `figure_rect` when there is
            nothing to refine (for example a scan). None if the only local
            content was excluded recurring furniture.
        """

        # An image may rise above the top of the figure, never cross its sides
        # or its caption beneath. Drawings must lie wholly within: the rules of
        # a frame or table around figure and caption alike are no part of it.
        top_free_rect = Rect(figure_rect.x0, -inf, figure_rect.x1, figure_rect.y1)

        def holds_image(rect: Rect) -> bool:
            return figure_rect.contains(rect) or (
                top_free_rect.contains(rect)
                and not rect.is_empty
                and self._fraction_inside(rect, figure_rect) >= self.MIN_FIGURE_IMAGE_OVERLAP
            )

        graphics = list(chain(
            self._figure_drawing_rects(page_no, figure_rect.contains),
            self._figure_image_rects(page_no, holds_image),
        ))
        graphics_top = min((rect.y0 for rect in graphics), default=figure_rect.y1)
        graphics_left = min((rect.x0 for rect in graphics), default=figure_rect.x0)
        graphics_right = max((rect.x1 for rect in graphics), default=figure_rect.x1)

        rects: list[Rect] = list(graphics)
        for block in self._text_cache[page_no]:
            if not figure_rect.contains(block.rect):
                continue
            if graphics and self._is_body_text(block):
                if block.rect.y1 <= graphics_top:
                    continue
                # Running text beside the graphics is the column wrapped around
                # a figure wider than one column but narrower than the page.
                beside = (
                    block.rect.x1 <= graphics_left or block.rect.x0 >= graphics_right
                )
                if beside and self._is_prose(block):
                    continue
            rects.append(block.rect)
        if not rects:
            if not any(r.intersects(figure_rect) for r in self._oversized_image_bounds.get(page_no, ())):
                # With no surviving evidence, any otherwise eligible raw graphic
                # was excluded as furniture. Do not box the fallback area just
                # because the caption has a rule or stamp above it.
                if any(figure_rect.contains(d.visible_rect) for d in self._drawings_cache[page_no]) or any(
                    holds_image(image.rect) for image in self._images_cache[page_no]
                ):
                    return None
            return figure_rect
        refined_rect = copy(rects[0])
        for rect in rects:
            refined_rect.include_rect(rect)
        return refined_rect
