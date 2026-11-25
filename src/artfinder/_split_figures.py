"""Panel-letter and layout evidence for a figure split at a page break."""

import re
from collections.abc import Sequence
from string import ascii_lowercase

from pymupdf import Rect

PanelMark = tuple[str, Rect]

# A named panel or list, e.g. "panel E", "panels c, d and f" or "panels e–h".
_NAMED_PANELS = re.compile(r"\bpanels?\s+([a-z]\b(?:[^\w.():!?]+(?:(?:and|or|to|through)\s+)?[a-z]\b)*)")


def _rows(marks: Sequence[PanelMark]) -> list[list[PanelMark]]:
    """Read standalone panel letters left to right on each visual row."""
    rows: list[list[PanelMark]] = []
    for mark in sorted(marks, key=lambda item: item[1].y0):
        rect = mark[1]
        if rows:
            first = rows[-1][0][1]
            if first.y1 - rect.y0 >= 0.5 * min(first.height, rect.height):
                rows[-1].append(mark)
                continue
        rows.append([mark])
    for row in rows:
        row.sort(key=lambda item: item[1].x0)
    return rows


def _successive_letters(letters: list[str]) -> bool:
    """Require a single letter per panel, in sequence starting at a."""
    return letters == list(ascii_lowercase[:len(letters)])


def raster_row_size(legend: str) -> int:
    """Count columns only in a legend that explicitly enumerates two equal panel rows."""
    # Capture grouped and ranged references as whole entries: (e, f) is
    # evidence against a four-panel legend, not a parenthesis to silently skip.
    # Inspect the whole group when it starts with an isolated letter. This
    # does not depend on which Unicode dash the publisher used for a range.
    legend = legend.lower()
    entries = [s.strip() for s in re.findall(r"\(\s*([a-z]\b[^()]*)\)", legend)]
    if len(entries) < 4 or len(entries) % 2 or not _successive_letters(entries):
        return 0
    for mention in _NAMED_PANELS.finditer(legend):
        if any(letter not in entries for letter in re.findall(r"\b[a-z]\b", mention[1])):
            return 0
    return len(entries) // 2


def ordered_panel_row(images: list[Rect], *, tolerance: float) -> list[Rect]:
    """Return separate raster panels left to right, or no panels if they do not form a row."""
    row = sorted(images, key=lambda r: r.x0)
    if (len(row) < 2 or max(r.y0 for r in row) - min(r.y0 for r in row) > tolerance
            or max(r.y1 for r in row) - min(r.y1 for r in row) > tolerance
            or any(left.x1 > right.x0 for left, right in zip(row, row[1:]))):
        return []
    return row


def aligned_panel_columns(before: Sequence[Rect], after: Sequence[Rect], *, tolerance: float) -> bool:
    """Compare column edges and heights of two already validated, ordered raster rows."""
    return bool(before) and len(before) == len(after) and all(
        abs(a.x0 - b.x0) <= tolerance and abs(a.x1 - b.x1) <= tolerance
        and min(a.height, b.height) >= 0.8 * max(a.height, b.height)
        for a, b in zip(before, after)
    )


def continues_panel_sequence(before: Sequence[PanelMark], after: Sequence[PanelMark]) -> bool:
    """Require successive letters from (a) and aligned panels across the break.

    Parameters
    ----------
    before, after : Sequence[PanelMark]
        Panel letters and their rectangles on the preceding and caption pages.

    Returns
    -------
    bool
        Whether the letters form a single sequence in page and row order.
    """
    if not before or not after:
        return False
    previous, following = _rows(before), _rows(after)
    letters = [letter for row in previous + following for letter, _ in row]
    if not _successive_letters(letters):
        return False
    # Compare the shared columns of the rows meeting at the break. A short
    # final row need not contain as many panels as the row before it.
    return all(abs(left.x0 - right.x0) <= max(left.height, right.height)
               for (_, left), (_, right) in zip(previous[-1], following[0]))
