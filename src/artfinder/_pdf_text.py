"""Character policy shared by PDF text extraction and caption assembly."""

import re

# C0, DEL and C1 are not printable glyphs. Keep tab and CR/LF as layout
# whitespace, and leave Unicode format characters alone.
TEXT_CONTROL_RANGES = r"\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f"
INVALID_TEXT_CONTROLS = re.compile(rf"[{TEXT_CONTROL_RANGES}]+")

# Deleting a lost minus or unit prefix can silently change a measurement.
# A spaced Unicode replacement character marks the loss without joining tokens.
UNKNOWN_GLYPH = " \ufffd "
