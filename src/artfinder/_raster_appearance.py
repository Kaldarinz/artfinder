"""Verify paint state that PyMuPDF image metadata does not report."""

from typing import Any, Protocol

from pymupdf import Matrix, Rect, mupdf

RasterPlacement = tuple[float, float, float, float, float, float]
RasterPaint = tuple[float, tuple[float, float, float, float]]


def placement_key(matrix: Matrix | mupdf.fz_matrix) -> RasterPlacement:
    """Match an extracted image to its unrotated paint placement."""
    return (round(matrix.a, 3), round(matrix.b, 3), round(matrix.c, 3),
            round(matrix.d, 3), round(matrix.e, 3), round(matrix.f, 3))


class _ImagePaintDevice(mupdf.FzDevice2):  # type: ignore[misc]
    """Observe candidate image operations without rendering the page's other content."""

    def __init__(self, page_bounds: Rect, wanted: set[RasterPlacement]) -> None:
        super().__init__()
        self._clips: list[Rect | None] = [page_bounds]
        self._groups: list[bool] = [True]
        self._wanted = wanted
        self.paints: dict[RasterPlacement, set[RasterPaint | None]] = {}
        for name in (
            "fill_image", "fill_image_mask", "clip_path", "pop_clip", "clip_stroke_path",
            "clip_text", "clip_stroke_text", "clip_image_mask", "begin_mask",
            "begin_group", "end_group",
        ):
            getattr(self, f"use_virtual_{name}")()

    def clip_path(self, ctx: Any, path: Any, even_odd: int, ctm: Any, scissor: Any) -> None:
        active = self._clips[-1]
        bounds = mupdf.fz_rect()
        if active is not None and mupdf.ll_fz_path_is_rect_with_bounds(path, ctm, bounds):
            self._clips.append(active & Rect(bounds))
        else:
            self._clips.append(None)

    def _unknown_clip(self, *args: Any) -> None:
        self._clips.append(None)

    clip_stroke_path = clip_text = clip_stroke_text = clip_image_mask = begin_mask = _unknown_clip

    def pop_clip(self, ctx: Any) -> None:
        self._clips.pop()

    def begin_group(
        self, ctx: Any, bounds: Any, colorspace: Any, isolated: int,
        knockout: int, blendmode: int, alpha: float,
    ) -> None:
        self._groups.append(self._groups[-1] and knockout == blendmode == 0 and alpha == 1)

    def end_group(self, ctx: Any) -> None:
        self._groups.pop()

    def fill_image(self, ctx: Any, image: Any, ctm: mupdf.fz_matrix, alpha: float, params: Any) -> None:
        key = placement_key(ctm)
        if key not in self._wanted:
            return
        clip = self._clips[-1]
        paint: RasterPaint | None = None
        if clip is not None and self._groups[-1]:
            placement = Rect(0, 0, 1, 1) * Matrix(ctm.a, ctm.b, ctm.c, ctm.d, ctm.e, ctm.f)
            visible = clip & placement
            if not visible.is_empty:
                paint = (alpha, (round(visible.x0 - placement.x0, 3), round(visible.y0 - placement.y0, 3),
                                 round(visible.x1 - placement.x0, 3), round(visible.y1 - placement.y0, 3)))
        self.paints.setdefault(key, set()).add(paint)

    def fill_image_mask(self, ctx: Any, image: Any, ctm: mupdf.fz_matrix, *args: Any) -> None:
        key = placement_key(ctm)
        if key in self._wanted:
            self.paints.setdefault(key, set()).add(None)


class _PaintPage(Protocol):
    @property
    def cropbox(self) -> Rect: ...

    @property
    def derotation_matrix(self) -> Matrix: ...

    @property
    def this(self) -> Any: ...


def image_paints(page: _PaintPage, wanted: set[RasterPlacement]) -> dict[RasterPlacement, RasterPaint]:
    """Return uniquely known opacity/rectangular clipping for given image placements.

    Unknown or ambiguous paint is not evidence that an image is furniture.
    """
    if not wanted or not hasattr(mupdf, "ll_fz_path_is_rect_with_bounds"):
        return {}
    box = page.cropbox
    device = _ImagePaintDevice(Rect(0, 0, box.width, box.height), wanted)
    try:
        # Layout (including the image metadata) uses the PDF's unrotated page.
        m = page.derotation_matrix
        transform = mupdf.FzMatrix(m.a, m.b, m.c, m.d, m.e, m.f)
        page.this.fz_run_page_contents(device, transform, mupdf.FzCookie())
    except mupdf.FzErrorBase:
        return {}
    finally:
        device.fz_close_device()
    known = {}
    for key, paints in device.paints.items():
        if len(paints) == 1 and (paint := next(iter(paints))) is not None:
            known[key] = paint
    return known
