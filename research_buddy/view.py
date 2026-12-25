"""Draw a PDF page with the quoted words highlighted."""

from __future__ import annotations

import ctypes
from typing import TYPE_CHECKING

from .document import Page, Paper
from .search import Quote

if TYPE_CHECKING:
    from PIL.Image import Image

HIGHLIGHT = (255, 214, 64)
MAX_HEIGHT = 4000  # pixels, so that a poster or a very long page cannot use up the memory
Box = tuple[float, float, float, float]  # left, top, right, bottom in pixels


def page_image(
    paper: Paper, number: int, quotes: list[Quote], whole: bool = True, width: int = 1400
) -> Image | None:
    """The page as an image, or None if it is damaged.

    Unless `whole`, the image is cut to the part around the highlights.
    """
    import pypdfium2 as pdfium
    from PIL import Image, ImageChops, ImageDraw

    pdf = pdfium.PdfDocument(paper.pdf)
    try:
        page = pdf[number - 1]
        scale = min(width / page.get_width(), MAX_HEIGHT / page.get_height())
        image = page.render(scale=scale).to_pil().convert("RGB")
        marks = Image.new("RGB", image.size, "white")
        draw = ImageDraw.Draw(marks)
        boxes = [
            box
            for quote in quotes
            for box in _line_boxes(page, image.size, paper.pages[number - 1], quote)
        ]
        for box in boxes:
            draw.rounded_rectangle(box, radius=4, fill=HIGHLIGHT)
        marked = ImageChops.multiply(image, marks)  # like a marker pen: the text stays black
        return marked if whole or not boxes else marked.crop(_around(boxes, image))
    except pdfium.PdfiumError:
        return None
    finally:
        pdf.close()


def _around(boxes: list[Box], image: Image) -> tuple[int, int, int, int]:
    """The highlights with some text above and below, and without the page's empty margins."""
    from PIL import ImageOps

    ink = ImageOps.invert(image.convert("L")).point(lambda v: 255 if v > 40 else 0).getbbox()
    left, top, right, bottom = ink or (0, 0, *image.size)
    context = image.height * 0.12
    return (
        max(0, left - 24),
        int(max(0, top - 24, min(box[1] for box in boxes) - context)),
        min(image.width, right + 24),
        int(min(image.height, bottom + 24, max(box[3] for box in boxes) + context)),
    )


def _line_boxes(pdf_page, size: tuple[int, int], page: Page, quote: Quote) -> list[Box]:
    """Merge the boxes of single characters into one box per line of text."""
    text_page = pdf_page.get_textpage()
    lines: list[Box] = []
    for index in page.raw_index[quote.start : quote.end]:
        left, bottom, right, top = text_page.get_charbox(index)
        if right <= left or top <= bottom:
            continue  # spaces have no size
        x1, y1 = _to_pixels(pdf_page, size, left, top)
        x2, y2 = _to_pixels(pdf_page, size, right, bottom)
        box = (min(x1, x2) - 2, min(y1, y2) - 3, max(x1, x2) + 2, max(y1, y2) + 3)
        if lines and _same_line(lines[-1], box):
            last = lines[-1]
            box = (
                min(last[0], box[0]),
                min(last[1], box[1]),
                max(last[2], box[2]),
                max(last[3], box[3]),
            )
            lines[-1] = box
        else:
            lines.append(box)
    return lines


def _same_line(line: Box, box: Box) -> bool:
    overlap = min(line[3], box[3]) - max(line[1], box[1])
    return overlap > 0.4 * min(line[3] - line[1], box[3] - box[1]) and box[0] > line[0] - 5


def _to_pixels(pdf_page, size: tuple[int, int], x: float, y: float) -> tuple[int, int]:
    """PDFium does this so that rotated and cropped pages come out right."""
    import pypdfium2.raw as raw

    out_x, out_y = ctypes.c_int(), ctypes.c_int()
    raw.FPDF_PageToDevice(pdf_page, 0, 0, *size, 0, x, y, out_x, out_y)
    return out_x.value, out_y.value
