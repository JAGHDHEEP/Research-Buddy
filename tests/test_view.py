import io

import numpy as np
import pypdfium2 as pdfium

from research_buddy.document import Page, Paper
from research_buddy.search import best_quotes
from research_buddy.view import _line_boxes, page_image


def letters(text):
    return "".join(char for char in text.casefold() if char.isalnum())


def yellow_pixels(image):
    return int((np.array(image) == (255, 214, 64)).all(axis=2).sum())


def test_the_highlight_covers_exactly_the_quoted_words(bert, index):
    quote = best_quotes(index.search("Which corpus was used for pre-training?"))[0]
    page = pdfium.PdfDocument(bert.pdf)[quote.page - 1]
    width, height = page.get_size()
    boxes = _line_boxes(page, (round(width * 4), round(height * 4)), bert.pages[4], quote)
    # Turn the pixels back into PDF coordinates and read what is underneath.
    under = " ".join(
        page.get_textpage().get_text_bounded(x1 / 4, height - y2 / 4, x2 / 4, height - y1 / 4)
        for x1, y1, x2, y2 in boxes
    )
    assert 3 <= len(boxes) <= 5
    assert letters(under) == letters(quote.text)


def test_zoomed_view_is_smaller_and_keeps_the_highlight(bert, index):
    quotes = best_quotes(index.search("Which corpus was used for pre-training?"))[:1]
    whole = page_image(bert, 5, quotes)
    zoomed = page_image(bert, 5, quotes, whole=False)
    assert zoomed.height < whole.height / 2
    assert yellow_pixels(zoomed) == yellow_pixels(whole) > 10_000


def test_a_very_tall_page_does_not_use_up_the_memory():
    pdf = pdfium.PdfDocument.new()
    pdf.new_page(100, 14_000)
    file = io.BytesIO()
    pdf.save(file)
    image = page_image(Paper("tall.pdf", [Page(1, "")], file.getvalue()), 1, [])
    assert max(image.size) <= 4000


def test_a_damaged_page_has_no_image(bert, monkeypatch):
    def broken(*args):
        raise pdfium.PdfiumError("Failed to load page.")

    monkeypatch.setattr(pdfium.PdfDocument, "__getitem__", broken)
    assert page_image(bert, 1, []) is None
