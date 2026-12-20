#!/usr/bin/env python3
"""Generates the PDF and mark files in tests/fixtures.

The mark files are synthetic: instead of real handwriting, each annotated page
holds black rectangles placed at known positions on the PDF page (TARGETS).
The tests render the converted PDF and check that the ink lands on those
positions, i.e. that handwriting is aligned with the PDF the same way the
device aligns it.

The device shows the visible part of a PDF page (CropBox, after /Rotate)
scaled to fit the screen and centered, and stores handwriting in screen pixels.
This was confirmed against mark files written by a Supernote Manta.

Run from the repository root to regenerate the fixtures:

    python tests/make_fixtures.py
"""

import os

import numpy as np
from pypdf import PdfReader, PdfWriter
from pypdf.generic import RectangleObject
from reportlab.pdfgen import canvas

FIXTURES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'fixtures')

PDF_NAME = 'annotated.pdf'
MANTA_MARK_NAME = 'annotated.pdf.mark'  # Supernote Manta (A5X2), 1920x2560 screen
A5X_MARK_NAME = 'annotated_a5x.mark'    # Supernote A5X, 1404x1872 screen

# PDF pages: (mediabox width, mediabox height, cropbox or None, rotation)
PDF_PAGES = [
    (612, 792, None, 0),                # 1: US letter
    (595, 842, None, 0),                # 2: A4, never annotated
    (648, 855, (36, 36, 612, 819), 0),  # 3: page with a CropBox (bleed and crop marks around it)
    (792, 612, None, 0),                # 4: landscape page
    (612, 792, None, 90),               # 5: portrait page displayed in landscape with /Rotate 90
]

# Ink rectangles of each annotated page, keyed by 0-based PDF page number.
# Coordinates are in points from the top-left corner of the page as displayed
# (i.e. of the CropBox, after rotation): (left, top, right, bottom).
TARGETS = {
    0: [(72, 72, 172, 122), (400, 650, 540, 720)],
    2: [(50, 60, 150, 110), (400, 700, 560, 770)],
    3: [(100, 100, 300, 150), (600, 450, 750, 560)],
    4: [(36, 36, 136, 86), (650, 500, 760, 580)],
}

# Mark pages: (0-based PDF page number, landscape screen orientation)
MANTA_MARK_PAGES = [(0, False), (2, False), (3, True), (4, False)]
A5X_MARK_PAGES = [(0, False), (2, False)]

SIGNATURE = 'SN_FILE_VER_20260016'
ORIENTATION_VERTICAL = '1000'
ORIENTATION_HORIZONTAL = '1090'

# RATTA_RLE color codes
RLE_BLACK = 0x61
RLE_BACKGROUND = 0x62


def displayed_page_size(pdf_page_number):
    (width, height, cropbox, rotation) = PDF_PAGES[pdf_page_number]
    if cropbox is not None:
        width, height = cropbox[2] - cropbox[0], cropbox[3] - cropbox[1]
    if rotation in (90, 270):
        width, height = height, width
    return width, height


def page_to_screen(rect, page_size, screen_size):
    """Converts a rect in displayed page points to screen pixels, like the device does."""
    (page_width, page_height) = page_size
    (screen_width, screen_height) = screen_size
    scale = min(screen_width / page_width, screen_height / page_height)
    offset_x = (screen_width - page_width * scale) / 2
    offset_y = (screen_height - page_height * scale) / 2
    (left, top, right, bottom) = rect
    return (round(offset_x + left * scale), round(offset_y + top * scale),
            round(offset_x + right * scale), round(offset_y + bottom * scale))


def make_pdf(path):
    tmp = path + '.tmp'
    c = canvas.Canvas(tmp)
    for i, (width, height, _, _) in enumerate(PDF_PAGES):
        c.setPageSize((width, height))
        c.setFont('Helvetica', 24)
        c.setFillGray(0.6)  # light enough not to be mistaken for ink by the tests
        c.drawString(width / 2 - 40, height / 2, f'Page {i + 1}')
        c.showPage()
    c.save()
    # reportlab can't set CropBox or /Rotate, so add them with pypdf
    writer = PdfWriter(clone_from=PdfReader(tmp))
    for page, (_, _, cropbox, rotation) in zip(writer.pages, PDF_PAGES):
        if cropbox is not None:
            page.cropbox = RectangleObject(cropbox)
            page.trimbox = RectangleObject(cropbox)
        if rotation:
            page.rotate(rotation)
    with open(path, 'wb') as f:
        writer.write(f)
    os.remove(tmp)


def encode_ratta_rle(codes):
    """Encodes a flat array of color codes with RATTA_RLE."""
    data = bytearray()
    change = np.flatnonzero(np.diff(codes)) + 1
    starts = np.concatenate(([0], change))
    ends = np.concatenate((change, [len(codes)]))
    for start, end in zip(starts, ends):
        code = int(codes[start])
        length = int(end - start)
        while length >= 0x4000:
            data += bytes((code, 0xff))  # special length marker: 0x4000 pixels
            length -= 0x4000
        while length > 0:
            n = min(length, 0x80)
            data += bytes((code, n - 1))
            length -= n
    return bytes(data)


def make_layer_bitmap(pdf_page_number, screen_size):
    (width, height) = screen_size
    bitmap = np.full((height, width), RLE_BACKGROUND, dtype=np.uint8)
    for rect in TARGETS[pdf_page_number]:
        (left, top, right, bottom) = page_to_screen(rect, displayed_page_size(pdf_page_number), screen_size)
        bitmap[top:bottom, left:right] = RLE_BLACK
    return encode_ratta_rle(bitmap.flatten())


def metadata_block(params):
    return ''.join(f'<{k}:{v}>' for k, v in params.items()).encode()


def make_mark(path, pages, equipment, portrait_screen_size):
    blocks = bytearray(b'mark' + SIGNATURE.encode())

    def append(block):
        address = len(blocks)
        blocks.extend(len(block).to_bytes(4, 'little'))
        blocks.extend(block)
        return address

    header = {
        'MODULE_LABEL': 'none',
        'FILE_TYPE': 'MARK',
        'APPLY_EQUIPMENT': equipment,
        'FINALOPERATION_PAGE': '1',
        'FINALOPERATION_LAYER': '1',
        'FILE_ID': 'F20260101000000000000testfixture',
        'FILE_RECOGN_TYPE': '0',
        'PDFSTYLE': 'none',
        'PDFSTYLEMD5': '0',
    }
    header_address = append(metadata_block(header))
    footer = {}
    for (pdf_page_number, landscape) in pages:
        screen_size = portrait_screen_size
        if landscape:
            screen_size = (screen_size[1], screen_size[0])
        bitmap_address = append(make_layer_bitmap(pdf_page_number, screen_size))
        layer_address = append(metadata_block({
            'LAYERTYPE': 'MARK',
            'LAYERPROTOCOL': 'RATTA_RLE',
            'LAYERNAME': 'MAINLAYER',
            'LAYERPATH': '0',
            'LAYERBITMAP': str(bitmap_address),
            'LAYERVECTORGRAPH': '0',
            'LAYERRECOGN': '0',
        }))
        page_address = append(metadata_block({
            'PAGESTYLE': 'none',
            'PAGESTYLEMD5': '0',
            'LAYERINFO': 'none',
            'LAYERSEQ': 'MAINLAYER',
            'MAINLAYER': str(layer_address),
            'LAYER1': '0',
            'LAYER2': '0',
            'LAYER3': '0',
            'BGLAYER': '0',
            'TOTALPATH': '0',
            'RECOGNSTATUS': '0',
            'RECOGNTEXT': '0',
            'RECOGNFILE': '0',
            'PAGEID': f'P20260101000000000000testpage{pdf_page_number + 1:03d}',
            'ORIENTATION': ORIENTATION_HORIZONTAL if landscape else ORIENTATION_VERTICAL,
        }))
        footer[f'PAGE{pdf_page_number + 1}'] = page_address
    footer.update({'COVER_0': '0', 'DIRTY': '0', 'FILE_FEATURE': str(header_address)})
    footer_address = append(metadata_block(footer))
    blocks.extend(b'tail')
    blocks.extend(footer_address.to_bytes(4, 'little'))
    with open(path, 'wb') as f:
        f.write(blocks)


def main():
    os.makedirs(FIXTURES_DIR, exist_ok=True)
    make_pdf(os.path.join(FIXTURES_DIR, PDF_NAME))
    make_mark(os.path.join(FIXTURES_DIR, MANTA_MARK_NAME), MANTA_MARK_PAGES, 'N5', (1920, 2560))
    make_mark(os.path.join(FIXTURES_DIR, A5X_MARK_NAME), A5X_MARK_PAGES, 'A5X', (1404, 1872))


if __name__ == '__main__':
    main()
