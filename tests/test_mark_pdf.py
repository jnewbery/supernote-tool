"""Tests for drawing a mark file's handwriting onto the PDF it annotates."""

import io
import os
import shutil
import subprocess
import sys

import numpy as np
import pypdfium2 as pdfium
import pytest
from pypdf import PdfReader

import supernotelib as sn
from supernotelib.converter import MarkPdfConverter, fit_pdf_page_to_screen

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_fixtures  # noqa: E402

FIXTURES = make_fixtures.FIXTURES_DIR
PDF = os.path.join(FIXTURES, make_fixtures.PDF_NAME)
MANTA_MARK = os.path.join(FIXTURES, make_fixtures.MANTA_MARK_NAME)
A5X_MARK = os.path.join(FIXTURES, make_fixtures.A5X_MARK_NAME)

RENDER_SCALE = 4  # pixels per point
TOLERANCE = 1.0   # points


def render(pdf_data, page_number):
    """Renders a page of PDF data (its CropBox, rotated) as a grayscale numpy array."""
    pdf = pdfium.PdfDocument(pdf_data)
    img = pdf[page_number].render(scale=RENDER_SCALE).to_pil().convert('L')
    return np.asarray(img)


def find_ink_rects(pixels):
    """Returns bounding boxes (in points) of the black rectangles drawn by the fixtures."""
    ink = pixels < 64
    rects = []
    # label connected regions by scanning: rectangles in the fixtures never overlap
    # in either axis on the same page, so splitting by rows and then columns is enough
    rows = np.flatnonzero(ink.any(axis=1))
    if len(rows) == 0:
        return rects
    for row_group in np.split(rows, np.flatnonzero(np.diff(rows) > 1) + 1):
        band = ink[row_group[0]:row_group[-1] + 1]
        cols = np.flatnonzero(band.any(axis=0))
        for col_group in np.split(cols, np.flatnonzero(np.diff(cols) > 1) + 1):
            sub = band[:, col_group[0]:col_group[-1] + 1]
            sub_rows = np.flatnonzero(sub.any(axis=1)) + row_group[0]
            rects.append((col_group[0] / RENDER_SCALE, sub_rows[0] / RENDER_SCALE,
                          (col_group[-1] + 1) / RENDER_SCALE, (sub_rows[-1] + 1) / RENDER_SCALE))
    return sorted(rects, key=lambda r: (r[1], r[0]))


def assert_rects_match(actual, expected):
    expected = sorted(expected, key=lambda r: (r[1], r[0]))
    assert len(actual) == len(expected), f'{actual} != {expected}'
    for a, e in zip(actual, expected):
        assert a == pytest.approx(e, abs=TOLERANCE), f'{actual} != {expected}'


@pytest.fixture(scope='module')
def manta_notebook():
    return sn.load_notebook(MANTA_MARK)


@pytest.fixture(scope='module')
def manta_pdf(manta_notebook):
    return MarkPdfConverter(manta_notebook, PDF).convert(max_workers=2)


def test_mark_page_numbers(manta_notebook):
    assert manta_notebook.is_mark()
    pdf_page_numbers = [page.get_pdf_page_number() for page in manta_notebook.pages]
    assert pdf_page_numbers == [p for (p, _) in make_fixtures.MANTA_MARK_PAGES]


def test_note_pages_have_no_pdf_page_number(manta_notebook):
    # pdf page numbers are only meaningful for mark files
    metadata = manta_notebook.get_metadata()
    metadata.type = 'note'
    try:
        notebook = sn.fileformat.Notebook(metadata)
    finally:
        metadata.type = 'mark'
    assert not notebook.is_mark()
    assert all(page.get_pdf_page_number() is None for page in notebook.pages)


def test_fit_pdf_page_to_screen():
    # page narrower than the screen: fills the height and is centered horizontally
    scale, offset = fit_pdf_page_to_screen((576, 783), (1920, 2560))
    assert scale == pytest.approx(2560 / 783)
    assert offset == pytest.approx(((1920 - 576 * 2560 / 783) / 2, 0))
    # landscape page on a portrait screen: fills the width and is centered vertically
    scale, offset = fit_pdf_page_to_screen((792, 612), (1404, 1872))
    assert scale == pytest.approx(1404 / 792)
    assert offset == pytest.approx((0, (1872 - 612 * 1404 / 792) / 2))


def test_pdf_structure_is_preserved(manta_pdf):
    original = PdfReader(PDF)
    converted = PdfReader(io.BytesIO(manta_pdf))
    assert len(converted.pages) == len(original.pages)
    for o, c in zip(original.pages, converted.pages):
        assert c.mediabox == o.mediabox
        assert c.cropbox == o.cropbox
        assert c.rotation == o.rotation
    for i, page in enumerate(converted.pages):
        assert f'Page {i + 1}' in page.extract_text()


@pytest.mark.parametrize('pdf_page_number', sorted(make_fixtures.TARGETS))
def test_handwriting_is_aligned(manta_pdf, pdf_page_number):
    rects = find_ink_rects(render(manta_pdf, pdf_page_number))
    assert_rects_match(rects, make_fixtures.TARGETS[pdf_page_number])


def test_unannotated_page_has_no_handwriting(manta_pdf):
    assert find_ink_rects(render(manta_pdf, 1)) == []
    page = PdfReader(io.BytesIO(manta_pdf)).pages[1]
    assert not page['/Resources'].get('/XObject')


@pytest.mark.parametrize('pdf_page_number', [p for (p, _) in make_fixtures.A5X_MARK_PAGES])
def test_handwriting_is_aligned_a5x(pdf_page_number):
    notebook = sn.load_notebook(A5X_MARK)
    assert (notebook.get_width(), notebook.get_height()) == (1404, 1872)
    data = MarkPdfConverter(notebook, PDF).convert(pdf_page_number)
    assert len(PdfReader(io.BytesIO(data)).pages) == 1
    rects = find_ink_rects(render(data, 0))
    assert_rects_match(rects, make_fixtures.TARGETS[pdf_page_number])


@pytest.mark.parametrize('pdf_page_number', [0, 4])
def test_vectorized_handwriting_is_aligned(manta_notebook, pdf_page_number):
    data = MarkPdfConverter(manta_notebook, PDF).convert(pdf_page_number, vectorize=True)
    rects = find_ink_rects(render(data, 0))
    assert_rects_match(rects, make_fixtures.TARGETS[pdf_page_number])


def test_single_unannotated_page(manta_notebook):
    data = MarkPdfConverter(manta_notebook, PDF).convert(1)
    reader = PdfReader(io.BytesIO(data))
    assert len(reader.pages) == 1
    assert 'Page 2' in reader.pages[0].extract_text()


def test_page_number_out_of_range(manta_notebook):
    with pytest.raises(IndexError):
        MarkPdfConverter(manta_notebook, PDF).convert(5)


def test_pdf_with_too_few_pages(manta_notebook, tmp_path):
    from pypdf import PdfWriter
    writer = PdfWriter(clone_from=PdfReader(PDF))
    writer.remove_page(4)
    short_pdf = tmp_path / 'short.pdf'
    writer.write(short_pdf)
    with pytest.raises(ValueError, match='page 5'):
        MarkPdfConverter(manta_notebook, str(short_pdf)).convert()


def test_rejects_note_files(manta_notebook):
    metadata = manta_notebook.get_metadata()
    metadata.type = 'note'
    try:
        notebook = sn.fileformat.Notebook(metadata)
    finally:
        metadata.type = 'mark'
    with pytest.raises(ValueError):
        MarkPdfConverter(notebook, PDF)


def run_tool(*args):
    return subprocess.run([sys.executable, '-m', 'supernotelib.cmds.supernote_tool', *args],
                          capture_output=True, text=True)


def test_cli_finds_pdf_next_to_mark(tmp_path):
    output = tmp_path / 'out.pdf'
    result = run_tool('convert', '-t', 'pdf', '-a', MANTA_MARK, str(output))
    assert result.returncode == 0, result.stderr
    data = output.read_bytes()
    assert len(PdfReader(io.BytesIO(data)).pages) == 5
    assert_rects_match(find_ink_rects(render(data, 2)), make_fixtures.TARGETS[2])


def test_cli_single_page(tmp_path):
    output = tmp_path / 'out.pdf'
    result = run_tool('convert', '-t', 'pdf', '-n', '2', MANTA_MARK, str(output))
    assert result.returncode == 0, result.stderr
    data = output.read_bytes()
    assert len(PdfReader(io.BytesIO(data)).pages) == 1
    assert_rects_match(find_ink_rects(render(data, 0)), make_fixtures.TARGETS[2])


def test_cli_without_pdf_falls_back_to_handwriting_only(tmp_path):
    # a mark file whose PDF isn't next to it
    mark = tmp_path / make_fixtures.MANTA_MARK_NAME
    shutil.copy(MANTA_MARK, mark)
    output = tmp_path / 'out.pdf'
    result = run_tool('convert', '-t', 'pdf', '-a', str(mark), str(output))
    assert result.returncode == 0, result.stderr
    assert 'warning' in result.stderr
    # one page per mark page, on A4 paper
    reader = PdfReader(output)
    assert len(reader.pages) == len(make_fixtures.MANTA_MARK_PAGES)


def test_cli_pdf_output_without_type(tmp_path):
    # the output type is taken from the extension, so the handwriting goes onto the PDF
    output = tmp_path / 'out.pdf'
    result = run_tool('convert', '-a', MANTA_MARK, str(output))
    assert result.returncode == 0, result.stderr
    data = output.read_bytes()
    assert len(PdfReader(io.BytesIO(data)).pages) == len(make_fixtures.PDF_PAGES)
    assert_rects_match(find_ink_rects(render(data, 2)), make_fixtures.TARGETS[2])


def test_cli_png_output_without_type(tmp_path):
    output = tmp_path / 'out.png'
    result = run_tool('convert', MANTA_MARK, str(output))
    assert result.returncode == 0, result.stderr
    assert output.read_bytes().startswith(b'\x89PNG')
