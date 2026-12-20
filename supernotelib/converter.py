# Copyright (c) 2020 jya
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Converter classes."""

import base64
import json
import potrace
import re
import svgwrite

from concurrent.futures import ProcessPoolExecutor
from enum import Enum, auto
from functools import partial
from io import BytesIO

from PIL import Image
from pypdf import PdfReader, PdfWriter, Transformation

from svglib.svglib import svg2rlg
from reportlab.lib.pagesizes import A4, portrait, landscape
from reportlab.lib.utils import ImageReader
from reportlab.graphics import renderPDF
from reportlab.pdfgen import canvas

from . import color
from . import decoder as Decoder
from . import exceptions
from . import fileformat
from . import utils


class VisibilityOverlay(Enum):
    DEFAULT = auto()
    VISIBLE = auto()
    INVISIBLE = auto()


def build_visibility_overlay(
        background=VisibilityOverlay.DEFAULT,
        main=VisibilityOverlay.DEFAULT,
        layer1=VisibilityOverlay.DEFAULT,
        layer2=VisibilityOverlay.DEFAULT,
        layer3=VisibilityOverlay.DEFAULT):
    return {
        'BGLAYER': background,
        'MAINLAYER': main,
        'LAYER1': layer1,
        'LAYER2': layer2,
        'LAYER3': layer3,
    }


def count_trailing_blank_pages(notebook, palette=None):
    """Returns how many pages at the end of the notebook have no writing on them.

    Always keeps at least one page, so a notebook that is blank throughout
    is reported as having one fewer blank trailing page than its total.

    Parameters
    ----------
    notebook : Notebook
        notebook object
    palette : ColorPalette
        color palette used to render pages while checking for ink

    Returns
    -------
    int
        number of consecutive blank pages at the end of the notebook
    """
    total = notebook.get_total_pages()
    count = 0
    for page_number in range(total - 1, 0, -1):
        if not _page_has_ink(notebook, page_number, palette=palette):
            count += 1
        else:
            break
    return count


def _page_has_ink(notebook, page_number, palette=None):
    """Returns True if the page has any visible content outside its background layer."""
    page = notebook.get_page(page_number)
    if page.get_totalpath() is not None:
        # the device only records path data when the user has actually drawn something
        return True
    image_converter = ImageConverter(notebook, palette=palette)
    vo = build_visibility_overlay(background=VisibilityOverlay.INVISIBLE)
    img = image_converter.convert(page_number, visibility_overlay=vo)
    if img.mode != 'RGBA':
        # nothing was made transparent, so we can't tell ink from background this way
        return True
    return img.getchannel('A').getextrema() != (0, 0)


class ImageConverter:
    SPECIAL_WHITE_STYLE_BLOCK_SIZE = 0x140e

    def __init__(self, notebook, palette=None):
        self.note = notebook
        self.palette = palette

    def convert(self, page_number, visibility_overlay=None):
        """Returns an image of the given page.

        Parameters
        ----------
        page_number : int
            page number to convert

        Returns
        -------
        PIL.Image.Image
            an image object
        """
        page = self.note.get_page(page_number)
        if page.is_layer_supported():
            highres_grayscale = self.note.supports_highres_grayscale()
            converted_img = self._convert_layered_page(page, self.palette, visibility_overlay, highres_grayscale)
        else:
            converted_img = self._convert_nonlayered_page(page, self.palette, visibility_overlay)
        if visibility_overlay is not None and visibility_overlay.get('BGLAYER') == VisibilityOverlay.INVISIBLE:
            converted_img = self._make_transparent(converted_img)
        return converted_img

    def _convert_nonlayered_page(self, page, palette=None, visibility_overlay=None, highres_grayscale=False):
        binary = page.get_content()
        if binary is None:
            return Image.new('L', (self.note.get_width(), self.note.get_height()), color=color.TRANSPARENT)
        decoder = self.find_decoder(page)
        return self._create_image_from_decoder(decoder, binary, palette=palette)

    def _convert_layered_page(self, page, palette=None, visibility_overlay=None, highres_grayscale=False):
        default_palette = color.DEFAULT_COLORPALETTE
        page = utils.WorkaroundPageWrapper.from_page(page)
        imgs = {}
        layers = page.get_layers()
        for layer in layers:
            layer_name = layer.get_name()
            binary = layer.get_content()
            if binary is None:
                imgs[layer_name] = None
                continue
            binary_size = len(binary)
            decoder = self.find_decoder(layer, highres_grayscale)
            page_style = page.get_style()
            all_blank = (layer_name == 'BGLAYER' and page_style is not None and page_style == 'style_white' and \
                         binary_size == self.SPECIAL_WHITE_STYLE_BLOCK_SIZE)
            custom_bg = (layer_name == 'BGLAYER' and page_style is not None and page_style.startswith('user_'))
            if custom_bg:
                decoder = Decoder.PngDecoder()
            horizontal = page.get_orientation() == fileformat.Page.ORIENTATION_HORIZONTAL
            plt = default_palette if layer_name == 'BGLAYER' else palette
            img = self._create_image_from_decoder(decoder, binary, palette=plt, blank_hint=all_blank, horizontal=horizontal)
            imgs[layer_name] = img
        return self._flatten_layers(page, imgs, visibility_overlay)

    def _flatten_layers(self, page, imgs, visibility_overlay=None):
        """flatten all layers if any"""
        def flatten(fg, bg):
            mask = fg.copy().convert('L')
            mask = mask.point(lambda x: 0 if x == color.TRANSPARENT else 1, mode='1')
            return Image.composite(fg, bg, mask)
        horizontal = page.get_orientation() == fileformat.Page.ORIENTATION_HORIZONTAL
        page_width, page_height = (self.note.get_width(), self.note.get_height())
        if horizontal:
            page_height, page_width = (page_width, page_height)
        flatten_img = Image.new('RGB', (page_width, page_height), color=color.RGB_TRANSPARENT)
        visibility = self._get_layer_visibility(page)
        layer_order = page.get_layer_order()
        for name in reversed(layer_order):
            is_visible = visibility.get(name)
            if visibility_overlay is not None:
                overlay = visibility_overlay.get(name)
                if overlay == VisibilityOverlay.INVISIBLE or (overlay == VisibilityOverlay.DEFAULT and not is_visible):
                    continue
            else:
                if not is_visible:
                    continue
            img_layer = imgs.get(name)
            if img_layer is not None:
                if name == 'BGLAYER':
                    # convert transparent to white for custom template
                    img_layer = self._whiten_transparent(img_layer)
                flatten_img = flatten(img_layer, flatten_img)
        return flatten_img

    def _whiten_transparent(self, img):
        img = img.convert('RGBA')
        newImg = Image.new('RGBA', img.size, color.RGB_WHITE)
        newImg.paste(img, mask=img)
        return newImg

    def _make_transparent(self, img):
        transparent_img = Image.new('RGBA', img.size, (255, 255, 255, 0))
        mask = img.copy().convert('L')
        mask = mask.point(lambda x: 1 if x == color.TRANSPARENT else 0, mode='1')
        img = img.convert('RGBA')
        return Image.composite(transparent_img, img, mask)

    def _create_image_from_decoder(self, decoder, binary, palette=None, blank_hint=False, horizontal=False):
        page_width = self.note.get_width()
        page_height = self.note.get_height()
        bitmap, size, bpp = decoder.decode(binary, page_width, page_height, palette=palette, all_blank=blank_hint, horizontal=horizontal)
        if bpp == 32:
            img = Image.frombytes('RGBA', size, bitmap)
        elif bpp == 24:
            img = Image.frombytes('RGB', size, bitmap)
        elif bpp == 16 and isinstance(decoder, Decoder.PngDecoder):
            img = Image.frombytes('LA', size, bitmap)
        elif bpp == 16:
            img = Image.frombytes('I;16', size, bitmap)
        else:
            img = Image.frombytes('L', size, bitmap)
        return img

    def _get_layer_visibility(self, page):
        visibility = {}
        info = page.get_layer_info()
        if info is None:
            # pass to the process of getting visibility for mark file
            return self._get_mark_layer_visibility(page)
        try:
            info_array = json.loads(info)
        except json.decoder.JSONDecodeError:
            info = base64.b64decode(info).decode()
            info_array = json.loads(info)
        for layer in info_array:
            is_bg_layer = layer.get('isBackgroundLayer')
            layer_id = layer.get('layerId')
            is_main_layer = (layer_id == 0) and (not is_bg_layer)
            is_visible = layer.get('isVisible')
            if is_bg_layer:
                visibility['BGLAYER'] = is_visible
            elif is_main_layer:
                visibility['MAINLAYER'] = is_visible
            else:
                visibility['LAYER' + str(layer_id)] = is_visible
        # some old files don't include MAINLAYER info, so we set MAINLAYER visible
        if visibility.get('MAINLAYER') is None:
            visibility['MAINLAYER'] = True
        return visibility

    def _get_mark_layer_visibility(self, page):
        visibility = {}
        layers = page.get_layers()
        for layer in layers:
            name = layer.get_name()
            visibility[name] = (layer.get_type() == 'MARK')
        return visibility

    def find_decoder(self, page, highres_grayscale=False):
        """Returns a proper decoder for the given page.

        Parameters
        ----------
        page : Page
            page object

        Returns
        -------
        subclass of BaseDecoder
            a decoder
        """
        protocol = page.get_protocol()
        if protocol == 'SN_ASA_COMPRESS':
            return Decoder.FlateDecoder()
        elif protocol == 'RATTA_RLE':
            if highres_grayscale:
                return Decoder.RattaRleX2Decoder()
            else:
                return Decoder.RattaRleDecoder()
        else:
            raise exceptions.UnknownDecodeProtocol(f'unknown decode protocol: {protocol}')


class SvgConverter:
    def __init__(self, notebook, palette=None):
        self.note = notebook
        self.palette = palette if palette is not None else color.DEFAULT_COLORPALETTE
        self.image_converter = ImageConverter(notebook, palette=color.DEFAULT_COLORPALETTE) # use default pallete

    def convert(self, page_number, visibility_overlay=None):
        """Returns SVG string of the given page.

        Parameters
        ----------
        page_number : int
            page number to convert

        Returns
        -------
        string
            an SVG string
        """
        page = self.note.get_page(page_number)
        horizontal = page.get_orientation() == fileformat.Page.ORIENTATION_HORIZONTAL
        page_width, page_height = (self.note.get_width(), self.note.get_height())
        if horizontal:
            page_height, page_width = (page_width, page_height)
        dwg = svgwrite.Drawing('dummy.svg', profile='full', size=(page_width, page_height))

        bg_is_invisible = visibility_overlay is not None and visibility_overlay.get('BGLAYER') == VisibilityOverlay.INVISIBLE
        if not bg_is_invisible:
            vo_only_bg = build_visibility_overlay(
                background=VisibilityOverlay.VISIBLE,
                main=VisibilityOverlay.INVISIBLE,
                layer1=VisibilityOverlay.INVISIBLE,
                layer2=VisibilityOverlay.INVISIBLE,
                layer3=VisibilityOverlay.INVISIBLE)
            bg_img = self.image_converter.convert(page_number, visibility_overlay=vo_only_bg)
            buffer = BytesIO()
            bg_img.save(buffer, format='png')
            bg_b64str = base64.b64encode(buffer.getvalue()).decode('ascii')
            dwg.add(dwg.image('data:image/png;base64,' + bg_b64str, insert=(0, 0), size=(page_width, page_height)))

        vo_except_bg = build_visibility_overlay(background=VisibilityOverlay.INVISIBLE)
        img = self.image_converter.convert(page_number, visibility_overlay=vo_except_bg)

        def generate_color_mask(img, c):
            mask = img.copy().convert('L')
            return mask.point(lambda x: 0 if x == c else 1, mode='1')

        default_palette = color.DEFAULT_COLORPALETTE
        default_color_list = [default_palette.black, default_palette.darkgray, default_palette.gray, default_palette.white]
        user_color_list = [self.palette.black, self.palette.darkgray, self.palette.gray, self.palette.white]
        for i, c in enumerate(default_color_list):
            user_color = user_color_list[i]
            mask = generate_color_mask(img, c)
            # create a bitmap from the array
            bmp = potrace.Bitmap(mask)
            # trace the bitmap to a path
            path = bmp.trace()
            # iterate over path curves
            if len(path) > 0:
                svgpath = dwg.path(fill=color.web_string(user_color, mode=self.palette.mode))
                for curve in path:
                    start = curve.start_point
                    svgpath.push("M", start.x, start.y)
                    for segment in curve:
                        end = segment.end_point
                        if segment.is_corner:
                            c = segment.c
                            svgpath.push("L", c.x, c.y)
                            svgpath.push("L", end.x, end.y)
                        else:
                            c1 = segment.c1
                            c2 = segment.c2
                            svgpath.push("C", c1.x, c1.y, c2.x, c2.y, end.x, end.y)
                    svgpath.push("Z")
                dwg.add(svgpath)
        return dwg.tostring()


class PdfConverter:
    def __init__(self, notebook, palette=None):
        self.note = notebook
        self.palette = palette
        self.pagesize = A4

    def convert(self, page_number, vectorize=False, enable_link=False, enable_keyword=False, visibility_overlay=None, total_pages=None, max_workers=None):
        """Returns PDF data of the given page.

        Parameters
        ----------
        page_number : int
            page number to convert
        vectorize : bool
            convert handwriting to vector
        enable_link : bool
            enable page links and web links
        enable_keyword : bool
            enable page link where keyword has been identified
        visibility_overlay : dict
            layer visibility overlay, e.g. to exclude the background layer
        total_pages : int
            overrides the number of pages to convert when page_number < 0 (all pages),
            e.g. to drop trailing blank pages
        max_workers : int
            max workers for parallel conversion

        Returns
        -------
        data : bytes
            bytes of PDF data
        """
        if vectorize:
            converter = SvgConverter(self.note, self.palette)
            renderer_class = PdfConverter.SvgPageRenderer
        else:
            converter = ImageConverter(self.note, self.palette)
            renderer_class = PdfConverter.ImgPageRenderer
        imglist = self._create_image_list(converter, page_number, visibility_overlay=visibility_overlay, total_pages=total_pages, max_workers=max_workers)
        pdf_data = BytesIO()
        self._create_pdf(pdf_data, imglist, renderer_class, enable_link, enable_keyword)
        return pdf_data.getvalue()

    def _create_image_list(self, converter, page_number, visibility_overlay=None, total_pages=None, max_workers=None):
        imglist = []
        convert_func = partial(converter.convert, visibility_overlay=visibility_overlay)
        if page_number < 0:
            # convert all pages
            total = total_pages if total_pages is not None else self.note.get_total_pages()
            with ProcessPoolExecutor(max_workers=max_workers) as executor:
                imglist = list(executor.map(convert_func, range(total)))
        else:
            img = convert_func(page_number)
            imglist.append(img)
        return imglist

    def _create_pdf(self, buf, imglist, renderer_class, enable_link, enable_keyword):
        c = canvas.Canvas(buf, pagesize=self.pagesize)
        keywords = self.note.get_keywords()
        for n, img in enumerate(imglist):
            page = self.note.get_page(n)
            pageid = page.get_pageid()
            horizontal = page.get_orientation() == fileformat.Page.ORIENTATION_HORIZONTAL
            pagesize = landscape(self.pagesize) if horizontal else portrait(self.pagesize)
            c.setPageSize(pagesize)
            renderer = renderer_class(img, pagesize)
            renderer.draw(c)
            if enable_keyword:
                found = []
                for keyword in keywords:
                    if keyword.get_page_number() == n:
                        found.append(keyword)
                for i in found:
                    try:
                        c.bookmarkPage(pageid)
                        scaled_rect = self._calc_link_rect(i.get_rect(), renderer.get_scale())
                        c.textAnnotation(i.get_keyword(),scaled_rect)
                    except:
                        continue
            if enable_link:
                pageid = page.get_pageid()
                if pageid is not None:
                    c.bookmarkPage(pageid)
                    self._add_links(c, n, renderer.get_scale())
            c.showPage()
        c.save()

    def _add_links(self, cvs, page_number, scale):
        links = self.note.get_links()
        for link in links:
            if link.get_page_number() != page_number:
                continue
            if link.get_inout() == fileformat.Link.DIRECTION_IN:
                # ignore income link
                continue
            link_type = link.get_type()
            is_internal_link = link.get_fileid() == self.note.get_fileid()
            if link_type == fileformat.Link.TYPE_PAGE_LINK and is_internal_link:
                tag = link.get_pageid()
                scaled_rect = self._calc_link_rect(link.get_rect(), scale)
                cvs.linkAbsolute("Link", tag, scaled_rect)
            elif link_type == fileformat.Link.TYPE_WEB_LINK:
                encoded_url = link.get_filepath()
                url = base64.b64decode(encoded_url).decode()
                scaled_rect = self._calc_link_rect(link.get_rect(), scale)
                cvs.linkURL(url, scaled_rect)

    def _calc_link_rect(self, rect, scale):
        (left, top, right, bottom) = rect
        (scale_x, scale_y) = scale
        (w, h) = self.pagesize
        return (left * scale_x, h - top * scale_y, right * scale_x, h - bottom * scale_y)

    class SvgPageRenderer:
        def __init__(self, svg, pagesize):
            self.svg = svg
            self.pagesize = pagesize
            self.drawing = svg2rlg(BytesIO(bytes(svg, 'ascii')))
            (w, h) = pagesize
            (self.scale_x, self.scale_y) = (w / self.drawing.width, h / self.drawing.height)
            self.drawing.scale(self.scale_x, self.scale_y)

        def get_scale(self):
            return (self.scale_x, self.scale_y)

        def draw(self, cvs):
            renderPDF.draw(self.drawing, cvs, 0, 0)

    class ImgPageRenderer:
        def __init__(self, img, pagesize):
            if img.mode == 'RGBA':
                # flatten transparent (excluded) background onto white for PDF output
                background = Image.new('RGBA', img.size, color.RGB_WHITE)
                background.paste(img, mask=img)
                img = background.convert('RGB')
            self.img = img
            self.pagesize = pagesize

        def get_scale(self):
            (w, h) = self.pagesize
            return (w / self.img.width, h / self.img.height)

        def draw(self, cvs):
            (w, h) = self.pagesize
            cvs.drawInlineImage(self.img, 0, 0, width=w, height=h)


def fit_pdf_page_to_screen(page_size, screen_size):
    """Returns how the device lays out a PDF page on its screen.

    The device shows the visible area of a PDF page (its CropBox, after applying
    any /Rotate) as large as possible on the screen without changing its aspect
    ratio, centered along the axis that doesn't fill the screen. Handwriting in a
    mark file is stored in screen pixels relative to that layout.

    Parameters
    ----------
    page_size : tuple(float, float)
        displayed (i.e. after rotation) width and height of the PDF page in points
    screen_size : tuple(int, int)
        width and height of the mark page in pixels

    Returns
    -------
    scale : float
        screen pixels per PDF point
    offset : tuple(float, float)
        screen position (x, y) in pixels of the top-left corner of the PDF page
    """
    (page_width, page_height) = page_size
    (screen_width, screen_height) = screen_size
    scale = min(screen_width / page_width, screen_height / page_height)
    offset_x = (screen_width - page_width * scale) / 2
    offset_y = (screen_height - page_height * scale) / 2
    return scale, (offset_x, offset_y)


class MarkPdfConverter:
    """Overlays the handwriting of a mark file onto the PDF it annotates."""
    def __init__(self, notebook, pdf_file, palette=None):
        """
        Parameters
        ----------
        notebook : Notebook
            notebook object loaded from a mark file
        pdf_file : str or file-like object
            the PDF file that the mark file annotates
        palette : ColorPalette
            color palette of the handwriting
        """
        if not notebook.is_mark():
            raise ValueError('notebook must be loaded from a mark file')
        self.note = notebook
        self.pdf_file = pdf_file
        self.palette = palette

    def convert(self, page_number=-1, vectorize=False, max_workers=None):
        """Returns PDF data of the original PDF with handwriting drawn on it.

        Parameters
        ----------
        page_number : int
            0-based PDF page number to convert, or a minus value to convert all pages
        vectorize : bool
            convert handwriting to vector
        max_workers : int
            max workers for parallel conversion

        Returns
        -------
        data : bytes
            bytes of PDF data
        """
        reader = PdfReader(self.pdf_file)
        total_pdf_pages = len(reader.pages)
        if page_number >= total_pdf_pages:
            raise IndexError(f'page number out of range: {page_number}')

        # which mark page (if any) annotates each PDF page
        mark_pages = {}
        for i in range(self.note.get_total_pages()):
            pdf_page_number = self.note.get_page(i).get_pdf_page_number()
            if pdf_page_number is None:
                raise exceptions.UnsupportedFileFormat('cannot find PDF page numbers in mark file')
            if pdf_page_number >= total_pdf_pages:
                raise ValueError(f'mark file annotates page {pdf_page_number + 1} '
                                 f'but PDF has only {total_pdf_pages} pages')
            if page_number < 0 or pdf_page_number == page_number:
                mark_pages[pdf_page_number] = i

        if vectorize:
            converter = SvgConverter(self.note, self.palette)
        else:
            converter = ImageConverter(self.note, self.palette)
        vo = build_visibility_overlay(background=VisibilityOverlay.INVISIBLE)
        convert_func = partial(converter.convert, visibility_overlay=vo)
        mark_page_numbers = list(mark_pages.values())
        if len(mark_page_numbers) > 1:
            with ProcessPoolExecutor(max_workers=max_workers) as executor:
                inks = list(executor.map(convert_func, mark_page_numbers))
        else:
            inks = list(map(convert_func, mark_page_numbers))
        inks = dict(zip(mark_page_numbers, inks))

        writer = PdfWriter(clone_from=reader)
        for pdf_page_number, mark_page_number in mark_pages.items():
            pdf_page = writer.pages[pdf_page_number]
            ink = inks[mark_page_number]
            overlay = self._create_overlay(pdf_page, ink, vectorize)
            if overlay is not None:
                self._merge_overlay(pdf_page, overlay)
        if page_number >= 0:
            for i in reversed(range(total_pdf_pages)):
                if i != page_number:
                    writer.remove_page(i)
        for pdf_page in writer.pages:
            pdf_page.compress_content_streams()
        pdf_data = BytesIO()
        writer.write(pdf_data)
        return pdf_data.getvalue()

    def _create_overlay(self, pdf_page, ink, vectorize):
        """Returns a single page PDF with the handwriting of the given PDF page.

        The overlay page has the same size as the CropBox of the PDF page, without
        rotation, so it can be merged straight onto it. Returns None if the page
        has no handwriting.
        """
        crop_width = float(pdf_page.cropbox.width)
        crop_height = float(pdf_page.cropbox.height)
        rotation = pdf_page.rotation % 360
        if rotation in (90, 270):
            (page_width, page_height) = (crop_height, crop_width)
        else:
            (page_width, page_height) = (crop_width, crop_height)

        if vectorize:
            drawing = svg2rlg(BytesIO(bytes(ink, 'ascii')))
            screen_size = (drawing.width, drawing.height)
        else:
            screen_size = ink.size
        (screen_width, screen_height) = screen_size
        scale, (offset_x, offset_y) = fit_pdf_page_to_screen((page_width, page_height), screen_size)

        if not vectorize:
            if ink.mode != 'RGBA':
                ink = ink.convert('RGBA')
            # only keep the handwriting that's on the PDF page
            page_box = (max(0, int(offset_x)), max(0, int(offset_y)),
                        min(screen_width, int(offset_x + page_width * scale + 1)),
                        min(screen_height, int(offset_y + page_height * scale + 1)))
            bbox = ink.getchannel('A').crop(page_box).getbbox()
            if bbox is None:
                return None
            bbox = (bbox[0] + page_box[0], bbox[1] + page_box[1], bbox[2] + page_box[0], bbox[3] + page_box[1])

        buf = BytesIO()
        c = canvas.Canvas(buf, pagesize=(crop_width, crop_height))
        # from here on, draw in the coordinates of the page as displayed
        if rotation == 90:
            c.translate(crop_width, 0)
        elif rotation == 180:
            c.translate(crop_width, crop_height)
        elif rotation == 270:
            c.translate(0, crop_height)
        c.rotate(rotation)
        clip = c.beginPath()
        clip.rect(0, 0, page_width, page_height)
        c.clipPath(clip, stroke=0, fill=0)
        # convert a screen position (in pixels, y downwards) to a page position (in points, y upwards)
        def to_page(x, y):
            return ((x - offset_x) / scale, page_height - (y - offset_y) / scale)
        if vectorize:
            (x, y) = to_page(0, screen_height)
            c.translate(x, y)
            c.scale(1 / scale, 1 / scale)
            renderPDF.draw(drawing, c, 0, 0)
        else:
            (left, top, right, bottom) = bbox
            (x, y) = to_page(left, bottom)
            c.drawImage(ImageReader(ink.crop(bbox)), x, y,
                        width=(right - left) / scale, height=(bottom - top) / scale,
                        mask='auto')
        c.showPage()
        c.save()
        buf.seek(0)

        return PdfReader(buf).pages[0]

    def _merge_overlay(self, pdf_page, overlay):
        cropbox = pdf_page.cropbox
        transformation = Transformation().translate(float(cropbox.left), float(cropbox.bottom))
        pdf_page.merge_transformed_page(overlay, transformation, over=True)


class TextConverter:
    def __init__(self, notebook, palette=None):
        self.note = notebook
        self.palette = palette

    def convert(self, page_number):
        """Returns text of the given page if available.

        Text elements are sorted top-to-bottom and joined intelligently
        with newlines and spaces based on vertical spacing.

        Parameters
        ----------
        page_number : int
            page number to convert

        Returns
        -------
        string
            a recognized text if available, otherwise None
        """
        if not self.note.is_realtime_recognition():
            return None
        page = self.note.get_page(page_number)
        if page.get_recogn_status() != fileformat.Page.RECOGNSTATUS_DONE:
            return None
        binary = page.get_recogn_text()
        decoder = Decoder.TextDecoder()
        elements = decoder.decode(binary)
        if elements is None:
            return None

        # Sort elements by y-position (top to bottom)
        elements.sort(key=lambda e: e['y'])

        # Join elements intelligently based on vertical spacing
        result = []
        for i, elem in enumerate(elements):
            if i > 0:
                prev_elem = elements[i-1]
                prev_text = prev_elem['label'].rstrip()

                # Check vertical gap between elements
                y_gap = elem['y'] - prev_elem['y']

                # Use newline if vertical gap >3 units
                if y_gap > 3:
                    result.append('\n')
                else:
                    result.append(' ')
            result.append(elem['label'])

        text = ''.join(result)

        # Fix spacing around punctuation (preserve newlines)
        fixed_lines = []
        for line in text.split('\n'):
            # Remove space before closing punctuation
            line = re.sub(r' +([,.)!?;:\]])', r'\1', line)
            # Remove space after opening punctuation
            line = re.sub(r'([\[(]) +', r'\1', line)

            # Fix spaces between quotes and words
            line = re.sub(r'"\s+(\w)', r'"\1', line)
            line = re.sub(r'(\w)\s+"', r'\1"', line)
            line = re.sub(r'(\w)"(\w)', r'\1 "\2', line)

            # Fix double spaces
            line = re.sub(r' {2,}', r' ', line)
            line = line.strip()
            if line:  # Only add non-empty lines
                fixed_lines.append(line)

        text = '\n'.join(fixed_lines)

        return text if text else None

