"""Tests for choosing the `convert` output type."""

import argparse
import unittest

from supernotelib.cmds.supernote_tool import get_convert_type


def args(output, type=None):
    return argparse.Namespace(output=output, type=type)


class TestGetConvertType(unittest.TestCase):
    def test_inferred_from_extension(self):
        for t in ['png', 'svg', 'pdf', 'txt']:
            with self.subTest(type=t):
                self.assertEqual(get_convert_type(args(f'out.{t}')), t)

    def test_extension_is_case_insensitive(self):
        self.assertEqual(get_convert_type(args('out.PDF')), 'pdf')

    def test_extension_of_path_with_dots(self):
        self.assertEqual(get_convert_type(args('my.notes/out.v2.svg')), 'svg')

    def test_defaults_to_png(self):
        self.assertEqual(get_convert_type(args('out')), 'png')
        self.assertEqual(get_convert_type(args('out.jpg')), 'png')
        self.assertEqual(get_convert_type(args('my.pdf/out')), 'png')

    def test_explicit_type_wins_over_extension(self):
        self.assertEqual(get_convert_type(args('out.pdf', type='png')), 'png')


if __name__ == '__main__':
    unittest.main()
