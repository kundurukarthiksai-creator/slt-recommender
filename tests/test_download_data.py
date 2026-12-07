"""Offline tests for authenticated and integrity-checked dataset downloads."""
import hashlib
import io
from pathlib import Path
import ssl
import tempfile
import unittest
from unittest.mock import patch
from urllib.request import HTTPSHandler, Request
from zipfile import ZIP_DEFLATED, ZipFile

from src import download_data as downloader


def fixture_archive(ratings=b'1\t1\t5\t0\n'):
    stream = io.BytesIO()
    with ZipFile(stream, 'w', ZIP_DEFLATED) as archive:
        archive.writestr('ml-100k/u.data', ratings)
    return stream.getvalue(), ratings


class DownloadTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.destination = Path(self.temp.name) / 'data' / 'ml-100k.zip'
        self.archive, self.ratings = fixture_archive()
        patcher = patch.multiple(
            downloader,
            ZIP_SHA256=hashlib.sha256(self.archive).hexdigest(),
            RATINGS_SHA256=hashlib.sha256(self.ratings).hexdigest(),
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_verified_download_uses_tls_and_installs_archive(self):
        with patch.object(downloader, 'build_opener') as build:
            build.return_value.open.return_value = io.BytesIO(self.archive)
            result = downloader.download_data(self.destination)
        self.assertEqual(result, self.destination)
        self.assertEqual(result.read_bytes(), self.archive)
        https_handler, redirect_handler = build.call_args.args
        self.assertIsInstance(https_handler, HTTPSHandler)
        self.assertIsInstance(redirect_handler, downloader.HTTPSOnlyRedirect)
        self.assertEqual(https_handler._context.verify_mode, ssl.CERT_REQUIRED)
        self.assertTrue(https_handler._context.check_hostname)
        request = build.return_value.open.call_args.args[0]
        self.assertEqual(request.full_url, downloader.DATA_URL)

    def test_existing_valid_archive_is_reused_without_network(self):
        self.destination.parent.mkdir()
        self.destination.write_bytes(self.archive)
        with patch.object(downloader, 'build_opener') as build:
            self.assertEqual(downloader.download_data(self.destination), self.destination)
            build.assert_not_called()

    def test_existing_invalid_archive_is_preserved_without_force(self):
        self.destination.parent.mkdir()
        self.destination.write_bytes(b'keep original')
        with patch.object(downloader, 'build_opener') as build:
            with self.assertRaisesRegex(ValueError, 'not changed'):
                downloader.download_data(self.destination)
            build.assert_not_called()
        self.assertEqual(self.destination.read_bytes(), b'keep original')

    def test_force_replaces_invalid_archive_only_after_verification(self):
        self.destination.parent.mkdir()
        self.destination.write_bytes(b'keep original')
        with patch.object(downloader, 'build_opener') as build:
            build.return_value.open.return_value = io.BytesIO(b'bad download')
            with self.assertRaisesRegex(ValueError, 'SHA-256'):
                downloader.download_data(self.destination, force=True)
        self.assertEqual(self.destination.read_bytes(), b'keep original')
        with patch.object(downloader, 'build_opener') as build:
            build.return_value.open.return_value = io.BytesIO(self.archive)
            downloader.download_data(self.destination, force=True)
        self.assertEqual(self.destination.read_bytes(), self.archive)
        self.assertEqual(list(self.destination.parent.glob('.ml-100k-*.tmp')), [])

    def test_invalid_new_download_does_not_install_or_leave_temporary_file(self):
        with patch.object(downloader, 'build_opener') as build:
            build.return_value.open.return_value = io.BytesIO(b'not a valid archive')
            with self.assertRaisesRegex(ValueError, 'SHA-256'):
                downloader.download_data(self.destination)
        self.assertFalse(self.destination.exists())
        self.assertEqual(list(self.destination.parent.glob('.ml-100k-*.tmp')), [])

    def test_file_created_during_download_is_not_overwritten(self):
        def competing_file(*args, **kwargs):
            self.destination.write_bytes(b'concurrent file')
            return io.BytesIO(self.archive)

        with patch.object(downloader, 'build_opener') as build:
            build.return_value.open.side_effect = competing_file
            with self.assertRaises(FileExistsError):
                downloader.download_data(self.destination)
        self.assertEqual(self.destination.read_bytes(), b'concurrent file')
        self.assertEqual(list(self.destination.parent.glob('.ml-100k-*.tmp')), [])

    def test_oversized_download_is_rejected(self):
        with patch.object(downloader, 'MAX_DOWNLOAD_BYTES', 3), \
             patch.object(downloader, 'build_opener') as build:
            build.return_value.open.return_value = io.BytesIO(b'too large')
            with self.assertRaisesRegex(ValueError, 'size limit'):
                downloader.download_data(self.destination)
        self.assertFalse(self.destination.exists())

    def test_ratings_checksum_is_checked_separately(self):
        self.destination.parent.mkdir()
        self.destination.write_bytes(self.archive)
        with patch.object(downloader, 'RATINGS_SHA256', 'wrong'):
            with self.assertRaisesRegex(ValueError, 'ratings SHA-256'):
                downloader.verify_archive(self.destination)

    def test_refuses_http_redirect(self):
        redirect = downloader.HTTPSOnlyRedirect()
        with self.assertRaisesRegex(ValueError, 'non-HTTPS'):
            redirect.redirect_request(Request(downloader.DATA_URL), None, 302,
                                      'Found', {}, 'http://example.com/data.zip')


if __name__ == '__main__':
    unittest.main()
