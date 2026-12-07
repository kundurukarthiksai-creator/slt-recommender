"""Download and verify the official MovieLens 100K archive over HTTPS.

Run ``python -m src.download_data`` from the repository root. The archive is
stored under the ignored ``data/`` directory and is never added to the repo.
"""
from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import ssl
import tempfile
from urllib.error import URLError
from urllib.parse import urlparse
from urllib.request import HTTPRedirectHandler, HTTPSHandler, Request, build_opener
from zipfile import BadZipFile, ZipFile

import certifi


DATA_URL = 'https://files.grouplens.org/datasets/movielens/ml-100k.zip'
ZIP_SHA256 = '50d2a982c66986937beb9ffb3aa76efe955bf3d5c6b761f4e3a7cd717c6a3229'
RATINGS_SHA256 = '06416e597f82b7342361e41163890c81036900f418ad91315590814211dca490'
MAX_DOWNLOAD_BYTES = 25 * 1024 * 1024


class HTTPSOnlyRedirect(HTTPRedirectHandler):
    """Do not follow redirects that would downgrade transport to HTTP."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if urlparse(newurl).scheme.lower() != 'https':
            raise ValueError('Refusing a non-HTTPS download redirect.')
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def verify_archive(path: Path) -> None:
    """Verify the exact archive and its ratings file before using either."""
    digest = hashlib.sha256()
    with path.open('rb') as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b''):
            digest.update(chunk)
    if digest.hexdigest() != ZIP_SHA256:
        raise ValueError('MovieLens archive SHA-256 did not match the expected value.')
    try:
        with ZipFile(path) as archive:
            if archive.testzip() is not None:
                raise ValueError('MovieLens archive failed its ZIP integrity check.')
            digest = hashlib.sha256()
            with archive.open('ml-100k/u.data') as ratings:
                for chunk in iter(lambda: ratings.read(1024 * 1024), b''):
                    digest.update(chunk)
    except (BadZipFile, KeyError) as exc:
        raise ValueError('The downloaded file is not the expected MovieLens 100K archive.') from exc
    if digest.hexdigest() != RATINGS_SHA256:
        raise ValueError('MovieLens ratings SHA-256 did not match the expected value.')


def download_data(destination: str | Path = 'data/ml-100k.zip', *, force: bool = False) -> Path:
    """Download with certificate and hostname verification, then atomically install.

    A valid existing file is reused. An invalid existing file is preserved
    unless ``force`` is true; even then it is replaced only after the new
    download passes all integrity checks. No dataset files are extracted.
    """
    destination = Path(destination)
    if destination.exists():
        if not destination.is_file():
            raise ValueError(f'Destination is not a regular file: {destination}')
        try:
            verify_archive(destination)
        except (OSError, ValueError) as exc:
            if not force:
                raise ValueError(f'Existing file failed verification: {destination}. '
                                 'It was not changed; pass --force to replace it.') from exc
        else:
            return destination

    destination.parent.mkdir(parents=True, exist_ok=True)
    context = ssl.create_default_context(cafile=certifi.where())
    opener = build_opener(HTTPSHandler(context=context), HTTPSOnlyRedirect())
    request = Request(DATA_URL, headers={'User-Agent': 'slt-recommender/1.0'})
    temp_path = None
    try:
        # Use the target directory so the final move stays on one filesystem.
        with tempfile.NamedTemporaryFile(prefix='.ml-100k-', suffix='.tmp',
                                         dir=destination.parent, delete=False) as temp:
            temp_path = Path(temp.name)
            size = 0
            with opener.open(request, timeout=60) as response:
                while True:
                    chunk = response.read(1024 * 1024)
                    if not chunk:
                        break
                    size += len(chunk)
                    if size > MAX_DOWNLOAD_BYTES:
                        raise ValueError('Download exceeded the expected archive size limit.')
                    temp.write(chunk)
        verify_archive(temp_path)
        if force:
            os.replace(temp_path, destination)
        else:
            # A hard link fails if the target appears concurrently; unlike
            # os.replace it never overwrites a file without explicit --force.
            os.link(temp_path, destination)
            temp_path.unlink()
        temp_path = None
        return destination
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('data/ml-100k.zip'),
                        help='Archive destination (default: data/ml-100k.zip)')
    parser.add_argument('--force', action='store_true',
                        help='Replace an existing invalid file after verification')
    args = parser.parse_args()
    try:
        path = download_data(args.output, force=args.force)
    except (OSError, ValueError, URLError) as exc:
        parser.exit(1, f'Download failed: {exc}\n')
    print(f'Verified MovieLens 100K archive: {path}')


if __name__ == '__main__':
    main()
