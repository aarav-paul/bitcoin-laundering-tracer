import hashlib

import pytest

from tracer import download
from tracer.download import DataFile, fetch, is_valid

CONTENT = b"txId,class\n1,3\n"


@pytest.fixture
def source(tmp_path, monkeypatch):
    """Serve downloads from a local file instead of Google Drive."""
    path = tmp_path / "source.csv"
    path.write_bytes(CONTENT)
    monkeypatch.setattr(download, "URL", path.as_uri())
    return path


@pytest.fixture
def expected():
    return DataFile("t.csv", "id", len(CONTENT), hashlib.sha256(CONTENT).hexdigest())


def test_good_download_is_kept(source, expected, tmp_path):
    raw = tmp_path / "raw"
    fetch(expected, raw)
    assert (raw / "t.csv").read_bytes() == CONTENT


def test_corrupt_download_is_rejected_and_cleaned_up(source, expected, tmp_path):
    raw = tmp_path / "raw"
    source.write_bytes(CONTENT.replace(b"3", b"1"))  # same size, one label flipped
    with pytest.raises(ValueError, match="checksum"):
        fetch(expected, raw)
    assert list(raw.iterdir()) == []


def test_valid_file_is_not_downloaded_again(source, expected, tmp_path):
    raw = tmp_path / "raw"
    fetch(expected, raw)
    source.unlink()  # a second download would now fail
    fetch(expected, raw)
    assert is_valid(raw / "t.csv", expected)
