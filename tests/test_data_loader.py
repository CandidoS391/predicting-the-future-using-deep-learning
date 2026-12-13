"""Exercise the UCI archive workflow using a small in-memory release."""

import hashlib
from io import BytesIO
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pytest

from src import data_loader


def make_archive(text):
    """Include the unrelated metadata member present in the real archive."""
    buffer = BytesIO()
    with ZipFile(buffer, "w") as archive:
        archive.writestr("__MACOSX/._LD2011_2014.txt", "metadata")
        archive.writestr("LD2011_2014.txt", text)
    return buffer.getvalue()


TEXT = (
    '"";"MT_001";"MT_002"\n'
    '"2011-01-01 00:15:00";0;3,25\n'
    '"2011-01-01 00:30:00";1,5;2\n'
)


@pytest.fixture
def release(monkeypatch):
    """Configure two timestamps and two clients without network requests."""
    monkeypatch.setattr(data_loader, "CLIENTS", ["MT_001", "MT_002"])
    monkeypatch.setattr(data_loader, "TIMESTAMPS", data_loader.TIMESTAMPS[:2])
    requests = []

    def configure(text):
        content = make_archive(text)
        monkeypatch.setattr(data_loader, "SHA256", hashlib.sha256(content).hexdigest())

        def download(url, timeout):
            requests.append(url)
            return BytesIO(content)

        monkeypatch.setattr(data_loader, "urlopen", download)

    configure(TEXT)
    return requests, configure


def test_download_parse_and_reuse_cache(tmp_path, release):
    requests, _ = release
    directory = tmp_path / "data"
    first = data_loader.load_electricity(directory)
    second = data_loader.load_electricity(directory)
    assert requests == [data_loader.URL]
    expected = pd.DataFrame(
        [[0, 3.25], [1.5, 2]],
        index=pd.date_range("2011-01-01 00:15", periods=2, freq="15min", name="interval_end"),
        columns=["MT_001", "MT_002"], dtype=np.float32,
    )
    pd.testing.assert_frame_equal(first, expected)
    pd.testing.assert_frame_equal(second, expected)


def test_corrupt_cache_is_replaced(tmp_path, release):
    (tmp_path / "electricity.zip").write_bytes(b"truncated")
    data_loader.load_electricity(tmp_path)
    assert len(release[0]) == 1
    assert data_loader._checksum(tmp_path / "electricity.zip") == data_loader.SHA256


def test_failed_verification_does_not_publish_archive(tmp_path, release, monkeypatch):
    monkeypatch.setattr(data_loader, "SHA256", "invalid")
    with pytest.raises(ValueError, match="checksum"):
        data_loader.load_electricity(tmp_path)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    ("text", "message"),
    [
        (TEXT.replace("MT_002", "MT_003"), "client columns"),
        (TEXT.replace("00:30", "00:15"), "timestamp grid"),
        (TEXT.rsplit("\n", 2)[0], "Incomplete"),
    ],
)
def test_rejects_unexpected_schema_or_grid(tmp_path, release, text, message):
    _, configure = release
    configure(text)
    with pytest.raises(ValueError, match=message):
        data_loader.load_electricity(tmp_path)
