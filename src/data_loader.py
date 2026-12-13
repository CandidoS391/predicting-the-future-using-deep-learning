"""Retrieve and parse UCI ElectricityLoadDiagrams20112014 (dataset 321)."""

import hashlib
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
URL = "https://archive.ics.uci.edu/static/public/321/electricityloaddiagrams20112014.zip"
SHA256 = "f6c4d0e0df12ecdb9ea008dd6eef3518adb52c559d04a9bac2e1b81dcfc8d4e1"
CLIENTS = [f"MT_{number:03d}" for number in range(1, 371)]
TIMESTAMPS = pd.date_range("2011-01-01 00:15", "2015-01-01", freq="15min")


def _checksum(path):
    """Hash the archive without reading it all into memory."""
    with path.open("rb") as archive:
        return hashlib.file_digest(archive, "sha256").hexdigest()


def _cached_archive(directory):
    """Publish a download atomically after checking the UCI archive digest."""
    directory.mkdir(parents=True, exist_ok=True)
    archive = directory / "electricity.zip"
    if archive.is_file() and _checksum(archive) == SHA256:
        return archive

    with TemporaryDirectory(dir=directory) as staging:
        download = Path(staging) / archive.name
        with urlopen(URL, timeout=120) as response, download.open("wb") as output:
            shutil.copyfileobj(response, output, length=1024 * 1024)
        if _checksum(download) != SHA256:
            raise ValueError("Unexpected UCI archive checksum. Verify the source release.")
        download.replace(archive)
    return archive


def load_electricity(data_dir=DATA_DIR):
    """Load UCI 321 as a (140256, 370) float32 DataFrame of kW readings.

    The raw ZIP is cached in data_dir. Stream the text member in chunks,
    retaining the source's naive Portuguese quarter-hour end labels and zeros.
    Raise ValueError if the client order or time grid differs from the release.
    """
    archive = _cached_archive(Path(data_dir))
    values = np.empty((len(TIMESTAMPS), len(CLIENTS)), dtype=np.float32)
    start = 0
    with ZipFile(archive) as source, source.open("LD2011_2014.txt") as stream:
        with pd.read_csv(
            stream, sep=";", decimal=",", index_col=0, parse_dates=[0],
            date_format="%Y-%m-%d %H:%M:%S", chunksize=4096,
            dtype=dict.fromkeys(CLIENTS, np.float32),
        ) as chunks:
            for chunk in chunks:
                stop = start + len(chunk)
                if list(chunk.columns) != CLIENTS:
                    raise ValueError("Unexpected UCI client columns or order")
                if not chunk.index.equals(TIMESTAMPS[start:stop]):
                    raise ValueError("Unexpected UCI timestamp grid")
                values[start:stop] = chunk.to_numpy(copy=False)
                start = stop
    if start != len(TIMESTAMPS):
        raise ValueError("Incomplete UCI time series")
    return pd.DataFrame(values, index=TIMESTAMPS.rename("interval_end"), columns=CLIENTS)
