"""Getting the raw recordings: DVC first, the public archives as a fallback."""

import logging
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path

from dvc.exceptions import DvcException
from dvc.repo import Repo
from omegaconf import DictConfig

from fibre_vehicle_detection.constants import PROJECT_ROOT
from fibre_vehicle_detection.paths import resolve_path

LOGGER = logging.getLogger(__name__)


def has_split_data(split_dir: Path, sensor_subdirs: list[str], query_file: str) -> bool:
    """Check that a split folder holds a query index and non-empty sensor folders."""
    if not (split_dir / query_file).is_file():
        return False
    return all(
        (split_dir / subdir).is_dir() and any((split_dir / subdir).iterdir())
        for subdir in sensor_subdirs
    )


def pull_with_dvc(target: Path, remote: str) -> bool:
    """Pull a DVC-tracked path; return False when DVC cannot provide it."""
    try:
        Repo(str(PROJECT_ROOT)).pull(targets=[str(target)], remote=remote)
    except DvcException as error:
        LOGGER.warning("DVC pull of %s from '%s' failed: %s", target, remote, error)
        return False
    return True


def download_data(public_urls: list[str], raw_dir: Path, timeout_seconds: int) -> None:
    """Download the public archives of the training split and unpack them."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as temp_dir:
        for public_url in public_urls:
            archive_path = Path(temp_dir) / Path(public_url).name
            LOGGER.info("Downloading %s", public_url)
            with (
                urllib.request.urlopen(public_url, timeout=timeout_seconds) as response,
                archive_path.open("wb") as archive_file,
            ):
                shutil.copyfileobj(response, archive_file)
            with zipfile.ZipFile(archive_path) as archive:
                archive.extractall(raw_dir)


def ensure_raw_data(data_cfg: DictConfig, sensor_subdirs: list[str]) -> Path:
    """Make sure the training split has the sensor folders; return the raw data folder."""
    raw_dir = resolve_path(data_cfg.raw_dir)
    split_dir = raw_dir / data_cfg.train_split
    subdirs = list(sensor_subdirs)
    if has_split_data(split_dir, subdirs, data_cfg.query_file):
        return raw_dir
    if pull_with_dvc(raw_dir, data_cfg.dvc_remote) and has_split_data(
        split_dir, subdirs, data_cfg.query_file
    ):
        return raw_dir
    download_data(list(data_cfg.public_urls), raw_dir, data_cfg.download_timeout_seconds)
    if not has_split_data(split_dir, subdirs, data_cfg.query_file):
        raise FileNotFoundError(f"No {subdirs} data found in {split_dir} after download")
    return raw_dir
