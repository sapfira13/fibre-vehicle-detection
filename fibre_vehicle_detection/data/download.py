"""Getting the raw DAS recordings: DVC first, the public archive as a fallback."""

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

logger = logging.getLogger(__name__)


def has_split_data(split_dir: Path, das_subdir: str, query_file: str) -> bool:
    """Check that a split folder holds DAS chunks and a query index."""
    das_dir = split_dir / das_subdir
    return (split_dir / query_file).is_file() and any(das_dir.glob("UTC_*"))


def pull_with_dvc(target: Path, remote: str) -> bool:
    """Pull a DVC-tracked path; return False when DVC cannot provide it."""
    try:
        Repo(str(PROJECT_ROOT)).pull(targets=[str(target)], remote=remote)
    except DvcException as error:
        logger.warning("DVC pull of %s from '%s' failed: %s", target, remote, error)
        return False
    return True


def download_data(public_url: str, raw_dir: Path, timeout_seconds: int) -> None:
    """Download the public archive with the training split and unpack it."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as temp_dir:
        archive_path = Path(temp_dir) / "das_data.zip"
        logger.info("Downloading %s", public_url)
        with (
            urllib.request.urlopen(public_url, timeout=timeout_seconds) as response,
            archive_path.open("wb") as archive_file,
        ):
            shutil.copyfileobj(response, archive_file)
        with zipfile.ZipFile(archive_path) as archive:
            archive.extractall(raw_dir)


def ensure_raw_data(data_cfg: DictConfig) -> Path:
    """Make sure the training split is on disk and return the raw data folder."""
    raw_dir = resolve_path(data_cfg.raw_dir)
    split_dir = raw_dir / data_cfg.train_split
    if has_split_data(split_dir, data_cfg.das_subdir, data_cfg.query_file):
        return raw_dir
    if pull_with_dvc(raw_dir, data_cfg.dvc_remote) and has_split_data(
        split_dir, data_cfg.das_subdir, data_cfg.query_file
    ):
        return raw_dir
    download_data(data_cfg.public_url, raw_dir, data_cfg.download_timeout_seconds)
    if not has_split_data(split_dir, data_cfg.das_subdir, data_cfg.query_file):
        raise FileNotFoundError(f"No DAS data found in {split_dir} after download")
    return raw_dir
