"""Helpers for project-relative paths."""

from pathlib import Path

from fibre_vehicle_detection.constants import PROJECT_ROOT


def resolve_path(path_value: str | Path) -> Path:
    """Return an absolute path; relative paths are taken from the project root."""
    path = Path(path_value)
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path
