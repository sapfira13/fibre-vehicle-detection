"""Global constants that are not expected to change."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = PROJECT_ROOT / "configs"
CONFIG_NAME = "config"

MICROSECONDS_PER_SECOND = 1_000_000

FEATURE_NAMES = ("log_phase_rms", "abs_phase_step", "valid_fraction")
FEATURES_FILE_KEY = "features"
EDGES_FILE_KEY = "column_right_edges_us"
