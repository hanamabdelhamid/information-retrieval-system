"""Project paths.

Nothing here is tied to one dataset: a dataset is simply a folder of ``.txt``
files, and every result is written to ``outputs/<folder name>/``.
"""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent   # repo root
DATA_ROOT = BASE_DIR / "data"
OUTPUT_ROOT = BASE_DIR / "outputs"

# Dataset used when no --data option is given.
DATA_DIR = DATA_ROOT / "business"


def output_dir_for(data_dir):
    """Folder that receives every result for one dataset."""

    return OUTPUT_ROOT / Path(data_dir).resolve().name


OUTPUT_DIR = output_dir_for(DATA_DIR)
