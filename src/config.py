from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_ROOT = BASE_DIR / "data"
OUTPUT_ROOT = BASE_DIR / "outputs"

DATA_DIR = DATA_ROOT / "business"

def output_dir_for(data_dir):
    return OUTPUT_ROOT / Path(data_dir).resolve().name
