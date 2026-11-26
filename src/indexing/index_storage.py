import json
from pathlib import Path

from src.config import OUTPUT_DIR

INDEX_FILE = OUTPUT_DIR / "index" / "positional_index.json"


def index_path_for(output_dir):
    """Where the positional index of one dataset is stored."""

    return Path(output_dir) / "index" / "positional_index.json"

''' Creates the necessary folders if they don't already exist.
    converts the Python dictionary into a JSON-formatted string.
    indent=2 makes the JSON easier to read by adding indentation.
'''

def save_index(index, path=INDEX_FILE):
    """
    Save the positional index to a JSON file.
    """

    path = Path(path)
    path.parent.mkdir(
        parents=True, 
        exist_ok=True
    )

    ## Write to a temporary file first
    temporary_path = path.with_name(path.name + ".tmp")

    with temporary_path.open("w", encoding="utf-8") as file:
        json.dump(
            index,
            file,
            indent=4,
            ensure_ascii=False
        )

    ## Replace the original file after successful writing
    temporary_path.replace(path)

    print(f"Index saved successfully: {path}")

def load_index(path=INDEX_FILE):
    """
    Load and validate the positional index from JSON.
    """

    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(
            f"Positional index not found: {path}"
        )

    with path.open("r", encoding="utf-8") as file:
        index = json.load(file)

    if not isinstance(index, dict):
        raise ValueError("Invalid positional index structure.")  # noqa: TRY004

    for term, documents in index.items():

        if not isinstance(term, str) or not isinstance(documents, dict):
            raise ValueError(  # noqa: TRY004
                f"Invalid structure for term: {term}"
            )

        for doc_id, positions in documents.items():

            if (
                not isinstance(doc_id, str)
                or not isinstance(positions, list)
                or not positions
            ):
                raise ValueError(
                    f"Invalid posting for term '{term}' "
                    f"in document '{doc_id}'."
                )

            if any(
                isinstance(p, bool)
                or not isinstance(p, int)
                or p <= 0
                for p in positions
            ):
                raise ValueError(
                    f"Invalid positions for term '{term}' "
                    f"in document '{doc_id}'."
                )

            if positions != sorted(positions):
                raise ValueError(
                    f"Unsorted positions for term '{term}' "
                    f"in document '{doc_id}'."
                )

    print(f"Index loaded successfully: {path}")

    return index
