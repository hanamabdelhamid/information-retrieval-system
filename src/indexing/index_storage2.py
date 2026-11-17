
import json
from pathlib import Path

from src.config import OUTPUT_DIR

#from src.indexing.positional_index import build_positional_index

INDEX_FILE = OUTPUT_DIR / "index" / "positional_index.json"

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


def format_index(index):
    """
    Format the positional index for terminal display.
    """

    lines = []

    for term in sorted(index):

        postings = "; ".join(
            f"{doc}: {', '.join(str(p) for p in positions)}"
            for doc, positions in sorted(
                index[term].items(),
                key=lambda item: (
                    int(item[0][1:])
                    if item[0][1:].isdigit()
                    else float("inf"),
                    item[0]
                )
            )
        )

        lines.append(f"{term:<14}{postings}")

    return "\n".join(lines)


if __name__ == "__main__":
    from src.indexing.positional_index import build_positional_index

    index = build_positional_index()
    save_index(index)

    print(f"Positional Index ({len(index)} terms)\n")
    print(format_index(index))
    print(f"\nSaved to {INDEX_FILE}")
