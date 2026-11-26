import json
from pathlib import Path

def index_path_for(output_dir):
    return Path(output_dir) / "index" / "positional_index.json"

def _fingerprint_path(index_path):
    return Path(index_path).with_name("dataset_fingerprint.json")

def save_fingerprint(index_path, fingerprint):
    _fingerprint_path(index_path).write_text(
        json.dumps({"fingerprint": fingerprint}), encoding="utf-8"
    )

def read_fingerprint(index_path):
    path = _fingerprint_path(index_path)
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8")).get("fingerprint")
    except (ValueError, AttributeError):
        return None


def save_index(index, path):
    path = Path(path)
    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    temporary_path = path.with_name(path.name + ".tmp")

    with temporary_path.open("w", encoding="utf-8") as file:
        json.dump(
            index,
            file,
            indent=4,
            ensure_ascii=False
        )

    temporary_path.replace(path)


def load_index(path):
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(
            f"Positional index not found: {path}"
        )

    with path.open("r", encoding="utf-8") as file:
        index = json.load(file)

    if not isinstance(index, dict):
        raise ValueError("Invalid positional index structure.")

    for term, documents in index.items():

        if not isinstance(term, str) or not isinstance(documents, dict):
            raise ValueError(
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


    return index
