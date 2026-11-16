import json
from src.config import OUTPUT_DIR
from src.indexing.document_loader import load_documents
from src.indexing.positional_index import build_positional_index

INDEX_FILE = OUTPUT_DIR / "index" / "positional_index.json"

''' Creates the necessary folders if they don't already exist.
    converts the Python dictionary into a JSON-formatted string.
    indent=2 makes the JSON easier to read by adding indentation.
'''
def save_index(index, path=INDEX_FILE):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(index, indent=2),encoding="utf-8")


def load_index(path=INDEX_FILE):
    return json.loads(path.read_text(encoding="utf-8"))


def format_index(index):
    lines = []
    for term in sorted(index):
        postings = "; ".join(
            f"{doc}: {', '.join(str(p) for p in pos)}"
            for doc, pos in index[term].items()
        )
        lines.append(f"{term:<14}{postings}")
    return "\n".join(lines)


if __name__ == "__main__":

    index = build_positional_index(load_documents())
    save_index(index)
    print(f"Positional Index ({len(index)} terms)\n")
    print(format_index(index))
    print(f"\nSaved to {INDEX_FILE}")