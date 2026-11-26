"""Dataset discovery: which documents exist and how they are named.

A document ID is the file name without ``.txt`` (``d1.txt`` -> ``d1``), so a
dataset may use any file names and any number of documents.
"""

import re
from pathlib import Path


def natural_key(doc_id):
    """Sort key that puts ``d2`` before ``d10`` (and works for any name)."""

    return [
        int(part) if part.isdigit() else part
        for part in re.split(r"(\d+)", doc_id)
    ]


def sort_doc_ids(doc_ids):
    return sorted(doc_ids, key=natural_key)


def tokenize(text):
    """Project tokenization: lowercase, split on whitespace."""

    return text.lower().split()


def discover_documents(data_dir):
    """Return ``{doc_id: path}`` for every ``.txt`` file, in natural order."""

    data_dir = Path(data_dir)
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Dataset folder not found: {data_dir}")

    paths = {path.stem: path for path in data_dir.glob("*.txt")}
    if not paths:
        raise ValueError(f"No .txt documents found in: {data_dir}")

    return {doc_id: paths[doc_id] for doc_id in sort_doc_ids(paths)}


def read_documents(data_dir):
    """Return ``{doc_id: [tokens]}`` for a dataset folder."""

    return {
        doc_id: tokenize(path.read_text(encoding="utf-8"))
        for doc_id, path in discover_documents(data_dir).items()
    }
