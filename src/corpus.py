import hashlib
import re
from pathlib import Path

def natural_key(doc_id):
    return [
        int(part) if part.isdigit() else part
        for part in re.split(r"(\d+)", doc_id)
    ]

def sort_doc_ids(doc_ids):
    return sorted(doc_ids, key=natural_key)

def tokenize(text):
    return text.lower().split()

def discover_documents(data_dir):
    data_dir = Path(data_dir)
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Dataset folder not found: {data_dir}")

    paths = {path.stem: path for path in data_dir.glob("*.txt")}
    if not paths:
        raise ValueError(f"No .txt documents found in: {data_dir}")

    return {doc_id: paths[doc_id] for doc_id in sort_doc_ids(paths)}

def dataset_fingerprint(data_dir):
    digest = hashlib.sha256()
    for doc_id, path in discover_documents(data_dir).items():
        digest.update(doc_id.encode("utf-8") + b"\0")
        digest.update(path.read_bytes() + b"\0")
    return digest.hexdigest()

def list_datasets(data_root):
    data_root = Path(data_root)
    if not data_root.is_dir():
        return []
    return sorted(
        (folder.name for folder in data_root.iterdir()
         if folder.is_dir() and any(folder.glob("*.txt"))),
        key=natural_key,
    )
