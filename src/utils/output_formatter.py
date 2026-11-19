from pathlib import Path


def save_text(text, path):
    """Write text to a file, creating folders if needed."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text + "\n", encoding="utf-8")
