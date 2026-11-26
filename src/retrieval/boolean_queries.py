"""Boolean operators on sets of matching documents."""

from src.corpus import sort_doc_ids


def boolean_and(*doc_sets):
    """Documents present in every set."""

    if not doc_sets:
        raise ValueError("AND needs at least one operand.")
    return sort_doc_ids(set.intersection(*(set(docs) for docs in doc_sets)))


def boolean_and_not(include_docs, exclude_docs):
    """Documents in the first set that are not in the second."""

    return sort_doc_ids(set(include_docs) - set(exclude_docs))
