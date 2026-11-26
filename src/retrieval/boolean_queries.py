from src.corpus import sort_doc_ids

def boolean_and(*doc_sets):
    if not doc_sets:
        raise ValueError("AND needs at least one operand.")
    return sort_doc_ids(set.intersection(*(set(docs) for docs in doc_sets)))

def boolean_and_not(include_docs, exclude_docs):
    return sort_doc_ids(set(include_docs) - set(exclude_docs))
