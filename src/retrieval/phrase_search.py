"""Exact, contiguous phrase search using the positional index."""

from src.corpus import sort_doc_ids, tokenize


def phrase_search(index, phrase):
    """Return ``{doc_id: [start positions]}`` for an exact phrase.

    A phrase matches at position p when its first word is at p, its second
    word at p + 1, and so on -- that is what the stored positions are for.
    """

    terms = tokenize(phrase)
    if not terms:
        raise ValueError("Phrase query cannot be empty.")
    if any(term not in index for term in terms):
        return {}

    candidate_docs = set(index[terms[0]])
    for term in terms[1:]:
        candidate_docs &= set(index[term])

    matches = {}
    for doc_id in sort_doc_ids(candidate_docs):
        following = [set(index[term][doc_id]) for term in terms[1:]]
        starts = [
            start
            for start in index[terms[0]][doc_id]
            if all(start + offset in positions
                   for offset, positions in enumerate(following, start=1))
        ]
        if starts:
            matches[doc_id] = starts

    return matches
