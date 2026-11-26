"""Ranking by similarity."""

from src.corpus import natural_key


def rank_documents(scores, doc_ids=None):
    """Return ``[(rank, doc_id, score)]``, best first.

    Only ``doc_ids`` are ranked (default: all scored documents).  Equal scores
    are ordered by document number so results are reproducible.
    """

    chosen = scores if doc_ids is None else doc_ids
    ordered = sorted(chosen, key=lambda d: (-scores[d], natural_key(d)))
    return [(rank, doc_id, scores[doc_id]) for rank, doc_id in enumerate(ordered, 1)]
