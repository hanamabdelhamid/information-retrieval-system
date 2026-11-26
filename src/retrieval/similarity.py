"""Cosine similarity of normalized vectors (= their dot product)."""


def calculate_similarity(normalized_docs, query_weights, doc_ids):
    """Score every document against a normalized query vector.

    ``normalized_docs`` is the term-major normalized TF-IDF matrix.  Documents
    that share no term with the query score 0.0.
    """

    scores = dict.fromkeys(doc_ids, 0.0)
    for term, query_weight in query_weights.items():
        for doc_id, doc_weight in normalized_docs.get(term, {}).items():
            scores[doc_id] += doc_weight * query_weight
    return scores
