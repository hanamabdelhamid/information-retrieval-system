"""Query vector: same weighting as documents, using the collection's IDF."""

from collections import Counter

from src.corpus import tokenize
from src.weighting.normalization import vector_length
from src.weighting.term_frequency import weighted_tf_value


def build_query_vector(query_text, idf):
    """Return rows ``(term, raw tf, weighted tf, tf-idf)`` in query order.

    Query terms missing from the collection are dropped (their IDF is unknown).
    """

    counts = Counter(tokenize(query_text))
    rows = []
    for term in dict.fromkeys(tokenize(query_text)):      # keeps query order
        if term in idf:
            weighted = weighted_tf_value(counts[term])
            rows.append((term, counts[term], weighted, weighted * idf[term]))
    return rows


def normalize_query_vector(rows):
    """Return ``(length, {term: normalized weight})`` for ``build_query_vector`` rows."""

    length = vector_length(tfidf for _, _, _, tfidf in rows)
    return length, {
        term: tfidf / length if length else 0.0
        for term, _, _, tfidf in rows
    }
