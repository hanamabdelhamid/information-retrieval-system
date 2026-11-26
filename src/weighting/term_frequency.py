"""Term frequency (raw and weighted).

Matrices are stored term-major: ``{term: {doc_id: value}}``.  A missing
document means the value is 0, so the matrices stay small for big datasets.
"""

import math


def calculate_tf(index):
    """Raw TF = how many positions a term has in a document."""

    return {
        term: {doc_id: len(positions) for doc_id, positions in docs.items()}
        for term, docs in index.items()
    }


def weighted_tf_value(tf):
    """1 + log10(tf) for tf > 0, otherwise 0."""

    return 1.0 + math.log10(tf) if tf > 0 else 0.0


def calculate_weighted_tf(tf):
    return {
        term: {doc_id: weighted_tf_value(count) for doc_id, count in docs.items()}
        for term, docs in tf.items()
    }
