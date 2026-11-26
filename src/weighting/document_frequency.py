"""Document frequency and inverse document frequency."""

import math


def calculate_df(tf):
    """DF = number of documents that contain the term."""

    return {term: len(docs) for term, docs in tf.items()}


def calculate_idf(df, num_docs):
    """IDF = log10(N / DF)."""

    if num_docs <= 0:
        raise ValueError("The number of documents must be positive.")

    return {term: math.log10(num_docs / count) for term, count in df.items()}
