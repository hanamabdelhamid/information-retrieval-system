"""TF-IDF = weighted TF x IDF."""


def calculate_tfidf(weighted_tf, idf):
    return {
        term: {doc_id: w * idf[term] for doc_id, w in docs.items()}
        for term, docs in weighted_tf.items()
    }
