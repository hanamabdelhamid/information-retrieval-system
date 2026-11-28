import math

def vector_length(weights):
    return math.sqrt(sum(w * w for w in weights))

def calculate_document_vector_lengths(tfidf, doc_ids):
    squares = dict.fromkeys(doc_ids, 0.0)
    for docs in tfidf.values():
        for doc_id, weight in docs.items():
            squares[doc_id] += weight * weight

    return {doc_id: math.sqrt(total) for doc_id, total in squares.items()}

def normalize_tfidf(tfidf, doc_lengths):
    return {
        term: {
            doc_id: weight / doc_lengths[doc_id] if doc_lengths[doc_id] else 0.0
            for doc_id, weight in docs.items()
        }
        for term, docs in tfidf.items()
    }
