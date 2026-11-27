def calculate_similarity(normalized_docs, query_weights, doc_ids):
    scores = dict.fromkeys(doc_ids, 0.0)
    for term, query_weight in query_weights.items():
        for doc_id, doc_weight in normalized_docs.get(term, {}).items():
            scores[doc_id] += doc_weight * query_weight
    return scores
