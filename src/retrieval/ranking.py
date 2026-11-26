from src.corpus import natural_key

def rank_documents(scores, doc_ids=None):
    chosen = scores if doc_ids is None else doc_ids
    ordered = sorted(chosen, key=lambda d: (-scores[d], natural_key(d)))
    return [(rank, doc_id, scores[doc_id]) for rank, doc_id in enumerate(ordered, 1)]
