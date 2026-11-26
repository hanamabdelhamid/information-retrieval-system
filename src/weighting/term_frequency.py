import math

def calculate_tf(index):
    return {
        term: {doc_id: len(positions) for doc_id, positions in docs.items()}
        for term, docs in index.items()
    }

def weighted_tf_value(tf):
    return 1.0 + math.log10(tf) if tf > 0 else 0.0

def calculate_weighted_tf(tf):
    return {
        term: {doc_id: weighted_tf_value(count) for doc_id, count in docs.items()}
        for term, docs in tf.items()
    }
