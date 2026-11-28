import math

def calculate_df(tf):
    return {term: len(docs) for term, docs in tf.items()}

def calculate_idf(df, num_docs):
    if num_docs <= 0:
        raise ValueError("The number of documents must be positive.")

    return {term: math.log10(num_docs / count) for term, count in df.items()}
