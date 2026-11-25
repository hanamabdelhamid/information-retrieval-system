"""Cosine-similarity scoring for normalized TF-IDF vectors."""

from pyspark.sql import functions as F
from pyspark.sql.types import StringType, StructField, StructType

from src.config import NUM_DOCS


def all_document_ids(spark, num_docs=NUM_DOCS):
    """Return the collection document IDs in natural numeric order."""

    if num_docs <= 0:
        raise ValueError("The number of documents must be positive.")

    schema = StructType([
        StructField("doc_id", StringType(), nullable=False),
    ])

    return spark.createDataFrame(
        [(f"d{number}",) for number in range(1, num_docs + 1)],
        schema,
    )


def calculate_cosine_similarity(
    spark,
    normalized_documents_df,
    normalized_query_df,
    num_docs=NUM_DOCS,
):
    """Score every document against one normalized query vector.

    Both inputs must use L2-normalized TF-IDF weights.  Under that
    condition cosine similarity is simply the dot product of the vectors.
    The returned DataFrame contains every collection document, including
    documents with no query term, whose score is ``0.0``.
    """

    required_document_columns = {"term", "doc_id", "normalized_tfidf"}
    required_query_columns = {"term", "normalized_tfidf"}

    if not required_document_columns.issubset(normalized_documents_df.columns):
        raise ValueError(
            "Normalized document vectors must contain term, doc_id and "
            "normalized_tfidf."
        )

    if not required_query_columns.issubset(normalized_query_df.columns):
        raise ValueError(
            "Normalized query vector must contain term and normalized_tfidf."
        )

    document_vectors = normalized_documents_df.select(
        "term",
        "doc_id",
        F.col("normalized_tfidf").cast("double").alias("document_weight"),
    )
    query_vector = normalized_query_df.select(
        "term",
        F.col("normalized_tfidf").cast("double").alias("query_weight"),
    )

    matching_scores = (
        document_vectors
        .join(query_vector, on="term", how="inner")
        .groupBy("doc_id")
        .agg(
            F.sum(
                F.col("document_weight") * F.col("query_weight")
            ).alias("similarity_score")
        )
    )

    return (
        all_document_ids(spark, num_docs)
        .join(matching_scores, on="doc_id", how="left")
        .fillna({"similarity_score": 0.0})
    )
