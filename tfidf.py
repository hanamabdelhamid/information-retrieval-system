
"""TF-IDF calculation and matrix generation."""

from pyspark.sql import functions as F

from src.weighting.term_frequency import (
    create_term_document_matrix,
    format_matrix_for_display,
)


def calculate_tfidf(weighted_tf_df, idf_df):
    """
    Calculate TF-IDF for every term in every document.

    Formula:
        TF-IDF = Weighted TF * IDF

    weighted_tf_df columns:
        term, doc_id, tf, weighted_tf

    idf_df columns:
        term, df, idf
    """

    required_tf_columns = {"term", "doc_id", "weighted_tf"}
    required_idf_columns = {"term", "idf"}

    if not required_tf_columns.issubset(weighted_tf_df.columns):
        raise ValueError(
            "Weighted TF DataFrame must contain: "
            "term, doc_id, weighted_tf"
        )

    if not required_idf_columns.issubset(idf_df.columns):
        raise ValueError(
            "IDF DataFrame must contain: term, idf"
        )

    weighted_tf = weighted_tf_df.select(
        "term",
        "doc_id",
        F.col("weighted_tf").cast("double").alias("weighted_tf")
    )

    idf_values = idf_df.select(
        "term",
        F.col("idf").cast("double").alias("idf")
    )

    tfidf_df = (
        weighted_tf
        .join(idf_values, on="term", how="inner")
        .withColumn(
            "tfidf",
            F.col("weighted_tf") * F.col("idf")
        )
        .select("term", "doc_id", "tfidf")
        .orderBy("term", "doc_id")
    )

    return tfidf_df


def create_tfidf_matrix(tfidf_df):
    """
    Convert TF-IDF records into a term-document matrix.
    """

    return create_term_document_matrix(
        tfidf_df,
        "tfidf"
    )


def format_tfidf_matrix(tfidf_matrix_df):
    """
    Format TF-IDF values to four decimal places.
    """

    return format_matrix_for_display(tfidf_matrix_df)
