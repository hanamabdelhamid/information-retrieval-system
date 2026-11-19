
from pyspark.sql import functions as F
from pyspark.sql.types import (
    StructType,
    StructField,
    StringType
)

from src.config import NUM_DOCS

from src.weighting.term_frequency import (
    create_term_document_matrix,
    format_matrix_for_display,
)


def calculate_document_vector_lengths(tfidf_df):

    if not {"doc_id", "tfidf"}.issubset(tfidf_df.columns):
        raise ValueError(
            "TF-IDF DataFrame must contain doc_id and tfidf."
        )

    lengths_df = (
        tfidf_df
        .groupBy("doc_id")
        .agg(
            F.sqrt(
                F.sum(
                    F.pow(F.col("tfidf"), 2)
                )
            ).alias("document_length")
        )
    )

    schema = StructType([
        StructField("doc_id", StringType(), nullable=False)
    ])

    all_documents = tfidf_df.sparkSession.createDataFrame(
        [(f"d{i}",) for i in range(1, NUM_DOCS + 1)],
        schema
    )

    result = (
        all_documents
        .join(lengths_df, on="doc_id", how="left")
        .fillna({"document_length": 0.0})
        .orderBy(
            F.regexp_extract(
                "doc_id", r"(\d+)$", 1
            ).cast("int")
        )
    )

    return result


def normalize_tfidf(tfidf_df, document_lengths_df):

    if not {"term", "doc_id", "tfidf"}.issubset(tfidf_df.columns):
        raise ValueError(
            "TF-IDF DataFrame must contain term, doc_id and tfidf."
        )

    if not {"doc_id", "document_length"}.issubset(
        document_lengths_df.columns
    ):
        raise ValueError(
            "Document lengths DataFrame must contain "
            "doc_id and document_length."
        )

    normalized_df = (
        tfidf_df
        .join(
            document_lengths_df.select(
                "doc_id",
                "document_length"
            ),
            on="doc_id",
            how="left"
        )
        .withColumn(
            "normalized_tfidf",
            F.when(
                F.col("document_length") > 0,
                F.col("tfidf") / F.col("document_length")
            ).otherwise(F.lit(0.0))
        )
        .select(
            "term",
            "doc_id",
            "normalized_tfidf"
        )
        .orderBy("term", "doc_id")
    )

    return normalized_df


def create_normalized_tfidf_matrix(normalized_df):

    return create_term_document_matrix(
        normalized_df,
        "normalized_tfidf"
    )


def format_normalized_tfidf_matrix(matrix_df):

    return format_matrix_for_display(matrix_df)


def format_document_lengths(document_lengths_df):

    return (
        document_lengths_df
        .select(
            "doc_id",
            F.format_string(
                "%.4f",
                F.col("document_length")
            ).alias("document_length")
        )
        .orderBy(
            F.regexp_extract(
                "doc_id", r"(\d+)$", 1
            ).cast("int")
        )
    )
