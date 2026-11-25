from pyspark.sql import functions as F
from pyspark.sql.types import (ArrayType, IntegerType, StringType, StructField, StructType)

from src.config import NUM_DOCS

def positional_index_to_dataframe(spark, index):
    rows = []

    for term, documents in index.items():
        for doc_id, positions in documents.items():
            rows.append(
                (term, doc_id, [int(p) for p in positions])
            )

    if not rows:
        raise ValueError("The positional index is empty")

    expected_docs = {
        f"d{i}" for i in range(1, NUM_DOCS + 1)
    } 

    actual_docs = {row[1] for row in rows}
    unexpected_docs = actual_docs - expected_docs

    if unexpected_docs:
        raise ValueError(f"unexpected document IDs : {sorted(unexpected_docs)}")

    schema = StructType([
        StructField("term", StringType(), nullable=False),
        StructField("doc_id", StringType(), nullable=False),
        StructField("positions", ArrayType(IntegerType(), containsNull=False), nullable=False),
    ])

    return spark.createDataFrame(rows, schema)


def calculate_tf(spark, index):
    index_df = positional_index_to_dataframe(spark, index)

    tf_df = (
        index_df
        .select("term", "doc_id", F.size("positions").alias("tf"))
        .orderBy("term", "doc_id")
    )

    return tf_df


def calculate_weighted_tf(tf_df):

    weighted_tf_df = (
        tf_df
        .withColumn("weighted_tf",
            F.when(
                F.col("tf") > 0,
                F.lit(1.0) + F.log10(
                    F.col("tf").cast("double")
                )
            ).otherwise(F.lit(0.0))
        )
        .orderBy("term", "doc_id")
    )

    return weighted_tf_df



def create_term_document_matrix(data_df, value_column):
    if value_column not in data_df.columns:
        raise ValueError(f"Column '{value_column}' does not exist.")

    doc_ids = [f"d{i}" for i in range(1, NUM_DOCS + 1)]

    matrix_df = (
        data_df
        .groupBy("term")
        .pivot("doc_id", doc_ids)
        .agg(F.first(F.col(value_column)))
        .fillna(0, subset=doc_ids)
        .select("term", *doc_ids)
        .orderBy("term")
    )

    return matrix_df



def format_matrix_for_display(matrix_df):
    doc_columns = [
        column for column in matrix_df.columns
        if column != "term"
    ]

    formatted_columns = []

    for doc_id in doc_columns:
        formatted_columns.append(
            F.when(
                F.col(doc_id) == 0,
                F.lit("0")
            )
            .otherwise(
                F.format_string(
                    "%.4f",
                    F.col(doc_id).cast("double")
                )
            )
            .alias(doc_id)
        )

    return (
        matrix_df
        .select("term", *formatted_columns)
        .orderBy("term")
    )


    