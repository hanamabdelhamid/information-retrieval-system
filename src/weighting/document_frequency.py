from pyspark.sql import functions as F

from src.config import NUM_DOCS

def calculate_df(tf_df):
    df_df = (
        tf_df
        .groupBy("term")
        .agg(F.countDistinct("doc_id").alias("df"))
        .orderBy("term")
    )

    return df_df


def calculate_idf(df_df,num_docs = NUM_DOCS):
    if num_docs <= 0:
        raise ValueError("The number of documents must be positive")

    idf_df = (
        df_df
        .withColumn(
            "idf",
            F.log10(
                F.lit(float(num_docs)) / F.col("df")
            )
        )
        .orderBy("term")
    )

    return idf_df


def format_df_idf_for_display(idf_df, num_docs):
    return (
        idf_df
        .select(
            "term",
            "df",
            F.format_string(
                "%.4f",
                F.col("idf")
            ).alias(
                f"IDF = log10({num_docs}/DF)"
            )
        )
        .orderBy("term")
    )