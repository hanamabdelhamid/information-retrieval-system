import sys
import math
from collections import Counter
from pyspark.sql import SparkSession, functions as F
from pyspark.sql.types import StringType, StructField, StructType

from src.config import NUM_DOCS
from src.indexing.index_storage import load_index
from src.weighting.document_frequency import calculate_df, calculate_idf
from src.weighting.term_frequency import calculate_tf, calculate_weighted_tf
from src.weighting.tfidf import calculate_tfidf


def tokenize_query(query):
    """Same tokenization as the documents: lowercase + split."""

    if not isinstance(query, str) or not query.strip():
        raise ValueError("Query cannot be empty.")

    return query.lower().split()


def compute_idf_df(spark, index, num_docs=NUM_DOCS):
    """
    IDF = log10(N / DF) for every term in the index, as a Spark
    DataFrame (term, df, idf). Reuses the weighting module
    so the values match df_idf.csv exactly.
    """

    tf_df = calculate_tf(spark, index)
    return calculate_idf(calculate_df(tf_df), num_docs)


def build_query_vector(spark, index, query, num_docs=NUM_DOCS):
    """
    Weighted (TF-IDF) query vector as a Spark DataFrame:

        weight = (1 + log10(tf)) * idf(term)

    tf is counted in the query; idf comes from the document collection.
    Terms not in the index are dropped (inner join with the IDF table).

    The query is treated as one extra "document" so the existing
    calculate_weighted_tf and calculate_tfidf functions can be reused.

    Columns: term, tfidf
    """

    tokens = tokenize_query(query)

    query_tf_df = (
        spark.createDataFrame(
            [(t,) for t in tokens],
            StructType([StructField("term", StringType(), False)]),
        )
        .groupBy("term")
        .agg(F.count("*").alias("tf"))
        .withColumn("doc_id", F.lit("query"))
    )

    weighted_tf_df = calculate_weighted_tf(query_tf_df)
    idf_df = compute_idf_df(spark, index, num_docs)

    return calculate_tfidf(weighted_tf_df, idf_df).select("term", "tfidf")


def query_vector_length(vector_df, column="tfidf"):
    """Euclidean length sqrt(sum(w^2)) of the vector (0.0 if empty)."""

    row = vector_df.agg(
        F.sqrt(F.sum(F.pow(F.col(column), 2))).alias("length")
    ).first()

    return float(row["length"] or 0.0)


def normalize_query_vector(vector_df):
    """
    Divide every TF-IDF weight by the vector length so the length
    becomes 1. An all-zero (or empty) vector stays zero.

    Adds the column: normalized_tfidf
    """

    length = query_vector_length(vector_df)

    return vector_df.withColumn(
        "normalized_tfidf",
        F.lit(0.0) if length == 0
        else F.col("tfidf") / F.lit(length),
    ).orderBy("term")


def vector_to_dict(vector_df, column="normalized_tfidf"):
    """Collect a query vector into {term: weight} (for similarity code)."""

    return {
        row["term"]: float(row[column])
        for row in vector_df.select("term", column).collect()
    }


def format_query_vector(query, normalized_df, title=None):
    """Query vector table in the same layout as the project reference."""

    tokens = tokenize_query(query)
    counts = Counter(tokens)
    order = {t: i for i, t in enumerate(dict.fromkeys(tokens))}

    rows = sorted(
        normalized_df.collect(),
        key=lambda r: order.get(r["term"], len(order)),
    )
    length = math.sqrt(sum(float(r["tfidf"]) ** 2 for r in rows))

    lines = [
        title or f'Query vector for: "{query}"',
        f"Query vector length = {length:.6f}",
        "",
        f"{'Query term':<16}{'Weighted TF':<16}{'Query TF-IDF':<16}{'Normalized query weight'}",
    ]

    for r in rows:
        wtf = 1 + math.log10(counts[r["term"]])
        lines.append(
            f"{r['term']:<16}{wtf:<16.4f}{float(r['tfidf']):<16.4f}"
            f"{float(r['normalized_tfidf']):.4f}"
        )

    return "\n".join(lines)

if __name__ == "__main__":

    spark = (
        SparkSession.builder
        .appName("QueryVector")
        .master("local[*]")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")

    try:
        idx = load_index()
        q = q = " ".join(sys.argv[1:]) or "customer service"
        vec = normalize_query_vector(build_query_vector(spark, idx, q))
        print(format_query_vector(q, vec))
    finally:
        spark.stop()
