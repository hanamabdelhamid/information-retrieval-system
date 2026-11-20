from pyspark.sql import SparkSession, functions as F

from src.indexing.index_storage import load_index
from src.indexing.phrase_search import index_to_dataframe


def _doc_sort_key(doc_id):
    """Sort d1, d2, ..., d10 numerically (not d1, d10, d2)."""
    suffix = doc_id[1:]
    return (int(suffix) if suffix.isdigit() else float("inf"), doc_id)


def _clean_terms(terms):
    if isinstance(terms, str):
        terms = terms.split()

    terms = [t.lower().strip() for t in terms if isinstance(t, str)]
    terms = [t for t in terms if t]

    if not terms:
        raise ValueError("Query needs at least one term.")

    return terms


def _collect_docs(docs_df):
    doc_ids = [row["doc_id"] for row in docs_df.collect()]
    return sorted(doc_ids, key=_doc_sort_key)


def boolean_and(spark, index, terms):
    """
    Boolean AND with Spark: documents containing ALL the given terms.

    A document qualifies when the number of distinct query terms
    found in it equals the number of distinct query terms.

    Returns a list of document IDs in numeric order.
    """

    unique_terms = set(_clean_terms(terms))

    if any(term not in index for term in unique_terms):
        return []

    matches = (
        index_to_dataframe(spark, index)
        .filter(F.col("term").isin(list(unique_terms)))
        .groupBy("doc_id")
        .agg(F.countDistinct("term").alias("matched_terms"))
        .filter(F.col("matched_terms") == len(unique_terms))
        .select("doc_id")
    )

    return _collect_docs(matches)


def boolean_and_not(spark, index, include_term, exclude_term):
    """
    Boolean AND NOT with Spark: documents containing include_term
    but NOT containing exclude_term (a left-anti join).

    Returns a list of document IDs in numeric order.
    """

    include_term = _clean_terms([include_term])[0]
    exclude_term = _clean_terms([exclude_term])[0]

    term_docs = index_to_dataframe(spark, index)

    included = term_docs.filter(F.col("term") == include_term).select("doc_id").distinct()
    excluded = term_docs.filter(F.col("term") == exclude_term).select("doc_id").distinct()

    return _collect_docs(included.join(excluded, on="doc_id", how="left_anti"))


def format_boolean_result(label, query, doc_ids):
    """
    Format a Boolean query result for the terminal / text file.
    """

    lines = [
        "=" * 60,
        f"{label}: {query}",
        "=" * 60,
    ]

    if doc_ids:
        lines.append("Matching documents: " + ", ".join(doc_ids))
    else:
        lines.append("No matching documents found.")

    lines.append(f"Total matching documents: {len(doc_ids)}")
    lines.append("=" * 60)

    return "\n".join(lines)


if __name__ == "__main__":

    spark = (
        SparkSession.builder
        .appName("BooleanQueries")
        .master("local[*]")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")

    try:
        idx = load_index()

        print(format_boolean_result(
            "AND", "customer AND service",
            boolean_and(spark, idx, ["customer", "service"])
        ))
        print(format_boolean_result(
            "AND NOT", "customer AND NOT sales",
            boolean_and_not(spark, idx, "customer", "sales")
        ))
    finally:
        spark.stop()
