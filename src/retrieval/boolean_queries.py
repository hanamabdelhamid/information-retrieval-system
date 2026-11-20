from pyspark.sql import SparkSession, functions as F

from src.indexing.index_storage import load_index
from src.indexing.phrase_search import index_to_dataframe, phrase_search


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


def boolean_phrase_and(spark, index, phrases, phrase_results=None):
    """Return documents present in the result set of every exact phrase.

    This is the Boolean operation required by the project examples.  It is
    deliberately different from :func:`boolean_and`: each operand is first
    evaluated as an exact positional phrase, then the resulting document sets
    are intersected.  For example, ``customer service AND sales growth``
    returns only ``d5``.
    """

    if isinstance(phrases, str):
        phrases = [phrases]

    cleaned_phrases = [" ".join(phrase.lower().split()) for phrase in phrases]
    if len(cleaned_phrases) < 2 or any(not phrase for phrase in cleaned_phrases):
        raise ValueError("Phrase AND needs at least two non-empty phrases.")

    phrase_document_sets = [
        set(
            (phrase_results or {}).get(phrase)
            or phrase_search(spark, index, phrase)
        )
        for phrase in cleaned_phrases
    ]
    return sorted(set.intersection(*phrase_document_sets), key=_doc_sort_key)


def boolean_phrase_and_not(
    spark, index, include_phrase, exclude_phrase, phrase_results=None
):
    """Return exact matches of one phrase excluding exact matches of another."""

    include_phrase = " ".join(include_phrase.lower().split())
    exclude_phrase = " ".join(exclude_phrase.lower().split())
    if not include_phrase or not exclude_phrase:
        raise ValueError("Phrase AND NOT needs two non-empty phrases.")

    phrase_results = phrase_results or {}
    included = set(
        phrase_results.get(include_phrase)
        or phrase_search(spark, index, include_phrase)
    )
    excluded = set(
        phrase_results.get(exclude_phrase)
        or phrase_search(spark, index, exclude_phrase)
    )
    return sorted(included - excluded, key=_doc_sort_key)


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
