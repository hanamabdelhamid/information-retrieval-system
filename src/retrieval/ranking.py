"""Ranking and display helpers for document-retrieval results."""

from pyspark.sql import functions as F
from pyspark.sql.window import Window


def rank_documents(similarity_df):
    """Rank documents by descending cosine score, then numeric document ID."""

    required_columns = {"doc_id", "similarity_score"}
    if not required_columns.issubset(similarity_df.columns):
        raise ValueError(
            "Similarity DataFrame must contain doc_id and similarity_score."
        )

    numeric_doc_id = F.regexp_extract("doc_id", r"(\d+)$", 1).cast("int")
    ranking_window = Window.orderBy(
        F.col("similarity_score").desc(),
        numeric_doc_id.asc(),
        F.col("doc_id").asc(),
    )

    return (
        similarity_df
        .withColumn("rank", F.row_number().over(ranking_window))
        .select("rank", "doc_id", "similarity_score")
        .orderBy("rank")
    )


def format_ranked_results(query, ranked_df):
    """Format one query's full score table for terminal output and evidence."""

    if not isinstance(query, str) or not query.strip():
        raise ValueError("Query cannot be empty.")

    rows = ranked_df.orderBy("rank").collect()
    lines = [
        "=" * 60,
        f'Query: "{query}"',
        "=" * 60,
        f"{'Rank':<8}{'Document':<14}{'Cosine similarity'}",
    ]

    for row in rows:
        lines.append(
            f"{row['rank']:<8}{row['doc_id']:<14}"
            f"{row['similarity_score']:.6f}"
        )

    lines.append("-" * 60)
    lines.append(f"Documents scored: {len(rows)}")
    lines.append("=" * 60)

    return "\n".join(lines)
