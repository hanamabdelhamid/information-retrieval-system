"""Interactive terminal interface for the information-retrieval system."""

from dataclasses import dataclass
import re

from pyspark.sql import SparkSession, functions as F

from src.indexing.index_storage import load_index
from src.indexing.phrase_search import phrase_search
from src.main import build_normalized_document_vectors
from src.retrieval.boolean_queries import boolean_and, boolean_and_not
from src.retrieval.query_vector import build_query_vector, normalize_query_vector
from src.retrieval.ranking import rank_documents
from src.retrieval.similarity import calculate_cosine_similarity


HELP_TEXT = """
Supported query formats
  "customer service"       Exact phrase search
  customer service          Exact phrase search (quotes are optional)
  customer AND service      Documents that contain both terms
  customer AND NOT sales    Documents with customer but without sales

Commands
  help                      Show these examples
  exit                      Close the interface
""".strip()


@dataclass(frozen=True)
class ParsedQuery:
    """A validated query request ready for retrieval."""

    query_type: str
    display_query: str
    vector_query: str
    terms: tuple[str, ...]
    exclude_term: str | None = None


def _clean_text(value):
    return " ".join(value.lower().split())


def _require_single_term(value, label):
    cleaned = _clean_text(value)
    if len(cleaned.split()) != 1:
        raise ValueError(f"{label} must contain exactly one term.")
    return cleaned


def parse_query(user_input):
    """Parse a phrase, AND, or AND NOT query entered in the terminal."""

    if not isinstance(user_input, str) or not user_input.strip():
        raise ValueError("Enter a query, or type help for examples.")

    raw_query = user_input.strip()

    if (
        len(raw_query) >= 2
        and raw_query[0] in {'"', "'"}
        and raw_query[-1] == raw_query[0]
    ):
        phrase = _clean_text(raw_query[1:-1])
        if not phrase:
            raise ValueError("The phrase query cannot be empty.")
        return ParsedQuery(
            query_type="PHRASE",
            display_query=phrase,
            vector_query=phrase,
            terms=tuple(phrase.split()),
        )

    and_not_parts = re.split(r"\s+AND\s+NOT\s+", raw_query, flags=re.I)
    if len(and_not_parts) == 2:
        include_term = _require_single_term(and_not_parts[0], "The included side")
        exclude_term = _require_single_term(and_not_parts[1], "The excluded side")
        return ParsedQuery(
            query_type="AND NOT",
            display_query=f"{include_term} AND NOT {exclude_term}",
            vector_query=include_term,
            terms=(include_term,),
            exclude_term=exclude_term,
        )
    if len(and_not_parts) > 2:
        raise ValueError("Use only one AND NOT operator in a query.")

    and_parts = re.split(r"\s+AND\s+", raw_query, flags=re.I)
    if len(and_parts) > 1:
        terms = tuple(_require_single_term(part, "Each AND operand") for part in and_parts)
        if len(set(terms)) != len(terms):
            raise ValueError("AND operands must not be repeated.")
        return ParsedQuery(
            query_type="AND",
            display_query=" AND ".join(terms),
            vector_query=" ".join(terms),
            terms=terms,
        )

    phrase = _clean_text(raw_query)
    if " and " in f" {phrase} ":
        raise ValueError("Use AND between terms, for example: customer AND service.")

    return ParsedQuery(
        query_type="PHRASE",
        display_query=phrase,
        vector_query=phrase,
        terms=tuple(phrase.split()),
    )


def execute_query(spark, index, normalized_documents_df, user_input):
    """Run one terminal query and return its matching documents and ranking."""

    parsed = parse_query(user_input)

    if parsed.query_type == "PHRASE":
        phrase_matches = phrase_search(spark, index, parsed.display_query)
        matching_docs = list(phrase_matches)
    elif parsed.query_type == "AND":
        phrase_matches = {}
        matching_docs = boolean_and(spark, index, list(parsed.terms))
    else:
        phrase_matches = {}
        matching_docs = boolean_and_not(
            spark, index, parsed.terms[0], parsed.exclude_term
        )

    normalized_query_df = normalize_query_vector(
        build_query_vector(spark, index, parsed.vector_query)
    )
    score_df = calculate_cosine_similarity(
        spark,
        normalized_documents_df,
        normalized_query_df,
    )

    if matching_docs:
        matched_scores = score_df.filter(F.col("doc_id").isin(matching_docs))
        ranking = [
            (
                int(row["rank"]),
                row["doc_id"],
                float(row["similarity_score"]),
            )
            for row in rank_documents(matched_scores).collect()
        ]
    else:
        ranking = []

    return {
        "parsed_query": parsed,
        "phrase_matches": phrase_matches,
        "matching_docs": matching_docs,
        "ranking": ranking,
    }


def format_query_result(result):
    """Format an interactive query result as a concise terminal table."""

    parsed = result["parsed_query"]
    lines = [
        "=" * 60,
        f"Query type: {parsed.query_type}",
        f"Query: {parsed.display_query}",
        "=" * 60,
    ]

    if not result["matching_docs"]:
        lines.extend([
            "No matching documents found.",
            "=" * 60,
        ])
        return "\n".join(lines)

    lines.append("Matching documents: " + ", ".join(result["matching_docs"]))

    if result["phrase_matches"]:
        lines.append("Phrase starting positions:")
        lines.extend(
            f"  {doc_id}: {positions}"
            for doc_id, positions in result["phrase_matches"].items()
        )

    lines.extend([
        "-" * 60,
        f"{'Rank':<8}{'Document':<14}{'Cosine similarity'}",
    ])
    lines.extend(
        f"{rank:<8}{doc_id:<14}{score:.6f}"
        for rank, doc_id, score in result["ranking"]
    )
    lines.append("=" * 60)

    return "\n".join(lines)


def run_terminal_interface():
    """Start the interactive retrieval session."""

    spark = (
        SparkSession.builder
        .appName("InformationRetrievalTerminal")
        .master("local[2]")
        .config("spark.ui.enabled", "false")
        .config("spark.sql.shuffle.partitions", "2")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")

    try:
        index = load_index()
        normalized_documents_df = build_normalized_document_vectors(spark, index)

        print("Information Retrieval Terminal")
        print(HELP_TEXT)

        while True:
            try:
                user_input = input("\nIR query > ").strip()
            except EOFError:
                print("\nClosing the interface.")
                break

            command = user_input.lower()
            if command in {"exit", "quit"}:
                print("Closing the interface.")
                break
            if command == "help":
                print(HELP_TEXT)
                continue

            try:
                result = execute_query(
                    spark, index, normalized_documents_df, user_input
                )
                print(format_query_result(result))
            except ValueError as error:
                print(f"Input error: {error}")
            except Exception as error:  # Keep one malformed query from ending the session.
                print(f"Search error: {error}")
    finally:
        spark.stop()


if __name__ == "__main__":
    run_terminal_interface()
