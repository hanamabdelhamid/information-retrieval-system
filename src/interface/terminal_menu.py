"""Interactive terminal interface for the information-retrieval system."""

from dataclasses import dataclass
import re

from pyspark.sql import SparkSession, functions as F

from src.indexing.index_storage import load_index
from src.indexing.phrase_search import phrase_search
from src.main import build_normalized_document_vectors
from src.retrieval.boolean_queries import (
    boolean_phrase_and,
    boolean_phrase_and_not,
)
from src.retrieval.query_vector import build_query_vector, normalize_query_vector
from src.retrieval.ranking import rank_documents
from src.retrieval.similarity import calculate_cosine_similarity


HELP_TEXT = """
Supported query formats
  "customer service"       Exact phrase search
  customer service          Exact phrase search (quotes are optional)
  "customer service" AND "sales growth"
                            Documents matching both exact phrases
  customer service AND NOT sales growth
                            First phrase matches excluding second-phrase matches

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
    phrase_operands: tuple[str, ...]
    exclude_term: str | None = None


def _clean_text(value):
    return " ".join(value.lower().split())


def _clean_phrase_operand(value, label):
    """Normalize one phrase operand, accepting optional matching quotes."""

    value = value.strip()
    if value[:1] in {'"', "'"} or value[-1:] in {'"', "'"}:
        if len(value) < 2 or value[0] not in {'"', "'"} or value[-1] != value[0]:
            raise ValueError(f"{label} has unmatched quotation marks.")
        value = value[1:-1]

    cleaned = _clean_text(value)
    if not cleaned:
        raise ValueError(f"{label} cannot be empty.")
    return cleaned


def parse_query(user_input):
    """Parse a phrase, AND, or AND NOT query entered in the terminal."""

    if not isinstance(user_input, str) or not user_input.strip():
        raise ValueError("Enter a query, or type help for examples.")

    raw_query = user_input.strip()

    and_not_parts = re.split(r"\s+AND\s+NOT\s+", raw_query, flags=re.I)
    if len(and_not_parts) == 2:
        include_phrase = _clean_phrase_operand(
            and_not_parts[0], "The included phrase"
        )
        exclude_phrase = _clean_phrase_operand(
            and_not_parts[1], "The excluded phrase"
        )
        return ParsedQuery(
            query_type="AND NOT",
            display_query=f"{include_phrase} AND NOT {exclude_phrase}",
            vector_query=include_phrase,
            terms=tuple(include_phrase.split()),
            phrase_operands=(include_phrase, exclude_phrase),
            exclude_term=exclude_phrase,
        )
    if len(and_not_parts) > 2:
        raise ValueError("Use only one AND NOT operator in a query.")

    and_parts = re.split(r"\s+AND\s+", raw_query, flags=re.I)
    if len(and_parts) > 1:
        phrases = tuple(
            _clean_phrase_operand(part, "Each AND phrase") for part in and_parts
        )
        if len(set(phrases)) != len(phrases):
            raise ValueError("AND operands must not be repeated.")
        return ParsedQuery(
            query_type="AND",
            display_query=" AND ".join(phrases),
            vector_query=" ".join(phrases),
            terms=tuple(term for phrase in phrases for term in phrase.split()),
            phrase_operands=phrases,
        )

    phrase = _clean_phrase_operand(raw_query, "The phrase query")
    if " and " in f" {phrase} ":
        raise ValueError("Use AND between terms, for example: customer AND service.")

    return ParsedQuery(
        query_type="PHRASE",
        display_query=phrase,
        vector_query=phrase,
        terms=tuple(phrase.split()),
        phrase_operands=(phrase,),
    )


def execute_query(spark, index, normalized_documents_df, user_input):
    """Run one terminal query and return its matching documents and ranking."""

    parsed = parse_query(user_input)

    if parsed.query_type == "PHRASE":
        phrase_results = {
            parsed.phrase_operands[0]: phrase_search(
                spark, index, parsed.phrase_operands[0]
            )
        }
        matching_docs = list(phrase_results[parsed.phrase_operands[0]])
    elif parsed.query_type == "AND":
        phrase_results = {
            phrase: phrase_search(spark, index, phrase)
            for phrase in parsed.phrase_operands
        }
        matching_docs = boolean_phrase_and(
            spark,
            index,
            parsed.phrase_operands,
            phrase_results=phrase_results,
        )
    else:
        phrase_results = {
            phrase: phrase_search(spark, index, phrase)
            for phrase in parsed.phrase_operands
        }
        matching_docs = boolean_phrase_and_not(
            spark,
            index,
            parsed.phrase_operands[0],
            parsed.phrase_operands[1],
            phrase_results=phrase_results,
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
        "phrase_results": phrase_results,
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

    lines.append("Phrase result sets and starting positions:")
    for phrase, phrase_matches in result["phrase_results"].items():
        lines.append(f'  "{phrase}":')
        if phrase_matches:
            lines.extend(
                f"    {doc_id}: {positions}"
                for doc_id, positions in phrase_matches.items()
            )
        else:
            lines.append("    No exact phrase match.")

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
