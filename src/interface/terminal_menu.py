"""Interactive terminal interface for the information-retrieval system."""

from dataclasses import dataclass
import re

from pyspark.sql import SparkSession, functions as F

from src.indexing.index_storage import load_index
from src.indexing.phrase_search import phrase_search
from src.main import build_normalized_document_vectors
from src.retrieval.query_vector import (
    build_query_vector,
    format_query_vector,
    normalize_query_vector,
)
from src.retrieval.ranking import rank_documents
from src.retrieval.similarity import calculate_cosine_similarity


HELP_TEXT = """
Supported query formats
  "customer service"       Exact phrase search
  detail "customer service"       Detail Exact phrase search
  customer service          Exact phrase search (quotes are optional)
  "customer service" AND "sales growth"
                            Documents containing both phrases
  customer service AND NOT sales growth
                            Documents with the first phrase but not the second
  (each side of AND / AND NOT is a phrase of one or more words)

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
    operands: tuple[str, ...] = ()


def _clean_text(value):
    return " ".join(value.lower().split())


def _is_quoted(value):
    return (
        len(value) >= 2
        and value[0] in {'"', "'"}
        and value[-1] == value[0]
        and value[0] not in value[1:-1]
    )


def _clean_operand(value, label):
    """Normalize one phrase operand (a sentence of one or more words)."""

    value = value.strip()
    if _is_quoted(value):
        value = value[1:-1]
    cleaned = _clean_text(value.replace('"', " ").replace("'", " "))
    if not cleaned:
        raise ValueError(f"{label} cannot be empty.")
    return cleaned


def parse_query(user_input):
    """Parse a phrase, AND, or AND NOT query entered in the terminal.

    Every operand is a phrase (one or more words), for example:
        "customer service" AND "sales growth"
        customer service AND NOT sales growth
    """

    if not isinstance(user_input, str) or not user_input.strip():
        raise ValueError("Enter a query, or type help for examples.")

    raw_query = user_input.strip()

    if _is_quoted(raw_query):
        phrase = _clean_operand(raw_query, "The phrase query")
        return ParsedQuery(
            query_type="PHRASE",
            display_query=phrase,
            vector_query=phrase,
            terms=tuple(phrase.split()),
            operands=(phrase,),
        )

    and_not_parts = re.split(r"\s+AND\s+NOT\s+", raw_query, flags=re.I)
    if len(and_not_parts) == 2:
        include = _clean_operand(and_not_parts[0], "The included side")
        exclude = _clean_operand(and_not_parts[1], "The excluded side")
        return ParsedQuery(
            query_type="AND NOT",
            display_query=f"{include} AND NOT {exclude}",
            vector_query=include,
            terms=(include,),
            exclude_term=exclude,
            operands=(include,),
        )
    if len(and_not_parts) > 2:
        raise ValueError("Use only one AND NOT operator in a query.")

    and_parts = re.split(r"\s+AND\s+", raw_query, flags=re.I)
    if len(and_parts) > 1:
        operands = tuple(
            _clean_operand(part, "Each AND operand") for part in and_parts
        )
        if len(set(operands)) != len(operands):
            raise ValueError("AND operands must not be repeated.")
        return ParsedQuery(
            query_type="AND",
            display_query=" AND ".join(operands),
            vector_query=" ".join(operands),
            terms=operands,
            operands=operands,
        )

    phrase = _clean_operand(raw_query, "The phrase query")
    return ParsedQuery(
        query_type="PHRASE",
        display_query=phrase,
        vector_query=phrase,
        terms=tuple(phrase.split()),
        operands=(phrase,),
    )


def _phrase_docs(spark, index, phrase):
    return set(phrase_search(spark, index, phrase))


def _sort_docs(doc_ids):
    return sorted(
        doc_ids,
        key=lambda d: (int(d[1:]) if d[1:].isdigit() else float("inf"), d),
    )


def execute_query(spark, index, normalized_documents_df, user_input):
    """Run one terminal query and return its matching documents and ranking."""

    parsed = parse_query(user_input)

    if parsed.query_type == "PHRASE":
        phrase_matches = phrase_search(spark, index, parsed.display_query)
        matching_docs = list(phrase_matches)
    elif parsed.query_type == "AND":
        phrase_matches = {}
        phrase_matches = {}
        doc_sets = [_phrase_docs(spark, index, p) for p in parsed.operands]
        matching_docs = _sort_docs(set.intersection(*doc_sets))
    else:
        phrase_matches = {}
        matching_docs = _sort_docs(
            _phrase_docs(spark, index, parsed.operands[0])
            - _phrase_docs(spark, index, parsed.exclude_term)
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

def format_detailed_phrase_result(spark, index, result):
    """Full phrase-query block in the project reference layout."""

    parsed = result["parsed_query"]

    if parsed.query_type != "PHRASE":
        raise ValueError(
            'The detail view is only for phrase queries, '
            'for example: detail "customer service"'
        )

    if not result["matching_docs"]:
        return "No matching documents found."

    phrase = parsed.display_query
    n_words = len(phrase.split())

    lines = [
        f'Phrase query: "{phrase}"',
        "",
        f"{'Matched document':<20}{'Starting positions':<24}{'Phrase token ranges'}",
    ]
    for doc_id, starts in result["phrase_matches"].items():
        positions = ", ".join(str(s) for s in starts)
        ranges = ", ".join(f"{s}-{s + n_words - 1}" for s in starts)
        lines.append(f"{doc_id:<20}{positions:<24}{ranges}")

    vector_df = normalize_query_vector(
        build_query_vector(spark, index, parsed.vector_query)
    )
    lines += [
        "",
        format_query_vector(
            phrase, vector_df, title=f'Similarity for phrase query: "{phrase}"'
        ),
        "",
        f"{'Matched document':<20}{'Similarity'}",
    ]
    for _, doc_id, score in result["ranking"]:
        lines.append(f"{doc_id:<20}{score:.4f}")

    lines += [
        "",
        "Ranking (highest similarity first): "
        + " > ".join(doc_id for _, doc_id, _ in result["ranking"]),
    ]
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

            detail = command.startswith("detail ")
            query_text = user_input[len("detail "):].strip() if detail else user_input

            try:
                result = execute_query(
                    spark, index, normalized_documents_df, query_text
                )
                if detail:
                    print(format_detailed_phrase_result(spark, index, result))
                else:
                    print(format_query_result(result))
            except ValueError as error:
                print(f"Input error: {error}")
            except Exception as error:  # Keep one malformed query from ending the session.
                print(f"Search error: {error}")
    finally:
        spark.stop()


if __name__ == "__main__":
    run_terminal_interface()
