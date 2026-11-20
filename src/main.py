"""End-to-end retrieval workflow and evidence generation for the project."""

from collections import defaultdict
from pathlib import Path
import math
import re

from pyspark.sql import SparkSession, functions as F

from src.config import OUTPUT_DIR
from src.indexing.index_storage import load_index
from src.indexing.phrase_search import phrase_search
from src.reference_outputs import (
    ASSIGNED_QUERIES,
    NORMALIZED_DOCUMENT_REFERENCE,
    REFERENCE_OUTPUTS,
)
from src.retrieval.boolean_queries import (
    boolean_phrase_and,
    boolean_phrase_and_not,
)
from src.retrieval.query_vector import build_query_vector, normalize_query_vector
from src.retrieval.ranking import rank_documents
from src.retrieval.similarity import calculate_cosine_similarity
from src.utils.output_formatter import save_text
from src.weighting.document_frequency import calculate_df, calculate_idf
from src.weighting.normalization import (
    calculate_document_vector_lengths,
    normalize_tfidf,
)
from src.weighting.term_frequency import calculate_tf, calculate_weighted_tf
from src.weighting.tfidf import calculate_tfidf


DEFAULT_QUERIES = ASSIGNED_QUERIES
SCORE_TOLERANCE = 1e-5
# Query and document-vector references were published to four decimal places.
WEIGHT_TOLERANCE = 5e-5
# The same two phrases are intentionally reused by the final two assigned
# queries.  Caching their positional results avoids repeating identical Spark
# jobs while still invoking the real phrase-search component at least once.
_PHRASE_RESULT_CACHE = {}


def _safe_query_filename(query, prefix):
    """Create a predictable evidence filename from a query."""

    slug = re.sub(r"[^a-z0-9]+", "_", query.lower()).strip("_")
    return f"{prefix}_{slug or 'query'}.txt"


def _document_sort_key(doc_id):
    suffix = doc_id[1:]
    return (int(suffix) if suffix.isdigit() else float("inf"), doc_id)


def build_normalized_document_vectors(spark, index):
    """Build the L2-normalized TF-IDF vector for every collection document."""

    tf_df = calculate_tf(spark, index)
    weighted_tf_df = calculate_weighted_tf(tf_df)
    idf_df = calculate_idf(calculate_df(tf_df))
    tfidf_df = calculate_tfidf(weighted_tf_df, idf_df)
    document_lengths_df = calculate_document_vector_lengths(tfidf_df)

    return normalize_tfidf(tfidf_df, document_lengths_df)


def validate_normalized_document_vectors(normalized_documents_df):
    """Validate Module 2 vectors against their normalization requirements."""

    vectors = defaultdict(dict)
    for row in normalized_documents_df.collect():
        vectors[row["doc_id"]][row["term"]] = float(
            row["normalized_tfidf"]
        )

    all_documents_present = set(vectors) == {f"d{i}" for i in range(1, 11)}
    unit_lengths = all(
        math.isclose(
            math.sqrt(sum(weight * weight for weight in terms.values())),
            1.0,
            abs_tol=SCORE_TOLERANCE,
        )
        for terms in vectors.values()
    )
    reference_weights_match = all(
        math.isclose(
            vectors[doc_id].get(term, 0.0),
            expected_weight,
            abs_tol=WEIGHT_TOLERANCE,
        )
        for doc_id, terms in NORMALIZED_DOCUMENT_REFERENCE.items()
        for term, expected_weight in terms.items()
    )

    return {
        "all_documents_present": all_documents_present,
        "unit_lengths": unit_lengths,
        "reference_weights_match": reference_weights_match,
        "all_passed": (
            all_documents_present
            and unit_lengths
            and reference_weights_match
        ),
    }


def _compare_query_to_reference(query_result):
    """Compare every stage of one query pipeline with its approved output."""

    reference = REFERENCE_OUTPUTS[query_result["query"]]
    actual_weights = {
        term: normalized_weight
        for term, _, normalized_weight in query_result["query_vector"]
    }
    expected_weights = reference["query_vector"]
    query_vector_matches = (
        set(actual_weights) == set(expected_weights)
        and all(
            math.isclose(
                actual_weights[term], expected_weight,
                abs_tol=WEIGHT_TOLERANCE,
            )
            for term, expected_weight in expected_weights.items()
        )
    )

    actual_ranking = query_result["ranking"]
    expected_ranking = reference["ranking"]
    ranking_matches = (
        [doc_id for _, doc_id, _ in actual_ranking]
        == [doc_id for doc_id, _ in expected_ranking]
        and all(
            math.isclose(
                actual_score,
                expected_score,
                abs_tol=SCORE_TOLERANCE,
            )
            for (_, _, actual_score), (_, expected_score)
            in zip(actual_ranking, expected_ranking, strict=True)
        )
    )

    checks = {
        "positional_index": query_result["postings"] == reference["postings"],
        "phrase_search": (
            query_result["phrase_results"] == reference["phrase_results"]
        ),
        "boolean_phrase_operation": (
            query_result["matching_docs"] == reference["matching_docs"]
        ),
        "query_vector": query_vector_matches,
        "similarity_and_ranking": ranking_matches,
    }
    checks["all_passed"] = all(checks.values())
    return checks


def _parse_assigned_query(query):
    """Split a configured query into phrase operands and vector text.

    Operators join complete phrases, not isolated terms.  Thus the query
    ``customer service AND sales growth`` means the intersection of two
    exact-phrase result sets.  The AND NOT vector deliberately uses only the
    included phrase, matching the course requirement.
    """

    cleaned_query = " ".join(query.lower().split())
    and_not_parts = re.split(r"\s+and\s+not\s+", cleaned_query, flags=re.I)
    if len(and_not_parts) == 2:
        include_phrase, exclude_phrase = and_not_parts
        if include_phrase and exclude_phrase:
            return "AND NOT", (include_phrase, exclude_phrase), include_phrase
    elif len(and_not_parts) > 2:
        raise ValueError("Use only one AND NOT operator in a query.")

    and_parts = re.split(r"\s+and\s+", cleaned_query, flags=re.I)
    if len(and_parts) > 1:
        if any(not phrase for phrase in and_parts):
            raise ValueError("Each AND side must be a non-empty phrase.")
        return "AND", tuple(and_parts), " ".join(and_parts)

    if not cleaned_query:
        raise ValueError("Query cannot be empty.")
    return "PHRASE", (cleaned_query,), cleaned_query


def _get_phrase_matches(spark, index, phrase):
    """Get a positional phrase result, reusing it only for this index object."""

    cache_key = (id(index), phrase)
    if cache_key not in _PHRASE_RESULT_CACHE:
        _PHRASE_RESULT_CACHE[cache_key] = phrase_search(spark, index, phrase)
    return _PHRASE_RESULT_CACHE[cache_key]


def run_query_pipeline(spark, index, normalized_documents_df, query):
    """Run one query through every project retrieval component.

    Flow: positional index -> phrase search and Boolean AND -> normalized query
    vector -> cosine similarity against normalized document vectors -> ranking.
    The returned dictionaries are plain Python values so they can be compared
    directly with reference outputs and written as durable evidence.
    """

    if query not in REFERENCE_OUTPUTS:
        raise ValueError(f"No reference output is configured for: {query!r}")

    query_type, phrases, vector_query = _parse_assigned_query(query)
    terms = [term for phrase in phrases for term in phrase.split()]
    if any(term not in index for term in terms):
        raise ValueError(f"Query contains a term missing from the index: {query}")

    postings = {term: index[term] for term in dict.fromkeys(terms)}
    phrase_results = {
        phrase: _get_phrase_matches(spark, index, phrase)
        for phrase in phrases
    }

    if query_type == "PHRASE":
        matching_docs = sorted(phrase_results[phrases[0]], key=_document_sort_key)
    elif query_type == "AND":
        matching_docs = boolean_phrase_and(
            spark, index, phrases, phrase_results=phrase_results
        )
    else:
        matching_docs = boolean_phrase_and_not(
            spark,
            index,
            phrases[0],
            phrases[1],
            phrase_results=phrase_results,
        )

    normalized_query_df = normalize_query_vector(
        build_query_vector(spark, index, vector_query)
    )
    query_vector = [
        (
            row["term"],
            float(row["tfidf"]),
            float(row["normalized_tfidf"]),
        )
        for row in normalized_query_df.orderBy("term").collect()
    ]

    score_df = calculate_cosine_similarity(
        spark,
        normalized_documents_df,
        normalized_query_df,
    )
    # A phrase query shows the collection-wide score table.  Boolean results
    # are first filtered by their phrase-set operation, then ranked.
    ranking_source = score_df
    if query_type != "PHRASE":
        ranking_source = score_df.filter(F.col("doc_id").isin(matching_docs))
    ranking = [
        (int(row["rank"]), row["doc_id"], float(row["similarity_score"]))
        for row in rank_documents(ranking_source).collect()
    ]

    result = {
        "query": query,
        "query_type": query_type,
        "postings": postings,
        "phrase_results": phrase_results,
        "matching_docs": matching_docs,
        "query_vector": query_vector,
        "ranking": ranking,
    }
    result["checks"] = _compare_query_to_reference(result)
    return result


def _format_postings(postings):
    lines = []
    for term, documents in postings.items():
        formatted_documents = "; ".join(
            f"{doc_id}: {positions}"
            for doc_id, positions in sorted(
                documents.items(), key=lambda item: _document_sort_key(item[0])
            )
        )
        lines.append(f"{term}: {formatted_documents}")
    return "\n".join(lines)


def _format_phrase_results(phrase_results):
    """Format every phrase operand and its exact positional matches."""

    lines = []
    for phrase, phrase_matches in phrase_results.items():
        lines.append(f'"{phrase}":')
        if phrase_matches:
            lines.extend(
                f"  {doc_id}: starts at {positions}"
                for doc_id, positions in phrase_matches.items()
            )
        else:
            lines.append("  No exact phrase match.")
    return "\n".join(lines)


def _format_query_vector(query_vector):
    lines = [f"{'Term':<16}{'TF-IDF':<14}{'Normalized'}"]
    lines.extend(
        f"{term:<16}{tfidf:<14.4f}{normalized_weight:.4f}"
        for term, tfidf, normalized_weight in query_vector
    )
    return "\n".join(lines)


def _format_ranking(ranking):
    lines = [f"{'Rank':<8}{'Document':<14}{'Cosine similarity'}"]
    lines.extend(
        f"{rank:<8}{doc_id:<14}{score:.6f}"
        for rank, doc_id, score in ranking
    )
    return "\n".join(lines)


def format_end_to_end_result(result, document_vector_checks):
    """Create a readable, complete evidence record for one query."""

    check_lines = [
        f"{label.replace('_', ' ').title()}: "
        f"{'PASS' if passed else 'FAIL'}"
        for label, passed in result["checks"].items()
    ]
    document_check_lines = [
        f"{label.replace('_', ' ').title()}: "
        f"{'PASS' if passed else 'FAIL'}"
        for label, passed in document_vector_checks.items()
    ]

    return "\n".join([
        "=" * 68,
        f'END-TO-END QUERY: "{result["query"]}"',
        "=" * 68,
        f"Query operation: {result['query_type']}",
        "",
        "1. Positional index postings",
        _format_postings(result["postings"]),
        "",
        "2. Exact phrase result sets",
        _format_phrase_results(result["phrase_results"]),
        "",
        "3. Final matching documents",
        ", ".join(result["matching_docs"]) or "No matching documents.",
        "",
        "4. Normalized query vector",
        _format_query_vector(result["query_vector"]),
        "",
        "5. Cosine similarity scores and ranking",
        _format_ranking(result["ranking"]),
        "",
        "6. Reference-output comparison",
        *check_lines,
        "",
        "Normalized document-vector checks",
        *document_check_lines,
        "=" * 68,
    ])


def format_similarity_ranking(result):
    """Preserve the concise similarity-only evidence from the first task."""

    return "\n".join([
        "=" * 60,
        f'Query: "{result["query"]}"',
        "=" * 60,
        _format_ranking(result["ranking"]),
        "-" * 60,
        f"Documents scored: {len(result['ranking'])}",
        "=" * 60,
    ])


def generate_end_to_end_evidence(spark, index, queries=DEFAULT_QUERIES):
    """Test every assigned query, save evidence, and fail on any mismatch."""

    if not queries:
        raise ValueError("At least one query is required.")

    print("Building normalized document vectors...", flush=True)
    normalized_documents_df = build_normalized_document_vectors(spark, index).cache()
    print("Checking normalized document vectors...", flush=True)
    document_vector_checks = validate_normalized_document_vectors(
        normalized_documents_df
    )
    e2e_dir = OUTPUT_DIR / "end_to_end"
    query_dir = OUTPUT_DIR / "queries"
    e2e_blocks = []
    similarity_blocks = []
    results = []

    for number, query in enumerate(queries, start=1):
        print(
            f"Running query {number}/{len(queries)}: {query}",
            flush=True,
        )
        result = run_query_pipeline(
            spark, index, normalized_documents_df, query
        )
        formatted_e2e = format_end_to_end_result(
            result, document_vector_checks
        )
        formatted_similarity = format_similarity_ranking(result)

        save_text(
            formatted_e2e,
            e2e_dir / _safe_query_filename(query, "end_to_end"),
        )
        save_text(
            formatted_similarity,
            query_dir / _safe_query_filename(query, "similarity"),
        )
        e2e_blocks.append(formatted_e2e)
        similarity_blocks.append(formatted_similarity)
        results.append(result)

    print("Writing evidence files...", flush=True)
    end_to_end_path = e2e_dir / "end_to_end_results.txt"
    similarity_path = query_dir / "similarity_rankings.txt"
    save_text("\n\n".join(e2e_blocks), end_to_end_path)
    save_text("\n\n".join(similarity_blocks), similarity_path)

    all_passed = document_vector_checks["all_passed"] and all(
        result["checks"]["all_passed"] for result in results
    )
    if not all_passed:
        raise AssertionError(
            "End-to-end test failed. See the evidence files for details."
        )

    return end_to_end_path, results


def generate_similarity_evidence(spark, index, queries=DEFAULT_QUERIES):
    """Backward-compatible entry point for similarity-only evidence."""

    generate_end_to_end_evidence(spark, index, queries)
    return OUTPUT_DIR / "queries" / "similarity_rankings.txt"


def main():
    print("Starting the information-retrieval end-to-end test...", flush=True)
    spark = (
        SparkSession.builder
        .appName("BusinessEndToEndRetrieval")
        # Two local workers are sufficient for this ten-document corpus and
        # avoid creating one Python worker per logical CPU on Windows.
        .master("local[2]")
        .config("spark.ui.enabled", "false")
        .config("spark.sql.shuffle.partitions", "2")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")

    try:
        index = load_index()
        print("Index loaded. Starting retrieval checks...", flush=True)
        evidence_path, results = generate_end_to_end_evidence(spark, index)
        print("All end-to-end reference checks passed.")
        for result in results:
            rank, document, score = result["ranking"][0]
            print(
                f'- "{result["query"]}": rank {rank} is {document} '
                f"with score {score:.6f}"
            )
        print(f"Evidence saved to: {Path(evidence_path)}")
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
