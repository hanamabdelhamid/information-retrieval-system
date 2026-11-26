"""Run the whole project on any dataset folder.

    python -m src.main                              # default dataset
    python -m src.main --data data/business
    python -m src.main --data data/other --query "some phrase" --query "a AND b"
    python -m src.main --data data/business --rebuild-index

Part A (positional index) runs on Spark and is cached as JSON.
Part B (TF, IDF, TF-IDF, queries, ranking) is plain Python.
"""

import argparse
import json
import re
from pathlib import Path

from src.config import DATA_DIR, output_dir_for
from src.corpus import discover_documents, tokenize
from src.indexing.index_storage import index_path_for, load_index, save_index
from src.retrieval.search import SearchEngine
from src.utils.output_formatter import (
    format_df_idf,
    format_doc_lengths,
    format_index,
    format_matrix,
    format_query_result,
    save_text,
    section,
    write_matrix_csv,
)

QUERIES_FILE = "queries.json"      # optional, lives next to the documents


def slugify(text):
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_") or "query"


# ------------------------------------------------------------ Part A: index
def get_index(data_dir, output_dir, rebuild=False):
    """Load the cached positional index, or build it with Spark."""

    path = index_path_for(output_dir)
    if rebuild or not path.exists():
        from src.indexing.positional_index import build_positional_index

        print(f"Building the positional index with Spark from {data_dir} ...")
        index = build_positional_index(data_dir)
        save_index(index, path)
        return index

    return load_index(path)


def check_index_matches_data(index, documents):
    """Fail early if the cached index was built from a different dataset."""

    indexed = {doc_id for docs in index.values() for doc_id in docs}
    expected = {
        doc_id for doc_id, file in documents.items()
        if tokenize(file.read_text(encoding="utf-8"))
    }
    if indexed != expected:
        raise SystemExit(
            "The saved positional index does not match the documents in the "
            "dataset folder. Run again with --rebuild-index."
        )


# ------------------------------------------------------------- Part B: save
def write_tables(stats, index, output_dir):
    """Write every table to text + CSV and return the combined report text."""

    tables_dir = output_dir / "tables"
    docs, terms = stats.doc_ids, stats.terms

    matrices = [
        ("Raw term frequency (TF)", "raw_tf", stats.tf, True),
        ("Weighted TF = 1 + log10(TF)", "weighted_tf", stats.weighted_tf, False),
        ("TF-IDF = weighted TF x IDF", "tfidf", stats.tfidf, False),
        ("Normalized TF-IDF", "normalized_tfidf", stats.normalized, False),
    ]

    parts = [section(f"Positional index ({len(index)} terms)"), format_index(index)]
    save_text(parts[-1], tables_dir / "positional_index.txt")

    def add(title, name, body):
        parts.extend(["", section(title), body])
        save_text(body, tables_dir / f"{name}.txt")

    add("Raw term frequency (TF)", "raw_tf",
        format_matrix(stats.tf, terms, docs, integer=True))
    add("Weighted TF = 1 + log10(TF)", "weighted_tf",
        format_matrix(stats.weighted_tf, terms, docs))
    add("Document frequency and IDF", "df_idf", format_df_idf(stats))
    add("TF-IDF = weighted TF x IDF", "tfidf",
        format_matrix(stats.tfidf, terms, docs))
    add("Document vector lengths", "document_lengths", format_doc_lengths(stats))
    add("Normalized TF-IDF", "normalized_tfidf",
        format_matrix(stats.normalized, terms, docs))

    for _, name, matrix, _ in matrices:
        write_matrix_csv(tables_dir / f"{name}.csv", matrix, terms, docs)

    return "\n".join(parts)


def load_queries(data_dir, cli_queries, queries_file):
    """Queries come from --query, --queries-file, or <data>/queries.json."""

    if cli_queries:
        return list(cli_queries)

    path = Path(queries_file) if queries_file else Path(data_dir) / QUERIES_FILE
    if not path.exists():
        return []

    queries = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(queries, list) or not all(isinstance(q, str) for q in queries):
        raise SystemExit(f"{path} must contain a JSON list of query strings.")
    return queries


# ---------------------------------------------------------------------- run
def run(data_dir, queries, rebuild_index=False, show_tables=False):
    data_dir = Path(data_dir)
    output_dir = output_dir_for(data_dir)
    documents = discover_documents(data_dir)

    index = get_index(data_dir, output_dir, rebuild_index)
    check_index_matches_data(index, documents)

    engine = SearchEngine(index, doc_ids=list(documents))
    stats = engine.stats
    print(
        f"Dataset '{data_dir.name}': {stats.num_docs} documents, "
        f"{len(index)} unique terms"
    )

    report = [write_tables(stats, index, output_dir)]
    if show_tables:
        print(report[0])

    for query in queries:
        text = format_query_result(engine.search(query))
        save_text(text, output_dir / "queries" / f"{slugify(query)}.txt")
        report.extend(["", section(f"Query: {query}"), text])
        print(f"\n{section(f'Query: {query}')}\n{text}")

    save_text("\n".join(report), output_dir / "report.txt")
    print(f"\nAll results saved to: {output_dir}")
    return engine


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data", default=DATA_DIR, help="folder with the .txt documents")
    parser.add_argument("--query", action="append", help="phrase / AND / AND NOT query (repeatable)")
    parser.add_argument("--queries-file", help=f"JSON list of queries (default: <data>/{QUERIES_FILE})")
    parser.add_argument("--rebuild-index", action="store_true", help="rebuild the Spark positional index")
    parser.add_argument("--show-tables", action="store_true", help="also print every table")
    args = parser.parse_args(argv)

    queries = load_queries(args.data, args.query, args.queries_file)
    run(args.data, queries, args.rebuild_index, args.show_tables)


if __name__ == "__main__":
    main()
