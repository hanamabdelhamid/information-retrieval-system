"""
    python -m src.main --data data/business
    python -m src.main --data data/travel
    python -m src.main --data data/other --query "some phrase"
"""

import argparse
import json
import re
from pathlib import Path

from src.config import DATA_DIR, output_dir_for
from src.corpus import dataset_fingerprint, discover_documents
from src.indexing.index_storage import (
    index_path_for,
    load_index,
    read_fingerprint,
    save_fingerprint,
    save_index,
)
from src.retrieval.search import SearchEngine
from src.utils.output_formatter import (
    format_index,
    format_query_result,
    save_text,
    write_df_idf_csv,
    write_doc_lengths_csv,
    write_matrix_csv,
)

QUERIES_FILE = "queries.json"

def slugify(text):
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_") or "query"

def get_index(data_dir, output_dir, use_cached=False, builder=None):
    path = index_path_for(output_dir)
    fingerprint = dataset_fingerprint(data_dir)

    if use_cached and path.exists() and read_fingerprint(path) == fingerprint:
        return load_index(path)

    if builder is None:
        from src.indexing.positional_index import build_positional_index as builder

    index = builder(data_dir)
    save_index(index, path)
    save_fingerprint(path, fingerprint)
    return index

def write_csv_tables(stats, output_dir):
    tables_dir = output_dir / "tables"
    docs, terms = stats.doc_ids, stats.terms

    matrices = {
        "raw_tf": stats.tf,
        "weighted_tf": stats.weighted_tf,
        "tfidf": stats.tfidf,
        "normalized_tfidf": stats.normalized,
    }
    for name, matrix in matrices.items():
        write_matrix_csv(tables_dir / f"{name}.csv", matrix, terms, docs)

    write_df_idf_csv(tables_dir / "df_idf.csv", stats)
    write_doc_lengths_csv(tables_dir / "document_lengths.csv", stats)

def load_queries(data_dir, cli_queries, queries_file):
    if cli_queries:
        return list(cli_queries)

    path = Path(queries_file) if queries_file else Path(data_dir) / QUERIES_FILE
    if not path.exists():
        return []

    queries = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(queries, list) or not all(isinstance(q, str) for q in queries):
        raise SystemExit(f"{path} must contain a JSON list of query strings.")
    return queries

def run(data_dir, queries, use_cached_index=False, output_dir=None, builder=None):
    data_dir = Path(data_dir)
    output_dir = Path(output_dir) if output_dir else output_dir_for(data_dir)
    documents = discover_documents(data_dir)

    index = get_index(data_dir, output_dir, use_cached_index, builder)
    print(format_index(index))

    engine = SearchEngine(index, doc_ids=list(documents))
    write_csv_tables(engine.stats, output_dir)

    for query in queries:
        save_text(
            format_query_result(engine.search(query)),
            output_dir / "queries" / f"{slugify(query)}.txt",
        )

    return engine

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data", default=DATA_DIR, help="folder with the .txt documents")
    parser.add_argument("--query", action="append", help="phrase / AND / AND NOT query (repeatable)")
    parser.add_argument("--queries-file", help=f"JSON list of queries (default: <data>/{QUERIES_FILE})")
    parser.add_argument("--use-cached-index", action="store_true",
                        help="skip Spark if a saved index matches the documents (faster)")
    args = parser.parse_args(argv)

    queries = load_queries(args.data, args.query, args.queries_file)
    run(args.data, queries, args.use_cached_index)

if __name__ == "__main__":
    main()
