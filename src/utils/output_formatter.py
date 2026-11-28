import csv
from pathlib import Path

from src.corpus import sort_doc_ids
from src.retrieval.query_parser import AND, AND_NOT

def save_text(text, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text + "\n", encoding="utf-8")

def format_number(value):
    return "0" if value == 0 else f"{value:.4f}"

def format_index(index):
    width = max(len(t) for t in index) + 2
    lines = []
    for term in sorted(index):
        postings = "; ".join(
            f"{doc}: {', '.join(map(str, index[term][doc]))}"
            for doc in sort_doc_ids(index[term])
        )
        lines.append(f"{term.ljust(width)}{postings}")
    return "\n".join(lines)

def _write_csv(path, header, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)

def write_matrix_csv(path, matrix, terms, doc_ids):
    rows = (
        [term, *(format_number(matrix.get(term, {}).get(d, 0)) for d in doc_ids)]
        for term in terms
    )
    _write_csv(path, ["term", *doc_ids], rows)

def write_df_idf_csv(path, stats):
    rows = (
        [term, stats.df[term], format_number(stats.idf[term])]
        for term in stats.terms
    )
    _write_csv(path, ["term", "df", "idf"], rows)

def write_doc_lengths_csv(path, stats):
    rows = (
        [doc_id, format_number(stats.doc_lengths[doc_id])]
        for doc_id in stats.doc_ids
    )
    _write_csv(path, ["doc_id", "vector_length"], rows)

def _phrase_table(phrase, matches):
    n_words = len(phrase.split())
    lines = [
        f'Phrase query: "{phrase}"',
        f"{'Matched document':<20}{'Starting positions':<22}Phrase token ranges",
    ]
    for doc_id, starts in matches.items():
        lines.append(
            f"{doc_id:<20}{', '.join(map(str, starts)):<22}"
            + ", ".join(f"{s}-{s + n_words - 1}" for s in starts)
        )
    if not matches:
        lines.append("(no matching documents)")
    return "\n".join(lines)

def format_query_result(result):
    parsed = result.parsed
    blocks = [_phrase_table(p, m) for p, m in result.phrase_matches.items()]

    if parsed.query_type == AND:
        blocks.append(
            f'Boolean AND: "{parsed.display}"\n'
            f"Intersection: {', '.join(result.matching_docs) or '(none)'}"
        )
        label = "Boolean AND query"
    elif parsed.query_type == AND_NOT:
        blocks.append(
            f'Boolean AND NOT: "{parsed.display}"\n'
            "Documents with the first phrase but not the second: "
            f"{', '.join(result.matching_docs) or '(none)'}"
        )
        label = "Boolean AND NOT query"
    else:
        label = "phrase query"

    vector = [
        f'Similarity for {label}: "{parsed.display}"',
        f"Query vector length = {result.query_length:.6f}",
        f"{'Query term':<16}{'Weighted TF':<14}{'Query TF-IDF':<14}"
        "Normalized query weight",
    ]
    vector += [
        f"{term:<16}{w_tf:<14.4f}{tfidf:<14.4f}{result.query_weights[term]:.4f}"
        for term, _, w_tf, tfidf in result.query_rows
    ]
    if result.query_rows:
        blocks.append("\n".join(vector))

    if result.ranking:
        scores = [f"{'Matched document':<20}Similarity"]
        scores += [f"{d:<20}{s:.4f}" for _, d, s in result.ranking]
        scores.append(
            "Ranking (highest similarity first): "
            + " > ".join(d for _, d, _ in result.ranking)
        )
        blocks.append("\n".join(scores))
    else:
        blocks.append("No matching documents.")

    return "\n\n".join(blocks)
