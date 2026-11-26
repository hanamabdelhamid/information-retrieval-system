"""Readable text / CSV output for every stage of the project."""

import csv
from pathlib import Path

from src.corpus import sort_doc_ids
from src.retrieval.query_parser import AND, AND_NOT

RULE = "=" * 72


def save_text(text, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text + "\n", encoding="utf-8")


def section(title):
    return f"{RULE}\n{title}\n{RULE}"


# --------------------------------------------------------------- matrices
def _cell(value, integer):
    if value == 0:
        return "0"
    return str(int(value)) if integer else f"{value:.4f}"


def format_matrix(matrix, terms, doc_ids, integer=False):
    """Term x document table. Missing entries are shown as 0."""

    width = max(len(t) for t in terms + ["Term"]) + 2
    lines = ["Term".ljust(width) + "".join(d.rjust(9) for d in doc_ids)]
    for term in terms:
        row = matrix.get(term, {})
        lines.append(
            term.ljust(width)
            + "".join(_cell(row.get(d, 0), integer).rjust(9) for d in doc_ids)
        )
    return "\n".join(lines)


def format_df_idf(stats):
    width = max(len(t) for t in stats.terms + ["Term"]) + 2
    header = f"IDF = log10({stats.num_docs} / DF)"
    lines = [f"{'Term'.ljust(width)}{'DF'.rjust(5)}  {header}"]
    lines += [
        f"{t.ljust(width)}{stats.df[t]:>5}  {stats.idf[t]:>{len(header)}.4f}"
        for t in stats.terms
    ]
    return "\n".join(lines)


def format_doc_lengths(stats):
    lines = [f"{'Document':<10}Vector length"]
    lines += [f"{d:<10}{stats.doc_lengths[d]:.4f}" for d in stats.doc_ids]
    return "\n".join(lines)


def format_index(index):
    """Term -> documents and 1-based positions (Part A output)."""

    width = max(len(t) for t in index) + 2
    lines = []
    for term in sorted(index):
        postings = "; ".join(
            f"{doc}: {', '.join(map(str, index[term][doc]))}"
            for doc in sort_doc_ids(index[term])
        )
        lines.append(f"{term.ljust(width)}{postings}")
    return "\n".join(lines)


def write_matrix_csv(path, matrix, terms, doc_ids):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["term", *doc_ids])
        for term in terms:
            row = matrix.get(term, {})
            writer.writerow([term, *(f"{row.get(d, 0):.6f}" for d in doc_ids)])


# ---------------------------------------------------------------- queries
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
    """One query in the layout of the project's reference document."""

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
