"""All collection-level statistics, computed once from the positional index."""

from dataclasses import dataclass

from src.corpus import sort_doc_ids
from src.weighting.document_frequency import calculate_df, calculate_idf
from src.weighting.normalization import (
    calculate_document_vector_lengths,
    normalize_tfidf,
)
from src.weighting.term_frequency import calculate_tf, calculate_weighted_tf
from src.weighting.tfidf import calculate_tfidf


@dataclass(frozen=True)
class CollectionStats:
    """Everything Part B needs, each field in the order the project asks."""

    doc_ids: list          # natural order: d1, d2, ..., d10
    num_docs: int          # N
    tf: dict               # {term: {doc: raw tf}}
    weighted_tf: dict      # {term: {doc: 1 + log10(tf)}}
    df: dict               # {term: document frequency}
    idf: dict              # {term: log10(N / DF)}
    tfidf: dict            # {term: {doc: weighted tf * idf}}
    doc_lengths: dict      # {doc: vector length}
    normalized: dict       # {term: {doc: tfidf / length}}

    @property
    def terms(self):
        return sorted(self.tf)


def analyze_collection(index, doc_ids=None):
    """Build every statistic from a positional index.

    ``doc_ids`` lists all documents of the collection.  Pass it when some
    documents may be empty (they still count towards N).  When omitted, the
    documents found in the index are used.
    """

    if not index:
        raise ValueError("The positional index is empty.")

    found = {doc_id for docs in index.values() for doc_id in docs}
    doc_ids = sort_doc_ids(found if doc_ids is None else doc_ids)

    unknown = found - set(doc_ids)
    if unknown:
        raise ValueError(f"Index contains unknown documents: {sorted(unknown)}")

    tf = calculate_tf(index)
    weighted_tf = calculate_weighted_tf(tf)
    df = calculate_df(tf)
    idf = calculate_idf(df, len(doc_ids))
    tfidf = calculate_tfidf(weighted_tf, idf)
    doc_lengths = calculate_document_vector_lengths(tfidf, doc_ids)

    return CollectionStats(
        doc_ids=doc_ids,
        num_docs=len(doc_ids),
        tf=tf,
        weighted_tf=weighted_tf,
        df=df,
        idf=idf,
        tfidf=tfidf,
        doc_lengths=doc_lengths,
        normalized=normalize_tfidf(tfidf, doc_lengths),
    )
