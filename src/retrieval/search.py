from dataclasses import dataclass

from src.retrieval.boolean_queries import boolean_and, boolean_and_not
from src.retrieval.phrase_search import phrase_search
from src.retrieval.query_parser import AND, AND_NOT, ParsedQuery, parse_query
from src.retrieval.query_vector import build_query_vector, normalize_query_vector
from src.retrieval.ranking import rank_documents
from src.retrieval.similarity import calculate_similarity
from src.weighting.collection import analyze_collection


@dataclass(frozen=True)
class QueryResult:
    parsed: ParsedQuery
    phrase_matches: dict
    matching_docs: list
    query_rows: list
    query_length: float
    query_weights: dict
    ranking: list


class SearchEngine:
    def __init__(self, index, doc_ids=None):
        self.index = index
        self.stats = analyze_collection(index, doc_ids)

    def search(self, text):
        parsed = text if isinstance(text, ParsedQuery) else parse_query(text)

        phrase_matches = {
            phrase: phrase_search(self.index, phrase) for phrase in parsed.operands
        }
        doc_sets = [set(matches) for matches in phrase_matches.values()]

        if parsed.query_type == AND:
            matching = boolean_and(*doc_sets)
        elif parsed.query_type == AND_NOT:
            matching = boolean_and_not(doc_sets[0], doc_sets[1])
        else:
            matching = boolean_and(doc_sets[0])

        rows = build_query_vector(parsed.vector_text, self.stats.idf)
        length, weights = normalize_query_vector(rows)
        scores = calculate_similarity(
            self.stats.normalized, weights, self.stats.doc_ids
        )

        return QueryResult(
            parsed=parsed,
            phrase_matches=phrase_matches,
            matching_docs=matching,
            query_rows=rows,
            query_length=length,
            query_weights=weights,
            ranking=rank_documents(scores, matching),
        )
