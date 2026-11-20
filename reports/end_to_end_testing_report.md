# End to End Retrieval Testing Report

## Scope

The complete retrieval pipeline was tested with the four assigned queries: `customer service`, `sales growth`, `customer service AND sales growth`, and `customer service AND NOT sales growth`. Each query uses the same project components from start to finish and is checked against fixed reference outputs.

## Integrated query flow

1. The positional index supplies each query term's document postings and positions.
2. Phrase search uses those positions to find only documents where the words are consecutive and in the requested order.
3. Boolean AND intersects the result sets of complete phrases; Boolean AND NOT removes the second phrase's result set from the first phrase's result set.
4. The query-vector module calculates weighted TF-IDF for the query and normalizes it to a unit vector.
5. The normalized document vectors are compared with the normalized query vector using cosine similarity.
6. Documents are sorted by descending similarity score. Ties are resolved by numeric document ID, so `d2` comes before `d10`.

## Reference comparison

For every assigned query, the end-to-end test compares all of the following to the expected project result:

- positional-index postings and positions for both terms;
- exact phrase-result documents and starting positions for every phrase operand;
- final phrase Boolean document list;
- normalized query-vector weights;
- cosine similarity scores and ranks (all ten documents for a plain phrase, or the final matching set for a phrase Boolean query).

The normalized document vectors are also checked independently: all ten documents must be present, each vector must have length 1, and the known `d1` values for `customer` and `service` must match the reference matrix.

## Expected top-ranked documents

| Query | Highest-ranked document | Cosine similarity |
| --- | --- | ---: |
| customer service | d1 | 1.000000 |
| sales growth | d5 | 0.484723 |
| customer service AND sales growth | d5 | 0.637555 |
| customer service AND NOT sales growth | d1 | 1.000000 |

For the phrase Boolean checks, `customer service` matches `{d1, d2, d5, d10}` and `sales growth` matches `{d3, d5, d7, d8}`. Their AND intersection is `{d5}`. Their AND NOT result is `{d1, d2, d10}` because `d5` also contains the excluded phrase.

## Evidence and repeatability

Run `python -m src.main` from the repository root. A mismatch raises an error instead of silently accepting incorrect results. On success, the program writes one full evidence file per query and a combined result file in `outputs/end_to_end/`. It also refreshes the similarity-and-ranking evidence in `outputs/queries/similarity_rankings.txt`.
