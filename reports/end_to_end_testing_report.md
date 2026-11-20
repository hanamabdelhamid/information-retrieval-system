# End to End Retrieval Testing Report

## Scope

The complete retrieval pipeline was tested with the four assigned topic queries: `customer service`, `sales growth`, `market research`, and `product development`. Each query uses the same project components from start to finish and is checked against fixed reference outputs.

## Integrated query flow

1. The positional index supplies each query term's document postings and positions.
2. Phrase search uses those positions to find only documents where the two terms are consecutive and in the requested order.
3. Boolean AND returns documents that contain both query terms, even when the terms are not adjacent.
4. The query-vector module calculates weighted TF-IDF for the query and normalizes it to a unit vector.
5. The normalized document vectors are compared with the normalized query vector using cosine similarity.
6. Documents are sorted by descending similarity score. Ties are resolved by numeric document ID, so `d2` comes before `d10`.

## Reference comparison

For every assigned query, the end-to-end test compares all of the following to the expected project result:

- positional-index postings and positions for both terms;
- exact phrase-match documents and starting positions;
- Boolean AND document list;
- normalized query-vector weights;
- all ten cosine similarity scores and their ranks.

The normalized document vectors are also checked independently: all ten documents must be present, each vector must have length 1, and the known `d1` values for `customer` and `service` must match the reference matrix.

## Expected top-ranked documents

| Query | Highest-ranked document | Cosine similarity |
| --- | --- | ---: |
| customer service | d1 | 1.000000 |
| sales growth | d5 | 0.484723 |
| market research | d6 | 0.412255 |
| product development | d9 | 0.697027 |

## Evidence and repeatability

Run `python -m src.main` from the repository root. A mismatch raises an error instead of silently accepting incorrect results. On success, the program writes one full evidence file per query and a combined result file in `outputs/end_to_end/`. It also refreshes the similarity-only evidence in `outputs/queries/similarity_rankings.txt`.
