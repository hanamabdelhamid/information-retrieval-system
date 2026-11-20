# Cosine Similarity and Document Ranking Report

## Purpose

This report explains how the system scores and ranks the business documents for four assigned queries: `customer service`, `sales growth`, `customer service AND sales growth`, and `customer service AND NOT sales growth`. The complete ranked score tables are saved in `outputs/queries/similarity_rankings.txt`, with one evidence file per query in the same folder.

## Vector preparation

Every document is represented as a TF-IDF vector. For a term *t* in document *d*, the system calculates the weight as:

`TF-IDF(t, d) = (1 + log10(TF(t, d))) × log10(N / DF(t))`

The vector is then normalized to unit length. Normalization divides every term weight by the Euclidean length of its document vector. The query goes through the same process: its term frequencies use weighted TF, its IDF values come from the document collection, and the resulting query vector is normalized.

## Similarity calculation

The similarity between a query vector *q* and document vector *d* is cosine similarity:

`cosine(q, d) = Σ(qt × dt)`

Because both vectors have already been normalized, their dot product equals cosine similarity. A score close to `1.0` means that the document has a term-weight pattern very similar to the query. A score of `0.0` means that the document and query have no indexed terms in common.

## Ranking method

For a plain phrase query, the system calculates a score for all ten documents, including documents with no matching query term. For a phrase Boolean query, it first keeps only the documents in the Boolean result set, then ranks those documents. The AND query vector contains the words from both phrases; the AND NOT query vector contains only the words from the included phrase. It sorts the results from the largest cosine similarity score to the smallest. If two documents have exactly the same score, the system uses the numeric document ID as a deterministic tie-breaker, so `d2` is ordered before `d10`.

The rank is therefore the position after sorting: rank 1 is the most relevant document according to the TF-IDF cosine model. Ranking is based on term importance as well as term overlap: rare terms receive higher IDF weights, while terms that occur in many documents contribute less to a score.

## Evidence

Run `python -m src.main` to regenerate all evidence after changing the corpus or query list. The program prints each complete ranking and writes these files:

- `outputs/queries/similarity_customer_service.txt`
- `outputs/queries/similarity_sales_growth.txt`
- `outputs/queries/similarity_customer_service_and_sales_growth.txt`
- `outputs/queries/similarity_customer_service_and_not_sales_growth.txt`
- `outputs/queries/similarity_rankings.txt` containing all four tables together.
