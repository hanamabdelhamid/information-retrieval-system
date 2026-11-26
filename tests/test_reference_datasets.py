"""Check Part B against the PDF's expected outputs for all four datasets."""

import unittest

from src.retrieval.search import SearchEngine
from tests.pdf_reference import DATASETS, build_index


class TestAgainstPdfReference(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engines = {
            name: SearchEngine(build_index(data["texts"]))
            for name, data in DATASETS.items()
        }

    def test_document_vector_lengths(self):
        for name, data in DATASETS.items():
            engine = self.engines[name]
            for doc_id, expected in zip(engine.stats.doc_ids, data["lengths"]):
                with self.subTest(dataset=name, doc=doc_id):
                    self.assertAlmostEqual(
                        engine.stats.doc_lengths[doc_id], expected, places=4
                    )

    def test_normalized_vectors_have_unit_length(self):
        for name, engine in self.engines.items():
            for doc_id in engine.stats.doc_ids:
                total = sum(
                    row.get(doc_id, 0) ** 2
                    for row in engine.stats.normalized.values()
                )
                with self.subTest(dataset=name, doc=doc_id):
                    self.assertAlmostEqual(total, 1.0, places=9)

    def test_phrase_matches_and_positions(self):
        for name, data in DATASETS.items():
            for phrase, expected in data["phrase_starts"].items():
                with self.subTest(dataset=name, phrase=phrase):
                    result = self.engines[name].search(phrase)
                    self.assertEqual(result.phrase_matches[phrase], expected)

    def test_similarity_scores_ranking_and_query_length(self):
        for name, data in DATASETS.items():
            for query, (length, scores) in data["queries"].items():
                with self.subTest(dataset=name, query=query):
                    result = self.engines[name].search(query)
                    self.assertAlmostEqual(result.query_length, length, places=6)
                    self.assertEqual(
                        sorted(d for _, d, _ in result.ranking), sorted(scores)
                    )
                    for _, doc_id, score in result.ranking:
                        self.assertAlmostEqual(score, scores[doc_id], places=4)

                    ranked = [s for _, _, s in result.ranking]
                    self.assertEqual(ranked, sorted(ranked, reverse=True))

    def test_assigned_ranking_orders(self):
        # Orders printed in the PDF (they differ from document-number order).
        expected = {
            ("technology", "machine learning"): ["d1", "d5", "d10", "d2", "d7"],
            ("technology", "machine learning AND NOT data science"): ["d1", "d10", "d2", "d7"],
            ("education", "online learning"): ["d1", "d5", "d2", "d9"],
            ("education", "student assessment"): ["d3", "d5", "d8"],
            ("healthcare", "medical research"): ["d5", "d3", "d8"],
            ("business", "sales growth"): ["d5", "d3", "d8", "d7"],
        }
        for (name, query), order in expected.items():
            with self.subTest(dataset=name, query=query):
                result = self.engines[name].search(query)
                self.assertEqual([d for _, d, _ in result.ranking], order)

    def test_boolean_and_and_and_not(self):
        expected = {
            "healthcare": (["d5"], ["d1", "d6"]),
            "technology": (["d5"], ["d1", "d2", "d7", "d10"]),
            "education": (["d5"], ["d1", "d2", "d9"]),
            "business": (["d5"], ["d1", "d2", "d10"]),
        }
        for name, (and_docs, and_not_docs) in expected.items():
            queries = list(DATASETS[name]["queries"])
            with self.subTest(dataset=name, operator="AND"):
                self.assertEqual(
                    self.engines[name].search(queries[2]).matching_docs, and_docs
                )
            with self.subTest(dataset=name, operator="AND NOT"):
                self.assertEqual(
                    self.engines[name].search(queries[3]).matching_docs, and_not_docs
                )


if __name__ == "__main__":
    unittest.main()
