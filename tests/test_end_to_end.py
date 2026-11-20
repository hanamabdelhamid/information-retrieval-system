import unittest

from pyspark.sql import SparkSession

from src.indexing.index_storage import load_index
from src.main import (
    DEFAULT_QUERIES,
    build_normalized_document_vectors,
    run_query_pipeline,
    validate_normalized_document_vectors,
)


class TestEndToEndRetrieval(unittest.TestCase):
    """Regression tests for the complete four-query retrieval workflow."""

    @classmethod
    def setUpClass(cls):
        cls.spark = (
            SparkSession.builder
            .appName("EndToEndRetrievalTests")
            .master("local[2]")
            .getOrCreate()
        )
        cls.spark.sparkContext.setLogLevel("ERROR")
        cls.index = load_index()
        cls.document_vectors = build_normalized_document_vectors(
            cls.spark, cls.index
        )
        cls.document_checks = validate_normalized_document_vectors(
            cls.document_vectors
        )
        cls.results = {
            query: run_query_pipeline(
                cls.spark, cls.index, cls.document_vectors, query
            )
            for query in DEFAULT_QUERIES
        }

    @classmethod
    def tearDownClass(cls):
        cls.spark.stop()

    def test_normalized_document_vectors_match_reference(self):
        self.assertTrue(self.document_checks["all_passed"])

    def test_every_query_matches_all_reference_outputs(self):
        for query, result in self.results.items():
            with self.subTest(query=query):
                self.assertTrue(result["checks"]["positional_index"])
                self.assertTrue(result["checks"]["phrase_search"])
                self.assertTrue(result["checks"]["boolean_phrase_operation"])
                self.assertTrue(result["checks"]["query_vector"])
                self.assertTrue(result["checks"]["similarity_and_ranking"])
                self.assertTrue(result["checks"]["all_passed"])

    def test_boolean_queries_rank_only_their_final_matches(self):
        expected_lengths = {
            "customer service": 10,
            "sales growth": 10,
            "customer service AND sales growth": 1,
            "customer service AND NOT sales growth": 3,
        }
        for query, result in self.results.items():
            with self.subTest(query=query):
                self.assertEqual(len(result["ranking"]), expected_lengths[query])
                self.assertEqual(
                    [rank for rank, _, _ in result["ranking"]],
                    list(range(1, expected_lengths[query] + 1)),
                )


if __name__ == "__main__":
    unittest.main(verbosity=2)
