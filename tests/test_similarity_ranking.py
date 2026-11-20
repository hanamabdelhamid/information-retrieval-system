import unittest

from pyspark.sql import SparkSession

from src.indexing.index_storage import load_index
from src.main import build_normalized_document_vectors
from src.retrieval.query_vector import build_query_vector, normalize_query_vector
from src.retrieval.ranking import format_ranked_results, rank_documents
from src.retrieval.similarity import calculate_cosine_similarity


class TestSimilarityRanking(unittest.TestCase):

    VECTOR_QUERIES = ("customer service", "sales growth")

    @classmethod
    def setUpClass(cls):
        cls.spark = (
            SparkSession.builder
            .appName("SimilarityRankingTests")
            .master("local[2]")
            .config("spark.ui.enabled", "false")
            .config("spark.sql.shuffle.partitions", "2")
            .getOrCreate()
        )
        cls.spark.sparkContext.setLogLevel("ERROR")
        cls.index = load_index()
        cls.document_vectors = build_normalized_document_vectors(
            cls.spark, cls.index
        )

    @classmethod
    def tearDownClass(cls):
        cls.spark.stop()

    def _ranked_results(self, query):
        query_vector = normalize_query_vector(
            build_query_vector(self.spark, self.index, query)
        )
        scores = calculate_cosine_similarity(
            self.spark, self.document_vectors, query_vector
        )
        return rank_documents(scores)

    def test_plain_phrase_queries_have_full_rankings(self):
        for query in self.VECTOR_QUERIES:
            rows = self._ranked_results(query).collect()
            self.assertEqual(len(rows), 10)
            self.assertEqual([row["rank"] for row in rows], list(range(1, 11)))

    def test_expected_top_documents(self):
        expected_top_documents = {
            "customer service": "d1",
            "sales growth": "d5",
        }

        for query, expected_doc_id in expected_top_documents.items():
            first_result = self._ranked_results(query).first()
            self.assertEqual(first_result["doc_id"], expected_doc_id)
            self.assertGreater(first_result["similarity_score"], 0)

    def test_exact_match_has_similarity_one(self):
        first_result = self._ranked_results("customer service").first()
        self.assertAlmostEqual(first_result["similarity_score"], 1.0, places=6)

    def test_unknown_query_scores_zero_for_every_document(self):
        rows = self._ranked_results("unknownterm").collect()
        self.assertTrue(all(row["similarity_score"] == 0.0 for row in rows))
        self.assertEqual([row["doc_id"] for row in rows], [f"d{i}" for i in range(1, 11)])

    def test_formatted_ranking_shows_score_and_rank(self):
        output = format_ranked_results(
            "customer service", self._ranked_results("customer service")
        )
        self.assertIn("Cosine similarity", output)
        self.assertIn("d1", output)
        self.assertIn("1.000000", output)


if __name__ == "__main__":
    unittest.main(verbosity=2)
