import unittest

from pyspark.sql import SparkSession

from src.retrieval.ranking import rank_documents


class TestDocumentRanking(unittest.TestCase):
    """Tests for descending-score ranking and deterministic exact ties."""

    @classmethod
    def setUpClass(cls):
        cls.spark = (
            SparkSession.builder
            .appName("DocumentRankingTests")
            .master("local[2]")
            .config("spark.ui.enabled", "false")
            .getOrCreate()
        )
        cls.spark.sparkContext.setLogLevel("ERROR")

    @classmethod
    def tearDownClass(cls):
        cls.spark.stop()

    def test_scores_descend_and_exact_ties_use_numeric_document_id(self):
        scores = self.spark.createDataFrame([
            ("d10", 0.5),
            ("d2", 0.5),
            ("d9", 0.5),
            ("d1", 0.9),
            ("d3", 0.0),
        ], ["doc_id", "similarity_score"])

        ranked = rank_documents(scores).collect()

        self.assertEqual(
            [(row["rank"], row["doc_id"]) for row in ranked],
            [(1, "d1"), (2, "d2"), (3, "d9"), (4, "d10"), (5, "d3")],
        )
        self.assertEqual(
            [row["similarity_score"] for row in ranked],
            [0.9, 0.5, 0.5, 0.5, 0.0],
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
