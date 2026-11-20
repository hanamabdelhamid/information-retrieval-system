import math
import unittest

from pyspark.sql import SparkSession

from src.config import OUTPUT_DIR
from src.indexing.index_storage import load_index
from src.retrieval.query_vector import (
    build_query_vector,
    compute_idf_df,
    format_query_vector,
    normalize_query_vector,
    query_vector_length,
    vector_to_dict,
)
from src.utils.output_formatter import save_text


class TestQueryVector(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.spark = (
            SparkSession.builder
            .appName("QueryVectorTests")
            .master("local[*]")
            .getOrCreate()
        )
        cls.spark.sparkContext.setLogLevel("ERROR")
        cls.index = load_index()

    @classmethod
    def tearDownClass(cls):
        cls.spark.stop()

    def _vector(self, query):
        return normalize_query_vector(
            build_query_vector(self.spark, self.index, query)
        )

    def test_idf_matches_df_idf_csv(self):
        idf = {
            r["term"]: r["idf"]
            for r in compute_idf_df(self.spark, self.index).collect()
        }
        self.assertAlmostEqual(idf["customer"], 0.1549, places=4)
        self.assertAlmostEqual(idf["design"], 1.0, places=6)

    def test_query_vector_weights(self):
        rows = self._vector("customer service").collect()
        self.assertEqual([r["term"] for r in rows], ["customer", "service"])
        self.assertAlmostEqual(rows[0]["tfidf"], math.log10(10 / 7), places=6)
        self.assertAlmostEqual(rows[1]["tfidf"], math.log10(10 / 4), places=6)

    def test_repeated_term_uses_weighted_tf(self):
        row = self._vector("customer customer").first()
        expected = (1 + math.log10(2)) * math.log10(10 / 7)
        self.assertAlmostEqual(row["tfidf"], expected, places=6)

    def test_unknown_terms_ignored(self):
        rows = self._vector("customer zzz").collect()
        self.assertEqual([r["term"] for r in rows], ["customer"])

    def test_all_unknown_terms_gives_empty_vector(self):
        vector = self._vector("zzz")
        self.assertEqual(vector.count(), 0)
        self.assertEqual(query_vector_length(vector), 0.0)

    def test_empty_query(self):
        with self.assertRaises(ValueError):
            build_query_vector(self.spark, self.index, "   ")

    def test_normalized_vector_has_unit_length(self):
        vector = self._vector("sales growth customer")
        self.assertAlmostEqual(
            query_vector_length(vector, "normalized_tfidf"), 1.0, places=6
        )

    def test_normalized_values(self):
        # Same terms/weights as document d1, whose normalized
        # weight is 0.3627 (customer) in normalized_tfidf.csv.
        weights = vector_to_dict(self._vector("customer service"))
        self.assertAlmostEqual(weights["customer"], 0.3627, places=4)
        self.assertAlmostEqual(weights["service"], 0.9319, places=4)

    def test_export_query_vector_file(self):
        path = OUTPUT_DIR / "queries" / "query_vector.txt"
        blocks = [
            format_query_vector(q, self._vector(q))
            for q in ("customer service", "sales growth")
        ]
        save_text("\n\n".join(blocks), path)
        self.assertGreater(path.stat().st_size, 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
