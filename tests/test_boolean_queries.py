import unittest

from pyspark.sql import SparkSession

from src.config import OUTPUT_DIR
from src.indexing.index_storage import load_index
from src.retrieval.boolean_queries import (
    boolean_and,
    boolean_and_not,
    boolean_phrase_and,
    boolean_phrase_and_not,
    format_boolean_result,
)
from src.utils.output_formatter import save_text


class TestBooleanQueries(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.spark = (
            SparkSession.builder
            .appName("BooleanQueriesTests")
            .master("local[2]")
            .config("spark.ui.enabled", "false")
            .config("spark.sql.shuffle.partitions", "2")
            .getOrCreate()
        )
        cls.spark.sparkContext.setLogLevel("ERROR")
        cls.index = load_index()

    @classmethod
    def tearDownClass(cls):
        cls.spark.stop()

    def test_and_two_terms(self):
        self.assertEqual(
            boolean_and(self.spark, self.index, ["customer", "service"]),
            ["d1", "d2", "d5", "d10"],
        )

    def test_and_accepts_string(self):
        self.assertEqual(
            boolean_and(self.spark, self.index, "sales growth"),
            ["d3", "d5", "d7", "d8"],
        )

    def test_and_is_case_insensitive(self):
        self.assertEqual(
            boolean_and(self.spark, self.index, ["Customer", "SERVICE"]),
            ["d1", "d2", "d5", "d10"],
        )

    def test_and_duplicate_terms(self):
        self.assertEqual(
            boolean_and(self.spark, self.index, ["service", "service"]),
            ["d1", "d2", "d5", "d10"],
        )

    def test_and_unknown_term(self):
        self.assertEqual(
            boolean_and(self.spark, self.index, ["customer", "zzz"]), []
        )

    def test_and_empty(self):
        with self.assertRaises(ValueError):
            boolean_and(self.spark, self.index, [])

    def test_and_not(self):
        self.assertEqual(
            boolean_and_not(self.spark, self.index, "customer", "sales"),
            ["d1", "d2", "d4", "d9", "d10"],
        )

    def test_and_not_unknown_excluded_term(self):
        self.assertEqual(
            boolean_and_not(self.spark, self.index, "service", "zzz"),
            ["d1", "d2", "d5", "d10"],
        )

    def test_and_not_unknown_included_term(self):
        self.assertEqual(
            boolean_and_not(self.spark, self.index, "zzz", "sales"), []
        )

    def test_phrase_and_intersects_exact_phrase_results(self):
        self.assertEqual(
            boolean_phrase_and(
                self.spark,
                self.index,
                ["customer service", "sales growth"],
            ),
            ["d5"],
        )

    def test_phrase_and_not_excludes_second_phrase_result_set(self):
        self.assertEqual(
            boolean_phrase_and_not(
                self.spark,
                self.index,
                "customer service",
                "sales growth",
            ),
            ["d1", "d2", "d10"],
        )

    def test_numeric_document_order(self):
        # d10 must come after d9, not after d1
        self.assertEqual(
            boolean_and(self.spark, self.index, ["customer"])[-1], "d10"
        )

    def test_export_output_files(self):
        and_path = OUTPUT_DIR / "queries" / "boolean_and.txt"
        and_not_path = OUTPUT_DIR / "queries" / "boolean_and_not.txt"

        save_text(
            format_boolean_result(
                "AND", "customer AND service",
                boolean_and(self.spark, self.index, ["customer", "service"]),
            ),
            and_path,
        )
        save_text(
            format_boolean_result(
                "AND NOT", "customer AND NOT sales",
                boolean_and_not(self.spark, self.index, "customer", "sales"),
            ),
            and_not_path,
        )

        self.assertGreater(and_path.stat().st_size, 0)
        self.assertGreater(and_not_path.stat().st_size, 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
