
import unittest

from pyspark.sql import SparkSession

from src.indexing.index_storage2 import load_index
from src.indexing.phrase_search import phrase_search


class TestPhraseSearch(unittest.TestCase):

    @classmethod
    def setUpClass(cls):

        cls.spark = (
            SparkSession.builder
            .appName("BusinessPhraseSearchTests")
            .master("local[*]")
            .getOrCreate()
        )

        cls.spark.sparkContext.setLogLevel("ERROR")

        # Load the actual positional index
        cls.index = load_index()

    @classmethod
    def tearDownClass(cls):

        cls.spark.stop()

    def test_customer_service(self):

        result = phrase_search(
            self.spark,
            self.index,
            "customer service"
        )

        expected = {
            "d1": [1],
            "d2": [1],
            "d5": [1, 6],
            "d10": [1]
        }

        self.assertEqual(result, expected)

    def test_sales_growth(self):

        result = phrase_search(
            self.spark,
            self.index,
            "sales growth"
        )

        expected = {
            "d3": [1],
            "d5": [4],
            "d7": [4],
            "d8": [1]
        }

        self.assertEqual(result, expected)

    def test_missing_phrase(self):

        result = phrase_search(
            self.spark,
            self.index,
            "unknown phrase"
        )

        self.assertEqual(result, {})

    def test_reversed_phrase(self):

        result = phrase_search(
            self.spark,
            self.index,
            "service customer"
        )

        self.assertEqual(result, {})

    def test_empty_phrase(self):

        with self.assertRaises(ValueError):

            phrase_search(
                self.spark,
                self.index,
                ""
            )


if __name__ == "__main__":
    unittest.main()
