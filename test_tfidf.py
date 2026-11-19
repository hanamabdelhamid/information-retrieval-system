
"""Tests and CSV export for TF-IDF calculations."""

import unittest
import math

from pyspark.sql import SparkSession, functions as F

from src.config import OUTPUT_DIR
from src.indexing.index_storage import load_index
from src.utils.csv_export import save_single_csv

from src.weighting.term_frequency import (
    calculate_tf,
    calculate_weighted_tf,
)

from src.weighting.document_frequency import (
    calculate_df,
    calculate_idf,
)

from src.weighting.tfidf import (
    calculate_tfidf,
    create_tfidf_matrix,
    format_tfidf_matrix,
)


class TestTFIDF(unittest.TestCase):

    @classmethod
    def setUpClass(cls):

        cls.spark = (
            SparkSession.builder
            .appName("Member4_TFIDF_Test")
            .master("local[*]")
            .getOrCreate()
        )

        cls.spark.sparkContext.setLogLevel("ERROR")

        # Load the existing positional index.
        index = load_index()

        # Get TF and Weighted TF from Member 2.
        tf_df = calculate_tf(cls.spark, index)
        weighted_tf_df = calculate_weighted_tf(tf_df)

        # Calculate DF and IDF.
        df_df = calculate_df(tf_df)
        idf_df = calculate_idf(df_df)

        # Calculate TF-IDF.
        cls.tfidf_df = calculate_tfidf(
            weighted_tf_df,
            idf_df
        )

        cls.tfidf_matrix = create_tfidf_matrix(
            cls.tfidf_df
        )

    @classmethod
    def tearDownClass(cls):
        cls.spark.stop()

    def test_tfidf_customer_d2(self):

        actual = (
            self.tfidf_df
            .filter(
                (F.col("term") == "customer") &
                (F.col("doc_id") == "d2")
            )
            .first()["tfidf"]
        )

        expected = (
            (1 + math.log10(2)) *
            math.log10(10 / 7)
        )

        self.assertAlmostEqual(
            actual,
            expected,
            places=6
        )

    def test_tfidf_matrix_dimensions(self):

        self.assertEqual(
            self.tfidf_matrix.count(),
            25
        )

        self.assertEqual(
            len(self.tfidf_matrix.columns),
            11
        )

    def test_tfidf_values_are_non_negative(self):

        negative_values = (
            self.tfidf_df
            .filter(F.col("tfidf") < 0)
            .count()
        )

        self.assertEqual(negative_values, 0)

    def test_export_tfidf_csv(self):

        formatted_matrix = format_tfidf_matrix(
            self.tfidf_matrix
        )

        output_path = (
            OUTPUT_DIR / "weighting" / "tfidf.csv"
        )

        save_single_csv(
            formatted_matrix,
            output_path
        )

        self.assertTrue(output_path.exists())

        self.assertGreater(
            output_path.stat().st_size,
            0
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
