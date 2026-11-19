
"""Tests and CSV export for vector lengths and normalization."""

import unittest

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

from src.weighting.tfidf import calculate_tfidf

from src.weighting.normalization import (
    calculate_document_vector_lengths,
    normalize_tfidf,
    create_normalized_tfidf_matrix,
    format_normalized_tfidf_matrix,
    format_document_lengths,
)


class TestNormalization(unittest.TestCase):

    @classmethod
    def setUpClass(cls):

        cls.spark = (
            SparkSession.builder
            .appName("Member4_Normalization_Test")
            .master("local[*]")
            .getOrCreate()
        )

        cls.spark.sparkContext.setLogLevel("ERROR")

        # Load the positional index.
        index = load_index()

        # Calculate TF and Weighted TF.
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

        # Calculate document vector lengths.
        cls.lengths_df = calculate_document_vector_lengths(
            cls.tfidf_df
        )

        # Normalize TF-IDF.
        cls.normalized_df = normalize_tfidf(
            cls.tfidf_df,
            cls.lengths_df
        )

        # Create normalized matrix.
        cls.normalized_matrix = create_normalized_tfidf_matrix(
            cls.normalized_df
        )

    @classmethod
    def tearDownClass(cls):
        cls.spark.stop()

    def test_document_lengths_count(self):

        self.assertEqual(
            self.lengths_df.count(),
            10
        )

    def test_document_lengths_are_non_negative(self):

        negative_lengths = (
            self.lengths_df
            .filter(F.col("document_length") < 0)
            .count()
        )

        self.assertEqual(negative_lengths, 0)

    def test_normalized_vectors_have_unit_length(self):

        vector_norms = (
            self.normalized_df
            .groupBy("doc_id")
            .agg(
                F.sqrt(
                    F.sum(
                        F.pow(
                            F.col("normalized_tfidf"),
                            2
                        )
                    )
                ).alias("vector_length")
            )
            .collect()
        )

        for row in vector_norms:

            if row["vector_length"] > 0:
                self.assertAlmostEqual(
                    row["vector_length"],
                    1.0,
                    places=6
                )
            else:
                self.assertEqual(
                    row["vector_length"],
                    0.0
                )

    def test_normalized_matrix_dimensions(self):

        self.assertEqual(
            self.normalized_matrix.count(),
            25
        )

        self.assertEqual(
            len(self.normalized_matrix.columns),
            11
        )

    def test_export_document_lengths_csv(self):

        formatted_lengths = format_document_lengths(
            self.lengths_df
        )

        output_path = (
            OUTPUT_DIR / "weighting" / "document_lengths.csv"
        )

        save_single_csv(
            formatted_lengths,
            output_path
        )

        self.assertTrue(output_path.exists())

        self.assertGreater(
            output_path.stat().st_size,
            0
        )

    def test_export_normalized_tfidf_csv(self):

        formatted_matrix = format_normalized_tfidf_matrix(
            self.normalized_matrix
        )

        output_path = (
            OUTPUT_DIR / "weighting" / "normalized_tfidf.csv"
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
