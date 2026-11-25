from pyspark.sql import SparkSession, functions as F

from src.config import OUTPUT_DIR
from src.indexing.index_storage import load_index

from src.weighting.term_frequency import (
    calculate_tf,
    calculate_weighted_tf,
    create_term_document_matrix,
    format_matrix_for_display
)

from src.utils.csv_export import save_single_csv


def main():

    spark = (
        SparkSession.builder
        .appName("TF_Test")
        .master("local[*]")
        .getOrCreate()
    )

    try:
        # Load the positional index.
        index = load_index()

        # Calculate Raw TF.
        tf_df = calculate_tf(spark, index)

        # Calculate Weighted TF.
        weighted_tf_df = calculate_weighted_tf(tf_df)

        # Create the TA's required matrix formats.
        raw_tf_matrix = create_term_document_matrix(
            tf_df, "tf"
        )

        weighted_tf_matrix = create_term_document_matrix(
            weighted_tf_df, "weighted_tf"
        )

        # Format matrices for CSV presentation.
        raw_tf_output = format_matrix_for_display(
            raw_tf_matrix
        )

        weighted_tf_output = format_matrix_for_display(
            weighted_tf_matrix
        )

        # Export the two CSV files.
        save_single_csv(
            raw_tf_output,
            OUTPUT_DIR / "weighting" / "raw_tf.csv"
        )

        save_single_csv(
            weighted_tf_output,
            OUTPUT_DIR / "weighting" / "weighted_tf.csv"
        )

        # Verify important values.
        customer_tf = (
            tf_df
            .filter(
                (F.col("term") == "customer") &
                (F.col("doc_id") == "d2")
            )
            .first()["tf"]
        )

        assert customer_tf == 2

        assert raw_tf_matrix.count() == 25
        assert weighted_tf_matrix.count() == 25

        print("TF tests passed. CSV files generated.")

    finally:
        spark.stop()


if __name__ == "__main__":
    main()
