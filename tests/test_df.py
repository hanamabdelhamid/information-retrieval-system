from pyspark.sql import SparkSession, functions as F

from src.config import OUTPUT_DIR
from src.indexing.index_storage import load_index

from src.weighting.term_frequency import calculate_tf

from src.weighting.document_frequency import (
    calculate_df,
    calculate_idf,
    format_df_idf_for_display
)

from src.utils.csv_export import save_single_csv


def main():

    spark = (
        SparkSession.builder
        .appName("DF_IDF_Test")
        .master("local[*]")
        .getOrCreate()
    )

    try:
        # Load the positional index.
        index = load_index()

        # TF is needed as input for DF calculation.
        tf_df = calculate_tf(spark, index)

        # Calculate DF.
        df_df = calculate_df(tf_df)

        # Calculate IDF.
        idf_df = calculate_idf(df_df)

        # Format the final table for the TA.
        df_idf_output = format_df_idf_for_display(
            idf_df,num_docs=10
        )

        # Export the CSV file.
        save_single_csv(
            df_idf_output,
            OUTPUT_DIR / "weighting" / "df_idf.csv"
        )

        # Verify important values.
        customer_df = (
            df_df
            .filter(F.col("term") == "customer")
            .first()["df"]
        )

        customer_idf = (
            idf_df
            .filter(F.col("term") == "customer")
            .first()["idf"]
        )

        assert customer_df == 7
        assert round(customer_idf, 4) == 0.1549

        assert df_idf_output.count() == 25

        print("DF and IDF tests passed. CSV file generated.")

    finally:
        spark.stop()


if __name__ == "__main__":
    main()
