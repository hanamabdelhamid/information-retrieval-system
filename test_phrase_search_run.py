
from pyspark.sql import SparkSession

from src.indexing.index_storage2 import load_index
from src.indexing.phrase_search import display_phrase_results, phrase_search


def main():

    spark = (
        SparkSession.builder
        .appName("BusinessPhraseSearch")
        .master("local[*]")
        .getOrCreate()
    )

    spark.sparkContext.setLogLevel("ERROR")

    try:

        # Load the existing JSON index
        index = load_index()

        print(
            f"\nLoaded {len(index)} unique terms."
        )

        # Assigned phrase queries
        queries = [
            "customer service",
            "sales growth"
        ]

        for phrase in queries:

            results = phrase_search(
                spark,
                index,
                phrase
            )

            display_phrase_results(
                phrase,
                results
            )

    finally:

        spark.stop()


if __name__ == "__main__":
    main()
