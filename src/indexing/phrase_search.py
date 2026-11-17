
from pyspark.sql import functions as F
from pyspark.sql.types import IntegerType, StringType, StructField, StructType


def index_to_dataframe(spark, index):
    """
    Convert the positional index dictionary
    into a Spark DataFrame.

    Columns:
        term
        doc_id
        position
    """

    rows = []

    for term, documents in index.items():

        for doc_id, positions in documents.items():

            for position in positions:

                rows.append(
                    (term, doc_id, int(position))
                )

    schema = StructType([
        StructField("term", StringType(), False),
        StructField("doc_id", StringType(), False),
        StructField("position", IntegerType(), False)
    ])

    return spark.createDataFrame(rows, schema)


def phrase_search(spark, index, phrase):
    """
    Search for an exact phrase using
    Spark DataFrame joins.

    Returns:
        {
            doc_id: [starting_positions]
        }
    """

    if not isinstance(phrase, str) or not phrase.strip():
        raise ValueError(
            "Phrase query cannot be empty."
        )

    terms = phrase.lower().split()

    if any(term not in index for term in terms):
        return {}

    # Convert the index into a Spark DataFrame
    index_df = index_to_dataframe(spark, index)

    # Get positions of the first term
    matches = (
        index_df
        .filter(F.col("term") == terms[0])
        .select(
            "doc_id",
            F.col("position").alias("start")
        )
    )

    # Join each following term using consecutive positions
    for offset, term in enumerate(terms[1:], start=1):

        next_term = (
            index_df
            .filter(F.col("term") == term)
            .select(
                "doc_id",
                F.col("position").alias("next_position")
            )
        )

        left = matches.alias("left")
        right = next_term.alias("right")

        matches = (
            left.join(
                right,
                (
                    F.col("left.doc_id")
                    == F.col("right.doc_id")
                )
                &
                (
                    F.col("right.next_position")
                    == F.col("left.start") + offset
                ),
                "inner"
            )
            .select(
                F.col("left.doc_id").alias("doc_id"),
                F.col("left.start").alias("start")
            )
        )

    # Collect all matching starting positions
    results_df = (
        matches
        .groupBy("doc_id")
        .agg(
            F.sort_array(
                F.collect_set("start")
            ).alias("starting_positions")
        )
        .orderBy("doc_id")
    )

    # Convert the final Spark result into a dictionary
    results = {
        row["doc_id"]: [
            int(position)
            for position in row["starting_positions"]
        ]
        for row in results_df.collect()
    }

    # Ensure natural numeric document ordering
    return dict(
        sorted(
            results.items(),
            key=lambda item: (
                int(item[0][1:])
                if item[0][1:].isdigit()
                else float("inf"),
                item[0]
            )
        )
    )


def display_phrase_results(phrase, results):
    """
    Display phrase search results.
    """

    print("\n" + "=" * 60)
    print(f'Phrase Query: "{phrase}"')
    print("=" * 60)

    if not results:
        print("No matching documents found.")
        return

    print(
        f"{'Document':<15}"
        f"{'Starting Positions':<25}"
        f"{'Phrase Ranges'}"
    )

    for doc_id, starts in results.items():

        phrase_length = len(phrase.lower().split())

        ranges = ", ".join(
            f"{start}-{start + phrase_length - 1}"
            for start in starts
        )

        print(
            f"{doc_id:<15}"
            f"{starts!s:<25}"
            f"{ranges}"
        )

    print("-" * 60)
    print(f"Total matching documents: {len(results)}")
    print("=" * 60)
