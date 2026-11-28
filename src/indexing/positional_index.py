import os
import sys
from pathlib import Path
from pathlib import Path

os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

from pyspark.sql import SparkSession

from src.corpus import natural_key

def extract_postings(file_record):
    file_path, text = file_record
    doc_id = Path(file_path).stem
    tokens = text.lower().split()

    return [
        ((term, doc_id), position)
        for position, term in enumerate(tokens, start=1)
    ]


def build_positional_index(data_dir):
    spark = (
        SparkSession.builder
        .appName("PositionalIndex")
        .master("local[*]")
        .getOrCreate()
    )

    try:
        sc = spark.sparkContext
        sc.setLogLevel("ERROR")

        files_rdd = sc.wholeTextFiles(
            str(Path(data_dir) / "*.txt")
        )

        postings = (
            files_rdd
            .flatMap(extract_postings)
            .groupByKey()
            .map(
                lambda item: (
                    item[0][0],
                    (item[0][1], sorted(item[1]))
                )
            )
            .groupByKey()
            .map(
                lambda item: (
                    item[0],
                    sorted(item[1], key=lambda doc: doc[0])
                )
            )
            .sortByKey()
            .collect()
        )

        if not postings:
            raise ValueError(
                "No terms were indexed. Check the dataset files."
            )

        return {
            term: {
                doc_id: positions
                for doc_id, positions in sorted(
                    documents, key=lambda doc: natural_key(doc[0])
                )
            }
            for term, documents in postings
        }

    finally:
        spark.stop()
