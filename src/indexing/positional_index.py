import os
import sys
from pyspark.sql import SparkSession
from src.indexing.document_loader import load_documents

# Make Spark workers use the same Python as this script (avoids Windows errors)
os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable


def build_positional_index(docs, spark=None):
    """
    Builds a positional index from a dictionary of documents using PySpark.
    Args:
        docs (dict): Dictionary mapping doc_ids to tokens/words.
        spark (SparkSession, optional): Existing Spark session. If None, a local session is created and managed.
    Returns:
        dict: Nested dictionary mapping terms to documents and their positions.
    """
    # Track ownership so we don't accidentally stop a shared session passed by another component
    created_session = False
    if spark is None:
        spark = SparkSession.builder.master("local[*]").appName("PositionalIndex").getOrCreate()
        created_session = True

    try:
        sc = spark.sparkContext  # entry point for working with RDDs
        
        result = (
            sc.parallelize(list(docs.items()))
            # (doc_id, tokens) -> ((term, doc_id), position), positions start at 1
            .flatMap(lambda kv: [((term, kv[0]), pos)
                                 for pos, term in enumerate(kv[1], start=1)]) # changes structure to make word key
            .groupByKey()                                                # all positions of a term in a doc
            .map(lambda x: (x[0][0], (x[0][1], sorted(x[1]))))           # (term, (doc_id, positions))
            .groupByKey()                                                # all docs of a term
            .map(lambda x: (x[0], sorted(x[1], key=lambda d: int(d[0][1:]))))
            .sortByKey()                                                 # terms alphabetical
            .collect()
        )
        
        return {term: {doc: pos for doc, pos in postings} for term, postings in result}
        
    finally:
        # Only stop the session if this function originally created it
        if created_session:
            spark.stop()


if __name__ == "__main__":
    index = build_positional_index(load_documents())
    print("Distinct terms:", len(index))
    print("customer:", index["customer"])
    print("sales:", index["sales"])