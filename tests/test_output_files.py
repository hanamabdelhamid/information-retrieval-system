"""What the program prints, and what it writes to files."""

import contextlib
import csv
import io
import re
import tempfile
import unittest
from pathlib import Path

from src.config import DATA_ROOT
from src.main import run
from src.utils.output_formatter import format_index, format_number
from tests.test_dataset_flexibility import fake_spark_builder

QUERIES = ["customer service", "customer service AND NOT sales growth"]
NUMBER = re.compile(r"^(0|\d+\.\d{4})$")


def read_csv(path):
    with Path(path).open(newline="", encoding="utf-8") as file:
        return list(csv.reader(file))


class TestOutputs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.out = Path(cls._tmp.name)
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            cls.engine = run(DATA_ROOT / "business", QUERIES,
                             output_dir=cls.out, builder=fake_spark_builder)
        cls.printed = buffer.getvalue()

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def table(self, name):
        rows = read_csv(self.out / "tables" / f"{name}.csv")
        return rows[0], {row[0]: row[1:] for row in rows[1:]}

    def test_terminal_shows_only_the_positional_index(self):
        self.assertEqual(self.printed, format_index(self.engine.index) + "\n")

    def test_files_written(self):
        tables = sorted(p.name for p in (self.out / "tables").iterdir())
        self.assertEqual(tables, [
            "df_idf.csv", "document_lengths.csv", "normalized_tfidf.csv",
            "raw_tf.csv", "tfidf.csv", "weighted_tf.csv",
        ])
        queries = sorted(p.name for p in (self.out / "queries").iterdir())
        self.assertEqual(queries, [
            "customer_service.txt", "customer_service_and_not_sales_growth.txt",
        ])
        self.assertFalse((self.out / "report.txt").exists())

    def test_every_matrix_cell_has_four_decimals_or_is_a_bare_zero(self):
        for name in ("raw_tf", "weighted_tf", "tfidf", "normalized_tfidf"):
            header, rows = self.table(name)
            self.assertEqual(header[0], "term")
            for term, cells in rows.items():
                self.assertEqual(len(cells), 10)
                for cell in cells:
                    with self.subTest(table=name, term=term, cell=cell):
                        self.assertRegex(cell, NUMBER)

    def test_zero_has_no_decimals_and_values_have_four(self):
        self.assertEqual(format_number(0), "0")
        self.assertEqual(format_number(0.0), "0")
        self.assertEqual(format_number(1), "1.0000")
        self.assertEqual(format_number(0.30102999), "0.3010")
        _, tfidf = self.table("tfidf")
        self.assertEqual(tfidf["customer"][:4], ["0.1549", "0.2015", "0", "0.1549"])

    def test_values_match_the_pdf_reference(self):
        _, raw = self.table("raw_tf")
        self.assertEqual(raw["customer"], ["1.0000", "2.0000", "0", "1.0000", "2.0000",
                                           "0", "1.0000", "0", "1.0000", "2.0000"])
        _, weighted = self.table("weighted_tf")
        self.assertEqual(weighted["customer"][1], "1.3010")
        _, normalized = self.table("normalized_tfidf")
        self.assertEqual(normalized["service"][0], "0.9319")

        header, df_idf = self.table("df_idf")
        self.assertEqual(header, ["term", "df", "idf"])
        self.assertEqual(df_idf["customer"], ["7", "0.1549"])
        self.assertEqual(df_idf["design"], ["1", "1.0000"])

        header, lengths = self.table("document_lengths")
        self.assertEqual(header, ["doc_id", "vector_length"])
        self.assertEqual(lengths["d1"], ["0.4270"])
        self.assertEqual(lengths["d10"], ["1.5444"])

    def test_query_text_file_follows_the_reference_layout(self):
        text = (self.out / "queries" / "customer_service_and_not_sales_growth.txt").read_text()
        self.assertIn("Ranking (highest similarity first): d1 > d2 > d10", text)


if __name__ == "__main__":
    unittest.main()
