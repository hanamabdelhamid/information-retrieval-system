"""Part B must work for any dataset: any file names, any number of documents."""

import math
import tempfile
import unittest
from pathlib import Path

from src.corpus import discover_documents, natural_key, sort_doc_ids
from src.retrieval.query_parser import AND, AND_NOT, PHRASE, parse_query
from src.retrieval.search import SearchEngine
from tests.pdf_reference import build_index

TRAVEL = {
    "paris": "city of light museums and cafes",
    "tokyo": "city of neon museums and temples",
    "alps": "mountain trails and quiet villages",
    "readme_notes": "city of light",
}


class TestDiscovery(unittest.TestCase):
    def test_natural_order_and_arbitrary_names(self):
        self.assertEqual(
            sort_doc_ids(["d10", "d2", "d1", "notes", "a3", "a12"]),
            ["a3", "a12", "d1", "d2", "d10", "notes"],
        )
        self.assertLess(natural_key("d2"), natural_key("d10"))

    def test_discover_uses_file_stems(self):
        with tempfile.TemporaryDirectory() as folder:
            for name in ("zeta.txt", "alpha.txt", "ignore.csv"):
                (Path(folder) / name).write_text("some words")
            self.assertEqual(list(discover_documents(folder)), ["alpha", "zeta"])

    def test_missing_or_empty_folder_is_an_error(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(ValueError):
                discover_documents(folder)
        with self.assertRaises(FileNotFoundError):
            discover_documents("/no/such/folder")


class TestNewDomainDataset(unittest.TestCase):
    def setUp(self):
        self.engine = SearchEngine(build_index(TRAVEL))     # 4 docs, not 10

    def test_n_comes_from_the_collection(self):
        stats = self.engine.stats
        self.assertEqual(stats.num_docs, 4)
        self.assertAlmostEqual(stats.idf["light"], math.log10(4 / 2))
        self.assertAlmostEqual(stats.idf["mountain"], math.log10(4 / 1))

    def test_phrase_and_boolean_queries(self):
        phrase = self.engine.search("city of light")
        self.assertEqual(phrase.matching_docs, ["paris", "readme_notes"])
        self.assertEqual(phrase.phrase_matches["city of light"]["paris"], [1])

        both = self.engine.search('"city of" AND "museums and"')
        self.assertEqual(both.matching_docs, ["paris", "tokyo"])

        only_paris = self.engine.search("museums and AND NOT temples")
        self.assertEqual(only_paris.matching_docs, ["paris"])

    def test_normalized_document_vectors_have_unit_length(self):
        for doc_id in self.engine.stats.doc_ids:
            total = sum(r.get(doc_id, 0) ** 2 for r in self.engine.stats.normalized.values())
            self.assertAlmostEqual(total, 1.0)

    def test_empty_document_still_counts_towards_n(self):
        engine = SearchEngine(build_index({"a": "red fish", "b": "blue fish"}),
                              doc_ids=["a", "b", "empty"])
        self.assertEqual(engine.stats.num_docs, 3)
        self.assertEqual(engine.stats.doc_lengths["empty"], 0.0)

    def test_unknown_words_give_no_results_instead_of_crashing(self):
        result = self.engine.search("quantum banana")
        self.assertEqual(result.matching_docs, [])
        self.assertEqual(result.ranking, [])


class TestQueryParser(unittest.TestCase):
    def test_forms(self):
        self.assertEqual(parse_query('"Sales Growth"').operands, ("sales growth",))
        self.assertEqual(parse_query("sales growth").query_type, PHRASE)
        parsed = parse_query('"a b" AND "c d"')
        self.assertEqual((parsed.query_type, parsed.operands), (AND, ("a b", "c d")))
        parsed = parse_query("a b and not c d")
        self.assertEqual((parsed.query_type, parsed.operands), (AND_NOT, ("a b", "c d")))

    def test_vector_text(self):
        self.assertEqual(parse_query("a b AND c d").vector_text, "a b c d")
        self.assertEqual(parse_query("a b AND NOT c d").vector_text, "a b")

    def test_invalid_queries(self):
        for bad in ("", "   ", "a AND NOT b AND NOT c", "a b AND a b"):
            with self.subTest(query=bad), self.assertRaises(ValueError):
                parse_query(bad)


if __name__ == "__main__":
    unittest.main()
