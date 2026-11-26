"""Dataset flexibility: new folders, new names, new sizes -- no Spark needed.

Part A (Spark) is replaced by ``fake_spark_builder``, which returns the same
structure Part A returns: {term: {doc_id: [positions]}}.
"""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from src.config import DATA_ROOT
from src.corpus import dataset_fingerprint, discover_documents, tokenize
from src.main import get_index, run
from src.retrieval.phrase_search import phrase_search
from tests.pdf_reference import DATASETS, build_index


def read_documents(data_dir):
    return {
        doc_id: tokenize(path.read_text(encoding="utf-8"))
        for doc_id, path in discover_documents(data_dir).items()
    }


def fake_spark_builder(data_dir):
    docs = read_documents(data_dir)
    return build_index({doc_id: " ".join(tokens) for doc_id, tokens in docs.items()})


def brute_force_phrase(docs, phrase):
    """Independent oracle: slide the phrase over every document's tokens."""

    words, found = phrase.split(), {}
    for doc_id, tokens in docs.items():
        starts = [
            i + 1 for i in range(len(tokens) - len(words) + 1)
            if tokens[i:i + len(words)] == words
        ]
        if starts:
            found[doc_id] = starts
    return found


class TestPhraseSearchOracle(unittest.TestCase):
    def check(self, docs):
        index = build_index({d: " ".join(t) for d, t in docs.items()})
        vocabulary = sorted(index)
        for first in vocabulary:
            for second in vocabulary:
                phrase = f"{first} {second}"
                with self.subTest(phrase=phrase):
                    self.assertEqual(
                        dict(phrase_search(index, phrase)),
                        brute_force_phrase(docs, phrase),
                    )

    def test_assigned_datasets(self):
        for name, data in DATASETS.items():
            with self.subTest(dataset=name):
                self.check({f"d{i}": t.split() for i, t in enumerate(data["texts"], 1)})

    def test_travel_demo_dataset(self):
        self.check(read_documents(DATA_ROOT / "travel"))


class TestTravelDemoDataset(unittest.TestCase):
    def test_is_a_genuinely_different_dataset(self):
        docs = read_documents(DATA_ROOT / "travel")
        self.assertEqual(len(docs), 7)
        self.assertFalse(any(d.startswith("d") and d[1:].isdigit() for d in docs))

    def test_every_listed_query_runs(self):
        queries = json.loads((DATA_ROOT / "travel" / "queries.json").read_text())
        with tempfile.TemporaryDirectory() as out, contextlib.redirect_stdout(io.StringIO()):
            engine = run(DATA_ROOT / "travel", queries, output_dir=out,
                         builder=fake_spark_builder)
            self.assertEqual(engine.stats.num_docs, 7)
            self.assertTrue((Path(out) / "tables" / "tfidf.csv").exists())
            self.assertEqual(
                engine.search("museum tours AND temple visits").matching_docs,
                ["city_pass"],
            )
            self.assertEqual(
                engine.search("temple visits AND NOT museum tours").matching_docs,
                ["kyoto_guide", "tokyo"],
            )


class TestIndexCaching(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        root = Path(self._tmp.name)
        self.data, self.out = root / "data", root / "out"
        self.data.mkdir()
        (self.data / "a.txt").write_text("red fish")
        (self.data / "b.txt").write_text("blue fish")
        self.builds = 0

    def tearDown(self):
        self._tmp.cleanup()

    def builder(self, data_dir):
        self.builds += 1
        return fake_spark_builder(data_dir)

    def test_default_always_rebuilds_with_spark(self):
        get_index(self.data, self.out, builder=self.builder)
        get_index(self.data, self.out, builder=self.builder)
        self.assertEqual(self.builds, 2)

    def test_cache_reused_only_when_documents_unchanged(self):
        get_index(self.data, self.out, use_cached=True, builder=self.builder)
        get_index(self.data, self.out, use_cached=True, builder=self.builder)
        self.assertEqual(self.builds, 1)

        (self.data / "a.txt").write_text("green fish")
        index = get_index(self.data, self.out, use_cached=True, builder=self.builder)
        self.assertEqual(self.builds, 2)
        self.assertIn("green", index)

    def test_added_document_changes_fingerprint(self):
        before = dataset_fingerprint(self.data)
        (self.data / "c.txt").write_text("yellow fish")
        self.assertNotEqual(before, dataset_fingerprint(self.data))

    def test_index_without_fingerprint_is_not_trusted(self):
        get_index(self.data, self.out, builder=self.builder)
        (self.out / "index" / "dataset_fingerprint.json").unlink()
        get_index(self.data, self.out, use_cached=True, builder=self.builder)
        self.assertEqual(self.builds, 2)


if __name__ == "__main__":
    unittest.main()
