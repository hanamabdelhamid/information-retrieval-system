import contextlib
import io
import tempfile
import unittest
from pathlib import Path

from src.corpus import list_datasets
from src.interface.terminal_menu import Session, run_terminal_interface
from tests.test_dataset_flexibility import fake_spark_builder


def make_data_root(root):
    datasets = {
        "pets": {"a": "cats chase mice", "b": "dogs chase cats", "c": "birds eat seeds"},
        "food": {"x": "apple pie recipe", "y": "apple juice"},
    }
    root.mkdir(parents=True, exist_ok=True)
    for name, docs in datasets.items():
        folder = root / name
        folder.mkdir()
        for doc_id, text in docs.items():
            (folder / f"{doc_id}.txt").write_text(text)
    (root / "empty").mkdir()
    (root / "notes").mkdir()
    (root / "notes" / "readme.csv").write_text("not a document")
    return root


class MenuCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        base = Path(self._tmp.name)
        self.data_root = make_data_root(base / "data")
        self.output_root = base / "out"

    def tearDown(self):
        self._tmp.cleanup()

    def session(self):
        return Session(self.data_root, self.output_root, fake_spark_builder)

    def drive(self, script, data_dir=None):
        steps = iter(script)

        def input_fn(prompt):
            for step in steps:
                if callable(step):
                    step()
                    continue
                return step
            raise EOFError

        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            run_terminal_interface(
                data_dir, self.data_root, self.output_root,
                fake_spark_builder, input_fn,
            )
        return buffer.getvalue()


class TestDatasetDiscovery(MenuCase):
    def test_only_folders_with_txt_files_are_datasets(self):
        self.assertEqual(list_datasets(self.data_root), ["food", "pets"])
        self.assertEqual(list_datasets(self.data_root / "missing"), [])

    def test_resolve_by_name_or_path(self):
        session = self.session()
        self.assertEqual(session.resolve("pets"), self.data_root / "pets")
        self.assertEqual(session.resolve(str(self.data_root / "food")), self.data_root / "food")
        for bad in ("empty", "notes", "nothing"):
            with self.subTest(name=bad), self.assertRaises(ValueError):
                session.resolve(bad)


class TestSession(MenuCase):
    def test_detects_changed_and_added_documents(self):
        session = self.session()
        session.load(self.data_root / "pets")
        self.assertFalse(session.refresh_if_changed())

        (self.data_root / "pets" / "b.txt").write_text("dogs chase birds")
        self.assertTrue(session.refresh_if_changed())
        self.assertEqual(session.engine.search("chase cats").matching_docs, [])

        (self.data_root / "pets" / "d.txt").write_text("cats chase cats")
        self.assertTrue(session.refresh_if_changed())
        self.assertEqual(session.engine.stats.num_docs, 4)
        self.assertEqual(session.engine.search("chase cats").matching_docs, ["d"])
        self.assertFalse(session.refresh_if_changed())

    def test_documents_table_counts_tokens(self):
        session = self.session()
        session.load(self.data_root / "food")
        self.assertEqual(session.documents_table().splitlines()[1:], [
            "x                   3", "y                   2",
        ])


class TestInteractiveLoop(MenuCase):
    def test_choose_dataset_then_query(self):
        output = self.drive(["nonsense", "2", "chase cats", "exit"])
        self.assertIn("Available datasets:", output)
        self.assertIn("Input error", output)
        self.assertIn("Dataset 'pets': 3 documents", output)
        self.assertIn("Ranking (highest similarity first): b", output)

    def test_switch_dataset_without_restarting(self):
        output = self.drive([":datasets", ":use food", "apple pie", ":docs", "exit"],
                            data_dir=self.data_root / "pets")
        self.assertIn("1. food", output)
        self.assertIn("2. pets   <- current", output)
        self.assertIn("Dataset 'food': 2 documents", output)
        self.assertIn("Ranking (highest similarity first): x", output)

    def test_edit_a_document_while_the_menu_is_open(self):
        def edit():
            (self.data_root / "pets" / "d.txt").write_text("cats chase cats")

        output = self.drive(["chase cats", edit, "chase cats", "exit"],
                            data_dir=self.data_root / "pets")
        self.assertEqual(output.count("Documents changed: index rebuilt."), 1)
        self.assertIn("Dataset 'pets': 4 documents", output)
        self.assertIn("d                   ", output)

    def test_errors_do_not_end_the_session(self):
        output = self.drive([":use nothing", ":bogus", ":use", "chase cats", "exit"],
                            data_dir=self.data_root / "pets")
        self.assertEqual(output.count("Input error"), 3)
        self.assertIn("Ranking (highest similarity first): b", output)

    def test_end_of_input_closes_cleanly(self):
        output = self.drive([], data_dir=self.data_root / "pets")
        self.assertIn("Closing the interface.", output)


if __name__ == "__main__":
    unittest.main()
