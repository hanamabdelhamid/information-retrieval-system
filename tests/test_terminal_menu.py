import unittest

from src.interface.terminal_menu import parse_query


class TestTerminalQueryParser(unittest.TestCase):

    def test_phrase_query_with_quotes(self):
        query = parse_query('"Customer Service"')
        self.assertEqual(query.query_type, "PHRASE")
        self.assertEqual(query.display_query, "customer service")
        self.assertEqual(query.terms, ("customer", "service"))

    def test_unquoted_phrase_query(self):
        query = parse_query("sales growth")
        self.assertEqual(query.query_type, "PHRASE")
        self.assertEqual(query.vector_query, "sales growth")

    def test_and_query(self):
        query = parse_query("Customer AND Service")
        self.assertEqual(query.query_type, "AND")
        self.assertEqual(query.terms, ("customer", "service"))

    def test_and_not_query(self):
        query = parse_query("customer AND NOT sales")
        self.assertEqual(query.query_type, "AND NOT")
        self.assertEqual(query.terms, ("customer",))
        self.assertEqual(query.exclude_term, "sales")
        self.assertEqual(query.vector_query, "customer")

    def test_phrase_and_phrase_query(self):
        query = parse_query('"customer service" AND "sales growth"')
        self.assertEqual(query.query_type, "AND")
        self.assertEqual(query.operands, ("customer service", "sales growth"))

    def test_phrase_and_not_phrase_query(self):
        query = parse_query("customer service AND NOT sales growth")
        self.assertEqual(query.query_type, "AND NOT")
        self.assertEqual(query.operands, ("customer service",))
        self.assertEqual(query.exclude_term, "sales growth")

    def test_multiple_and_not_rejected(self):
        with self.assertRaises(ValueError):
            parse_query("a AND NOT b AND NOT c")

    def test_empty_query(self):
        with self.assertRaises(ValueError):
            parse_query("   ")


if __name__ == "__main__":
    unittest.main(verbosity=2)
