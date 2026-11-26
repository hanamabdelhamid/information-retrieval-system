"""Turn the text a user types into a structured query.

Supported forms (every operand is a phrase of one or more words):
    "customer service"                    exact phrase
    customer service                      exact phrase (quotes are optional)
    "customer service" AND "sales growth" both phrases
    customer service AND NOT sales growth first phrase, not the second
"""

import re
from dataclasses import dataclass

PHRASE, AND, AND_NOT = "PHRASE", "AND", "AND NOT"


@dataclass(frozen=True)
class ParsedQuery:
    query_type: str
    operands: tuple          # phrases, lowercase; for AND NOT: (include, exclude)

    @property
    def display(self):
        return f" {self.query_type} ".join(self.operands) \
            if self.query_type != PHRASE else self.operands[0]

    @property
    def vector_text(self):
        """Text whose terms form the query vector.

        AND uses the words of every phrase; AND NOT only scores on the phrase
        that is wanted, because the excluded phrase must not be in the result.
        """

        return " ".join(
            self.operands[:1] if self.query_type == AND_NOT else self.operands
        )


def _is_quoted(value):
    return (
        len(value) >= 2
        and value[0] in "\"'"
        and value[-1] == value[0]
        and value[0] not in value[1:-1]
    )


def _clean_operand(value, label):
    value = value.strip()
    if _is_quoted(value):
        value = value[1:-1]
    cleaned = " ".join(value.replace('"', " ").replace("'", " ").lower().split())
    if not cleaned:
        raise ValueError(f"{label} cannot be empty.")
    return cleaned


def parse_query(text):
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Enter a query, or type help for examples.")

    raw = text.strip()
    if _is_quoted(raw):
        return ParsedQuery(PHRASE, (_clean_operand(raw, "The phrase"),))

    and_not = re.split(r"\s+AND\s+NOT\s+", raw, flags=re.I)
    if len(and_not) > 2:
        raise ValueError("Use only one AND NOT operator in a query.")
    if len(and_not) == 2:
        return ParsedQuery(AND_NOT, (
            _clean_operand(and_not[0], "The included side"),
            _clean_operand(and_not[1], "The excluded side"),
        ))

    parts = re.split(r"\s+AND\s+", raw, flags=re.I)
    if len(parts) > 1:
        operands = tuple(_clean_operand(p, "Each AND operand") for p in parts)
        if len(set(operands)) != len(operands):
            raise ValueError("AND operands must not be repeated.")
        return ParsedQuery(AND, operands)

    return ParsedQuery(PHRASE, (_clean_operand(raw, "The phrase"),))
