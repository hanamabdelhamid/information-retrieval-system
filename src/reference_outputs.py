"""Reference results for the four assigned end-to-end retrieval queries.

The values are the approved project outputs for the supplied ten-document
business corpus. Scores are stored to six decimal places because that is the
precision used in the evidence files.
"""

ASSIGNED_QUERIES = (
    "customer service",
    "sales growth",
    "market research",
    "product development",
)


REFERENCE_OUTPUTS = {
    "customer service": {
        "postings": {
            "customer": {
                "d1": [1], "d2": [1, 4], "d4": [4], "d5": [1, 6],
                "d7": [7], "d9": [6], "d10": [1, 4],
            },
            "service": {
                "d1": [2], "d2": [2], "d5": [2, 7], "d10": [2],
            },
        },
        "phrase_matches": {
            "d1": [1], "d2": [1], "d5": [1, 6], "d10": [1],
        },
        "boolean_and_docs": ["d1", "d2", "d5", "d10"],
        "query_vector": {"customer": 0.3627, "service": 0.9319},
        "ranking": [
            ("d1", 1.000000), ("d2", 0.614695), ("d5", 0.415920),
            ("d10", 0.287456), ("d9", 0.034438), ("d4", 0.030848),
            ("d7", 0.030622), ("d3", 0.0), ("d6", 0.0), ("d8", 0.0),
        ],
    },
    "sales growth": {
        "postings": {
            "sales": {
                "d3": [1], "d5": [4, 9], "d7": [4], "d8": [1, 3],
            },
            "growth": {
                "d3": [2], "d5": [5], "d7": [5], "d8": [2],
            },
        },
        "phrase_matches": {
            "d3": [1], "d5": [4], "d7": [4], "d8": [1],
        },
        "boolean_and_docs": ["d3", "d5", "d7", "d8"],
        "query_vector": {"growth": 0.7071, "sales": 0.7071},
        "ranking": [
            ("d5", 0.484723), ("d3", 0.439541), ("d8", 0.323997),
            ("d7", 0.306696), ("d1", 0.0), ("d2", 0.0), ("d4", 0.0),
            ("d6", 0.0), ("d9", 0.0), ("d10", 0.0),
        ],
    },
    "market research": {
        "postings": {
            "market": {
                "d4": [1], "d6": [1], "d8": [6], "d10": [8],
            },
            "research": {
                "d4": [2], "d6": [2], "d8": [7], "d10": [10],
            },
        },
        "phrase_matches": {
            "d4": [1], "d6": [1], "d8": [6],
        },
        "boolean_and_docs": ["d4", "d6", "d8", "d10"],
        "query_vector": {"market": 0.7071, "research": 0.7071},
        "ranking": [
            ("d6", 0.412255), ("d10", 0.364400), ("d4", 0.308963),
            ("d8", 0.281610), ("d1", 0.0), ("d2", 0.0), ("d3", 0.0),
            ("d5", 0.0), ("d7", 0.0), ("d9", 0.0),
        ],
    },
    "product development": {
        "postings": {
            "product": {"d7": [1], "d9": [1, 3]},
            "development": {"d7": [2], "d9": [2]},
        },
        "phrase_matches": {"d7": [1], "d9": [1]},
        "boolean_and_docs": ["d7", "d9"],
        "query_vector": {"development": 0.7071, "product": 0.7071},
        "ranking": [
            ("d9", 0.697027), ("d7", 0.538703), ("d1", 0.0),
            ("d2", 0.0), ("d3", 0.0), ("d4", 0.0), ("d5", 0.0),
            ("d6", 0.0), ("d8", 0.0), ("d10", 0.0),
        ],
    },
}


NORMALIZED_DOCUMENT_REFERENCE = {
    "d1": {"customer": 0.3627, "service": 0.9319},
}
