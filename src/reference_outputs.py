"""Reference results for the four assigned end-to-end retrieval queries.

The values are the approved project outputs for the supplied ten-document
business corpus. Scores are stored to six decimal places because that is the
precision used in the evidence files.
"""

ASSIGNED_QUERIES = (
    "customer service",
    "sales growth",
    "customer service AND sales growth",
    "customer service AND NOT sales growth",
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
        "phrase_results": {
            "customer service": {
                "d1": [1], "d2": [1], "d5": [1, 6], "d10": [1],
            },
        },
        "matching_docs": ["d1", "d2", "d5", "d10"],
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
        "phrase_results": {
            "sales growth": {
                "d3": [1], "d5": [4], "d7": [4], "d8": [1],
            },
        },
        "matching_docs": ["d3", "d5", "d7", "d8"],
        "query_vector": {"growth": 0.7071, "sales": 0.7071},
        "ranking": [
            ("d5", 0.484723), ("d3", 0.439541), ("d8", 0.323997),
            ("d7", 0.306696), ("d1", 0.0), ("d2", 0.0), ("d4", 0.0),
            ("d6", 0.0), ("d9", 0.0), ("d10", 0.0),
        ],
    },
    "customer service AND sales growth": {
        "postings": {
            "customer": {
                "d1": [1], "d2": [1, 4], "d4": [4], "d5": [1, 6],
                "d7": [7], "d9": [6], "d10": [1, 4],
            },
            "service": {
                "d1": [2], "d2": [2], "d5": [2, 7], "d10": [2],
            },
            "sales": {
                "d3": [1], "d5": [4, 9], "d7": [4], "d8": [1, 3],
            },
            "growth": {
                "d3": [2], "d5": [5], "d7": [5], "d8": [2],
            },
        },
        "phrase_results": {
            "customer service": {
                "d1": [1], "d2": [1], "d5": [1, 6], "d10": [1],
            },
            "sales growth": {
                "d3": [1], "d5": [4], "d7": [4], "d8": [1],
            },
        },
        "matching_docs": ["d5"],
        "query_vector": {
            "customer": 0.2193,
            "service": 0.5633,
            "sales": 0.5633,
            "growth": 0.5633,
        },
        "ranking": [
            ("d5", 0.637555),
        ],
    },
    "customer service AND NOT sales growth": {
        "postings": {
            "customer": {
                "d1": [1], "d2": [1, 4], "d4": [4], "d5": [1, 6],
                "d7": [7], "d9": [6], "d10": [1, 4],
            },
            "service": {
                "d1": [2], "d2": [2], "d5": [2, 7], "d10": [2],
            },
            "sales": {
                "d3": [1], "d5": [4, 9], "d7": [4], "d8": [1, 3],
            },
            "growth": {
                "d3": [2], "d5": [5], "d7": [5], "d8": [2],
            },
        },
        "phrase_results": {
            "customer service": {
                "d1": [1], "d2": [1], "d5": [1, 6], "d10": [1],
            },
            "sales growth": {
                "d3": [1], "d5": [4], "d7": [4], "d8": [1],
            },
        },
        "matching_docs": ["d1", "d2", "d10"],
        "query_vector": {"customer": 0.3627, "service": 0.9319},
        "ranking": [
            ("d1", 1.000000), ("d2", 0.614695), ("d10", 0.287456),
        ],
    },
}


NORMALIZED_DOCUMENT_REFERENCE = {
    "d1": {"customer": 0.3627, "service": 0.9319},
}
