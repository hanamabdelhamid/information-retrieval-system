"""The four assigned datasets and their expected results.

Copied from "IR Project Requirements and Expected Outputs (Fall 2026)".
This is TEST data only: the application itself never contains dataset text.

Each dataset has:
  texts    -- the ten documents d1..d10
  lengths  -- document vector lengths (reference, 4 decimals)
  queries  -- query text -> (query vector length, {doc: similarity}, ranking)
  matches  -- query text -> matching documents
"""

HEALTHCARE = {
    "texts": [
        "patient care",
        "patient safety needs careful monitoring",
        "medical research improves treatment",
        "medical treatment supports patient recovery",
        "patient care patient safety medical research patient care",
        "hospital staff provide patient care",
        "clinical teams support patient recovery through treatment",
        "medical research uses patient records and clinical data",
        "patient monitoring patient monitoring supports care",
        "health information systems improve patient safety medical records clinical services",
    ],
    "lengths": [0.4006, 1.6625, 1.2796, 1.1590, 0.9540,
                1.7778, 2.0093, 2.0318, 1.2155, 2.4755],
    "queries": {
        "patient care": (0.400562, {"d1": 1.0, "d5": 0.5473, "d6": 0.2253}),
        "medical research": (0.603342, {"d3": 0.4715, "d5": 0.6325, "d8": 0.2970}),
        "patient care AND medical research": (0.724204, {"d5": 0.8296}),
        "patient care AND NOT medical research": (0.400562, {"d1": 1.0, "d6": 0.2253}),
    },
    "phrase_starts": {
        "patient care": {"d1": [1], "d5": [1, 7], "d6": [4]},
        "medical research": {"d3": [1], "d5": [5], "d8": [1]},
    },
}

TECHNOLOGY = {
    "texts": [
        "machine learning",
        "machine learning improves data processing",
        "data science tools support analysis",
        "artificial intelligence powers smart systems",
        "machine learning machine models support data science and machine learning",
        "cloud computing supports data storage",
        "artificial intelligence uses machine learning models",
        "data science explores data analytics through research computing systems",
        "cloud computing cloud storage supports data systems",
        "machine learning models improve machine learning applications research data systems",
    ],
    "lengths": [0.4257, 1.4850, 1.6691, 1.7707, 1.5526,
                1.3278, 1.5594, 2.0577, 1.5033, 1.8031],
    "queries": {
        "machine learning": (0.425721, {
            "d1": 1.0, "d2": 0.2867, "d5": 0.3809, "d7": 0.2730, "d10": 0.3072}),
        "data science": (0.545341, {"d3": 0.3267, "d5": 0.3513, "d8": 0.2715}),
        "machine learning AND data science": (0.691834, {"d5": 0.5113}),
        "machine learning AND NOT data science": (0.425721, {
            "d1": 1.0, "d2": 0.2867, "d7": 0.2730, "d10": 0.3072}),
    },
    "phrase_starts": {
        "machine learning": {"d1": [1], "d2": [1], "d5": [1, 9], "d7": [4], "d10": [1, 5]},
        "data science": {"d3": [1], "d5": [6], "d8": [1]},
    },
}

EDUCATION = {
    "texts": [
        "online learning",
        "online learning supports student engagement",
        "student assessment methods improve learning",
        "classroom teaching supports student engagement and learning outcomes",
        "online learning student assessment online courses support online learning",
        "classroom teaching methods support teacher training",
        "academic performance reflects student progress and learning outcomes",
        "student assessment student assessment methods improve research and data analysis",
        "online learning platforms support student learning outcomes digital education systems",
        "academic performance analysis measures student engagement classroom learning assessment outcomes",
    ],
    "lengths": [0.4096, 0.9691, 0.9691, 1.4052, 1.3426,
                1.8190, 1.8514, 1.9514, 2.1483, 1.8297],
    "queries": {
        "online learning": (0.409570, {
            "d1": 1.0, "d2": 0.4226, "d5": 0.4476, "d9": 0.1939}),
        "student assessment": (0.409570, {"d3": 0.4226, "d5": 0.3051, "d8": 0.2731}),
        "online learning AND student assessment": (0.579220, {"d5": 0.5322}),
        "online learning AND NOT student assessment": (0.409570, {
            "d1": 1.0, "d2": 0.4226, "d9": 0.1939}),
    },
    "phrase_starts": {
        "online learning": {"d1": [1], "d2": [1], "d5": [1, 8], "d9": [1]},
        "student assessment": {"d3": [1], "d5": [3], "d8": [1, 3]},
    },
}

BUSINESS = {
    "texts": [
        "customer service",
        "customer service improves customer satisfaction",
        "sales growth strategy improves revenue",
        "market research identifies customer needs and trends",
        "customer service drives sales growth customer service improves sales",
        "market research supports business strategy",
        "product development improves sales growth through customer feedback",
        "sales growth sales performance reflects market research and business trends",
        "product development product design improves customer satisfaction",
        "customer service improves customer satisfaction business operations market strategy research",
    ],
    "lengths": [0.4270, 0.7222, 1.2804, 1.8215, 1.3358,
                1.3651, 1.8350, 1.9984, 1.6316, 1.5444],
    "queries": {
        "customer service": (0.427026, {
            "d1": 1.0, "d2": 0.6147, "d5": 0.4159, "d10": 0.2875}),
        "sales growth": (0.562772, {
            "d3": 0.4395, "d5": 0.4847, "d7": 0.3067, "d8": 0.3240}),
        "customer service AND sales growth": (0.706444, {"d5": 0.6376}),
        "customer service AND NOT sales growth": (0.427026, {
            "d1": 1.0, "d2": 0.6147, "d10": 0.2875}),
    },
    "phrase_starts": {
        "customer service": {"d1": [1], "d2": [1], "d5": [1, 6], "d10": [1]},
        "sales growth": {"d3": [1], "d5": [4], "d7": [4], "d8": [1]},
    },
}

DATASETS = {
    "healthcare": HEALTHCARE,
    "technology": TECHNOLOGY,
    "education": EDUCATION,
    "business": BUSINESS,
}


def build_index(texts):
    """Independent, minimal positional-index builder for tests.

    ``texts`` is a list (documents named d1, d2, ...) or a {doc_id: text} dict.
    """

    if not isinstance(texts, dict):
        texts = {f"d{i}": text for i, text in enumerate(texts, start=1)}

    index = {}
    for doc_id, text in texts.items():
        for position, term in enumerate(text.lower().split(), start=1):
            index.setdefault(term, {}).setdefault(doc_id, []).append(position)
    return index
