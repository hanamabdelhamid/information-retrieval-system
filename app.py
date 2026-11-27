import contextlib
import io
import re
from pathlib import Path

import pandas as pd
import streamlit as st

from src.config import DATA_ROOT, output_dir_for
from src.corpus import discover_documents, sort_doc_ids, tokenize
from src.indexing.index_storage import index_path_for, load_index
from src.retrieval.query_parser import AND, AND_NOT
from src.retrieval.search import SearchEngine
from src.utils.output_formatter import format_index, format_number, format_query_result

EXAMPLES = [
    ("Phrase", "customer service"),
    ("Single word", "customer"),
    ("AND", "customer service AND sales growth"),
    ("AND NOT", "customer service AND NOT sales growth"),
]

st.set_page_config(page_title="Mini Search Engine", layout="wide")


def list_datasets(root):
    root = Path(root)
    if not root.is_dir():
        return []
    return sorted(
        (p.name for p in root.iterdir() if p.is_dir() and any(p.glob("*.txt"))),
        key=lambda name: name.lower(),
    )


def clean_name(name, label):
    name = name.strip()
    if name.lower().endswith(".txt"):
        name = name[:-4]
    if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
        raise ValueError(f"{label} may contain only letters, digits, - and _.")
    return name


def save_document(data_dir, name, text, overwrite=False):
    name = clean_name(name, "Document name")
    if not text.strip():
        raise ValueError("The document is empty.")
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    path = data_dir / f"{name}.txt"
    if path.exists() and not overwrite:
        raise ValueError(f"{path.name} already exists. Tick overwrite to replace it.")
    path.write_text(text.strip() + "\n", encoding="utf-8")
    read_text.clear()
    return path


def index_status(data_dir):
    path = index_path_for(output_dir_for(data_dir))
    if not path.exists():
        return "missing", path
    documents = discover_documents(data_dir)
    newest_document = max(p.stat().st_mtime for p in documents.values())
    if newest_document > path.stat().st_mtime:
        return "stale", path
    return "ready", path


def build_with_spark(data_dir):
    from src.main import run

    captured = io.StringIO()
    with contextlib.redirect_stdout(captured):
        run(data_dir, queries=[])


@st.cache_resource(show_spinner=False)
def get_engine(data_dir, index_mtime):
    documents = discover_documents(data_dir)
    index = load_index(index_path_for(output_dir_for(data_dir)))
    return SearchEngine(index, doc_ids=list(documents))


@st.cache_data(show_spinner=False)
def read_text(path, modified):
    return Path(path).read_text(encoding="utf-8", errors="replace")


def table_frames(stats):
    docs, terms = stats.doc_ids, stats.terms

    def matrix(values):
        rows = [
            [term, *(format_number(values.get(term, {}).get(d, 0)) for d in docs)]
            for term in terms
        ]
        return pd.DataFrame(rows, columns=["term", *docs])

    return {
        "Raw TF": matrix(stats.tf),
        "Weighted TF": matrix(stats.weighted_tf),
        "DF and IDF": pd.DataFrame(
            [[t, stats.df[t], format_number(stats.idf[t])] for t in terms],
            columns=["term", "df", "idf"],
        ),
        "TF-IDF": matrix(stats.tfidf),
        "Document lengths": pd.DataFrame(
            [[d, format_number(stats.doc_lengths[d])] for d in docs],
            columns=["doc_id", "vector_length"],
        ),
        "Normalized TF-IDF": matrix(stats.normalized),
    }


def csv_bytes(frame):
    return frame.to_csv(index=False, lineterminator="\n").encode("utf-8")


def render_result(result):
    parsed = result.parsed
    st.markdown(f"**Query type:** {parsed.query_type}  \n**Query:** `{parsed.display}`")

    if result.ranking:
        ranking = pd.DataFrame(
            [(rank, doc, f"{score:.4f}") for rank, doc, score in result.ranking],
            columns=["Rank", "Document", "Similarity"],
        )
        st.subheader("Ranking (highest similarity first)")
        st.dataframe(ranking, hide_index=True, use_container_width=True)
        st.caption(" > ".join(doc for _, doc, _ in result.ranking))
    else:
        st.warning("No matching documents.")

    if parsed.query_type == AND:
        st.markdown("**Boolean AND** (intersection): " + (", ".join(result.matching_docs) or "none"))
    elif parsed.query_type == AND_NOT:
        st.markdown(
            "**Boolean AND NOT** (first phrase without the second): "
            + (", ".join(result.matching_docs) or "none")
        )

    st.subheader("Phrase matches")
    for phrase, matches in result.phrase_matches.items():
        width = len(phrase.split())
        st.markdown(f'Phrase: `{phrase}`')
        if matches:
            st.dataframe(
                pd.DataFrame(
                    [
                        (
                            doc,
                            ", ".join(map(str, starts)),
                            ", ".join(f"{s}-{s + width - 1}" for s in starts),
                        )
                        for doc, starts in matches.items()
                    ],
                    columns=["Matched document", "Starting positions", "Phrase token ranges"],
                ),
                hide_index=True,
                use_container_width=True,
            )
        else:
            st.caption("No document contains this phrase.")

    if result.query_rows:
        with st.expander("Query vector", expanded=True):
            st.caption(f"Query vector length = {result.query_length:.6f}")
            st.dataframe(
                pd.DataFrame(
                    [
                        (term, f"{w_tf:.4f}", f"{tfidf:.4f}", f"{result.query_weights[term]:.4f}")
                        for term, _, w_tf, tfidf in result.query_rows
                    ],
                    columns=["Query term", "Weighted TF", "Query TF-IDF", "Normalized query weight"],
                ),
                hide_index=True,
                use_container_width=True,
            )

    report = format_query_result(result)
    with st.expander("Full text report"):
        st.code(report, language=None)
    st.download_button(
        "Download report (.txt)",
        report + "\n",
        file_name="query_result.txt",
        mime="text/plain",
    )


def search_tab(engine):
    if "query" not in st.session_state:
        st.session_state.query = EXAMPLES[0][1]

    columns = st.columns(len(EXAMPLES))
    for column, (label, text) in zip(columns, EXAMPLES):
        if column.button(label, use_container_width=True, help=text):
            st.session_state.query = text

    with st.form("search"):
        text = st.text_input(
            "Query",
            key="query",
            placeholder='customer service   |   A AND B   |   A AND NOT B',
        )
        submitted = st.form_submit_button("Search", type="primary")

    if not (submitted or text):
        return
    try:
        result = engine.search(text)
    except ValueError as error:
        st.error(str(error))
        return
    render_result(result)


def tables_tab(engine):
    frames = table_frames(engine.stats)
    choice = st.selectbox("Table", list(frames))
    frame = frames[choice]
    st.dataframe(frame, hide_index=True, use_container_width=True)
    st.download_button(
        "Download as CSV",
        csv_bytes(frame),
        file_name=choice.lower().replace(" ", "_").replace("-", "") + ".csv",
        mime="text/csv",
    )
    st.caption(f"{engine.stats.num_docs} documents, {len(engine.stats.terms)} terms.")


def index_tab(engine):
    needle = st.text_input("Filter terms", placeholder="type part of a term")
    index = engine.index
    terms = [t for t in sorted(index) if needle.lower() in t]
    st.caption(f"{len(terms)} of {len(index)} terms")
    st.code(format_index({t: index[t] for t in terms}) if terms else "(no terms)", language=None)


def add_documents_form(data_dir):
    with st.expander("Add documents"):
        with st.form("new_document", clear_on_submit=True):
            name = st.text_input("Document name", placeholder="d11")
            text = st.text_area("Text", height=140)
            overwrite = st.checkbox("Overwrite if it exists")
            created = st.form_submit_button("Create document")
        if created:
            try:
                path = save_document(data_dir, name, text, overwrite)
            except ValueError as error:
                st.error(str(error))
            else:
                st.success(f"Saved {path.name}. Rebuild the index to search it.")
                st.rerun()

        files = st.file_uploader("Or upload .txt files", type="txt", accept_multiple_files=True)
        if files and st.button("Save uploaded files"):
            saved, failed = [], []
            for file in files:
                try:
                    text = file.getvalue().decode("utf-8")
                    saved.append(save_document(data_dir, Path(file.name).stem, text, overwrite=True).name)
                except (ValueError, UnicodeDecodeError) as error:
                    failed.append(f"{file.name}: {error}")
            for message in failed:
                st.error(message)
            if saved:
                st.success("Saved " + ", ".join(saved) + ". Rebuild the index to search them.")
                if not failed:
                    st.rerun()


def documents_tab(data_dir):
    add_documents_form(data_dir)
    documents = discover_documents(data_dir)
    rows = []
    for doc_id, path in documents.items():
        text = read_text(str(path), path.stat().st_mtime)
        rows.append((doc_id, path.name, len(tokenize(text)), text))
    frame = pd.DataFrame(rows, columns=["Document", "File", "Words", "Text"])
    st.dataframe(frame, hide_index=True, use_container_width=True)
    chosen = st.selectbox("Open a document", list(documents))
    st.text_area(
        chosen,
        read_text(str(documents[chosen]), documents[chosen].stat().st_mtime),
        height=220,
        disabled=True,
    )


def main():
    st.title("Mini Search Engine")

    datasets = list_datasets(DATA_ROOT)
    if not datasets:
        st.error(f"No dataset folders with .txt files found in {DATA_ROOT}.")
        return

    with st.sidebar:
        st.header("Dataset")
        default = datasets.index("business") if "business" in datasets else 0
        pending = st.session_state.pop("pending_dataset", None)
        if pending in datasets:
            st.session_state["dataset"] = pending
        if st.session_state.get("dataset") not in datasets:
            st.session_state.pop("dataset", None)
        name = st.selectbox("Folder under data/", datasets, index=default, key="dataset")
        with st.expander("Create new dataset"):
            with st.form("new_dataset", clear_on_submit=True):
                folder = st.text_input("Dataset folder name", placeholder="movies")
                first_name = st.text_input("First document name", placeholder="doc1")
                first_text = st.text_area("First document text", height=100)
                made = st.form_submit_button("Create dataset")
            if made:
                try:
                    folder = clean_name(folder, "Dataset name")
                    target = DATA_ROOT / folder
                    if target.exists() and any(target.glob("*.txt")):
                        raise ValueError(f"Dataset '{folder}' already exists.")
                    save_document(target, first_name, first_text)
                except ValueError as error:
                    st.error(str(error))
                else:
                    st.session_state.pending_dataset = folder
                    st.rerun()
        data_dir = DATA_ROOT / name
        documents = discover_documents(data_dir)
        st.caption(f"{len(documents)} documents: " + ", ".join(sort_doc_ids(documents)))

        status, index_path = index_status(data_dir)
        labels = {
            "ready": "Index is up to date.",
            "stale": "Documents changed after the index was built.",
            "missing": "No index built for this dataset yet.",
        }
        (st.success if status == "ready" else st.warning)(labels[status])

        if st.button(
            "Build index with Spark" if status != "ready" else "Rebuild index with Spark",
            type="primary" if status != "ready" else "secondary",
        ):
            with st.spinner("Spark is building the positional index..."):
                try:
                    build_with_spark(data_dir)
                except Exception as error:
                    st.error(f"Spark build failed: {error}")
                else:
                    get_engine.clear()
                    st.rerun()

    if status == "missing":
        st.info("Build the index from the sidebar to start searching.")
        documents_tab(data_dir)
        return

    engine = get_engine(str(data_dir), index_path.stat().st_mtime)
    if status == "stale":
        st.warning("The index is older than the documents. Results may be outdated until you rebuild it.")

    search, tables, index_view, docs = st.tabs(["Search", "Tables", "Positional index", "Documents"])
    with search:
        search_tab(engine)
    with tables:
        tables_tab(engine)
    with index_view:
        index_tab(engine)
    with docs:
        documents_tab(data_dir)


main()