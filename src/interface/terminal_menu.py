"""Interactive terminal interface.

    python -m src.interface.terminal_menu [--data data/business]
"""

import argparse
from pathlib import Path

from src.config import DATA_DIR, output_dir_for
from src.corpus import discover_documents
from src.main import check_index_matches_data, get_index
from src.retrieval.search import SearchEngine
from src.utils.output_formatter import format_query_result

HELP_TEXT = """
Supported query formats
  "customer service"                 Exact phrase search
  customer service                   Exact phrase search (quotes are optional)
  "customer service" AND "sales growth"
                                     Documents containing both phrases
  customer service AND NOT sales growth
                                     Documents with the first phrase, not the second
  (each side of AND / AND NOT is a phrase of one or more words)

Commands
  help      Show these examples
  exit      Close the interface
""".strip()


def run_terminal_interface(data_dir=DATA_DIR):
    data_dir = Path(data_dir)
    documents = discover_documents(data_dir)
    index = get_index(data_dir, output_dir_for(data_dir))
    check_index_matches_data(index, documents)
    engine = SearchEngine(index, doc_ids=list(documents))

    print(f"Information Retrieval Terminal - dataset '{data_dir.name}' "
          f"({engine.stats.num_docs} documents)")
    print(HELP_TEXT)

    while True:
        try:
            user_input = input("\nIR query > ").strip()
        except EOFError:
            print("\nClosing the interface.")
            return

        if user_input.lower() in {"exit", "quit"}:
            print("Closing the interface.")
            return
        if user_input.lower() == "help":
            print(HELP_TEXT)
            continue

        try:
            print(format_query_result(engine.search(user_input)))
        except ValueError as error:
            print(f"Input error: {error}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Interactive IR search")
    parser.add_argument("--data", default=DATA_DIR)
    run_terminal_interface(parser.parse_args().data)
