# from src.config import DATA_DIR, NUM_DOCS


# def tokenize(text):
#     return text.lower().split()

# def load_documents(folder=DATA_DIR):
#     docs = {}
#     for i in range(1, NUM_DOCS + 1): 
#         text = (folder / f"d{i}.txt").read_text(encoding="utf-8")#generates the filename, reads file then returns its contents as a string.
#         docs[f"d{i}"] = tokenize(text)
#     return docs

# if __name__ == "__main__": #This prevents the printing code from running automatically when another module imports it.
#     for doc_id, tokens in load_documents().items():
#         print(doc_id, len(tokens), tokens)