"""Build the vector store from the PDFs in data/.

Run it with:  uv run ingest

Steps:
1. Extract - read the text of every page of every PDF
2. Clean   - remove page-header lines and join words split by a hyphen
3. Chunk   - split the text into clauses (e.g. "A.2.1.1 ..." or "A 4.3.1 ..."), add the parent
             titles in front, and split long clauses at sentence ends (max 450 tokens)
4. Index   - turn every chunk into two vectors:
             a sparse TF-IDF vector (notebook 03) and a dense embedding (embeddings.py)
5. Save    - chunks + TF-IDF vectors  -> data/vector_store.json
             dense embeddings          -> data/embeddings.npy (row i = chunk with id i)
"""

import json
import math
import re
from collections import Counter
from pathlib import Path

import numpy as np
from pypdf import PdfReader

from my_chatbot_project.embeddings import count_tokens, embed_passages

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
STORE_PATH = DATA_DIR / "vector_store.json"
EMBEDDINGS_PATH = DATA_DIR / "embeddings.npy"

# A clause starts at the beginning of a line with a number like "A.2.1.1" (AKB) or "A 4.3.1" (VGB).
CLAUSE_START = re.compile(r"^(?=[A-Z](?:\.\d+)+\s|[A-Z] \d+(?:\.\d+)*\s)", re.MULTILINE)
CLAUSE_ID = re.compile(r"^([A-Z](?:\.\d+)+|[A-Z] \d+(?:\.\d+)*)\s")  # the number at the start
# Table-of-contents pages: they only list section titles with page numbers, no answers.
# They are skipped, otherwise they show up in the search results.
TOC_PAGES = {
    "AKB_2015_kfz.pdf": {2, 3, 4, 5},
    "VGB_2022_wohngebaeude.pdf": {2, 3},
}
MIN_CHUNK_CHARS = 150  # shorter pieces are headings or table-of-contents lines
# The embedding model reads at most 512 tokens; longer text is cut off silently.
# So a chunk (headers + text + "passage: ") may have at most 450 tokens of the e5 tokenizer.
MAX_CHUNK_TOKENS = 450

GERMAN_STOPWORDS = set(
    """der die das den dem des ein eine einen einem einer eines und oder zu zum zur von vom
    mit bei in im an am auf aus für ist sind wird werden wir sie ihr ihre ihren ihrem ihres
    nicht auch als wie wenn so dass es sich nach über unter durch bis ob""".split()
)


# 1. Extract
def extract_pages(pdf_path: Path) -> list[str]:
    reader = PdfReader(pdf_path)
    return [page.extract_text() for page in reader.pages]


# 2. Clean
def clean(text: str) -> str:
    text = re.sub(r"^_{5,}.*$", "", text, flags=re.MULTILINE)  # header line "_____ 9"
    text = re.sub(r"(\w)-\s*\n\s*(\w)", r"\1\2", text)  # "Fahr-\nzeug" -> "Fahrzeug"
    return text


# 3. Chunk
def fits(prefix: str, text: str) -> bool:
    return count_tokens(prefix + "\n" + text) <= MAX_CHUNK_TOKENS


def split_sentences(prefix: str, text: str) -> list[str]:
    """Split at sentence ends. A sentence that alone is too long is split into word groups."""
    sentences = []
    for sentence in re.split(r"(?<=[.!?;])\s+", text):
        if fits(prefix, sentence):
            sentences.append(sentence)
            continue
        current = ""
        for word in sentence.split():
            if current and not fits(prefix, current + " " + word):
                sentences.append(current)
                current = ""
            current = (current + " " + word).strip()
        sentences.append(current)
    return sentences


def split_by_tokens(prefix: str, text: str) -> list[str]:
    """Pack whole sentences into pieces so that prefix + piece has at most MAX_CHUNK_TOKENS.
    Overlap: the last sentence of a piece is repeated at the start of the next one."""
    if fits(prefix, text):
        return [text]
    pieces, current = [], []
    for sentence in split_sentences(prefix, text):
        if current and not fits(prefix, " ".join(current + [sentence])):
            pieces.append(" ".join(current))
            overlap = current[-1:]
            current = overlap if fits(prefix, " ".join(overlap + [sentence])) else []
        current.append(sentence)
    pieces.append(" ".join(current))
    return pieces


def parent_ids(clause_id: str) -> list[str]:
    """ "A.2.2.1.3" -> ["A.2", "A.2.2", "A.2.2.1"];  "A 4.3.1" -> ["A 4", "A 4.3"]"""
    parts = clause_id.split(".")  # ["A", "2", "2", "1", "3"]  or  ["A 4", "3", "1"]
    first = 1 if " " in parts[0] else 2  # "A" alone is not a section, "A 4" is
    return [".".join(parts[:i]) for i in range(first, len(parts))]


def chunk_document(pdf_path: Path) -> list[dict]:
    chunks = []
    titles = {}  # clause id -> its title line, e.g. "A.2.2.1" -> "A.2.2.1 Welche ... Teilkasko versichert?"
    current_id = ""  # the last clause we saw (a clause can continue on the next page)

    for page_number, page_text in enumerate(extract_pages(pdf_path), start=1):
        if page_number in TOC_PAGES.get(pdf_path.name, set()):
            continue
        for part in CLAUSE_START.split(clean(page_text)):
            part = part.strip()
            match = CLAUSE_ID.match(part)
            if match:
                current_id = match.group(1)
                titles[current_id] = part.splitlines()[0].strip()
                own_title_in_text = True
            else:
                own_title_in_text = False  # continuation of the clause from the previous page

            if len(part) < MIN_CHUNK_CHARS:
                continue  # too short to be a chunk, but its title is kept in `titles`

            # Contextual chunk header: the titles of the parent sections.
            header_ids = parent_ids(current_id) if current_id else []
            header = [titles[i] for i in header_ids if i in titles]

            # Pieces after the first one also get the clause's own title.
            # The token limit is checked with this longest prefix, so every piece fits.
            own_title = [titles[current_id]] if current_id else []
            prefix = "\n".join(header + own_title)

            for n, piece in enumerate(split_by_tokens(prefix, part)):
                lines = list(header)
                if own_title and (n > 0 or not own_title_in_text):
                    lines += own_title  # the piece does not start with its own title
                text = "\n".join(lines + [piece])
                chunks.append({"source": pdf_path.name, "page": page_number, "text": text})
    return chunks


# 4. Index (TF-IDF)
def tokenize(text: str) -> list[str]:
    words = re.findall(r"\w+", text.lower())
    return [w for w in words if w not in GERMAN_STOPWORDS and not w.isdigit()]


def fit_idf(texts: list[str]) -> dict[str, float]:
    document_frequency = Counter()
    for text in texts:
        document_frequency.update(set(tokenize(text)))
    n = len(texts)
    return {word: math.log((1 + n) / (1 + df)) + 1 for word, df in document_frequency.items()}


def vectorize(text: str, idf: dict[str, float]) -> dict[str, float]:
    counts = Counter(w for w in tokenize(text) if w in idf)
    vector = {word: count * idf[word] for word, count in counts.items()}
    norm = math.sqrt(sum(v * v for v in vector.values()))
    return {word: v / norm for word, v in vector.items()} if norm else {}


# 5. Save
def main() -> None:
    chunks = []
    for pdf_path in sorted(DATA_DIR.glob("*.pdf")):
        doc_chunks = chunk_document(pdf_path)
        print(f"{pdf_path.name}: {len(doc_chunks)} chunks")
        chunks.extend(doc_chunks)

    idf = fit_idf([c["text"] for c in chunks])
    for i, chunk in enumerate(chunks):
        chunk["id"] = i
        chunk["vector"] = vectorize(chunk["text"], idf)

    STORE_PATH.write_text(json.dumps({"idf": idf, "chunks": chunks}, ensure_ascii=False, indent=2))
    print(f"Saved {len(chunks)} chunks to {STORE_PATH.relative_to(PROJECT_ROOT)}")

    embeddings = embed_passages([c["text"] for c in chunks])
    np.save(EMBEDDINGS_PATH, embeddings)
    print(f"Saved embeddings {embeddings.shape} to {EMBEDDINGS_PATH.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
