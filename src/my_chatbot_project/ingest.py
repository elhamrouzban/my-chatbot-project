"""Build the vector store from the PDFs in data/.

Run it with:  uv run ingest

Steps:
1. Extract - read the text of every page of every PDF
2. Clean   - remove page-header lines and join words split by a hyphen
3. Chunk   - split the text into clauses (e.g. "A.2.1.1 ..." or "A 4.3.1 ...")
4. Index   - turn every chunk into a TF-IDF vector (same idea as notebook 03)
5. Save    - write chunks + vectors to data/vector_store.json
"""

import json
import math
import re
from collections import Counter
from pathlib import Path

from pypdf import PdfReader

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
STORE_PATH = DATA_DIR / "vector_store.json"

# A clause starts at the beginning of a line with a number like "A.2.1.1" (AKB) or "A 4.3.1" (VGB).
CLAUSE_START = re.compile(r"^(?=[A-Z](?:\.\d+)+\s|[A-Z] \d+(?:\.\d+)*\s)", re.MULTILINE)
MIN_CHUNK_CHARS = 150  # shorter pieces are headings or table-of-contents lines
MAX_CHUNK_CHARS = 2000  # longer clauses are split into smaller pieces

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
def split_long(text: str) -> list[str]:
    if len(text) <= MAX_CHUNK_CHARS:
        return [text]
    pieces, current = [], ""
    for word in text.split(" "):
        if len(current) + len(word) > MAX_CHUNK_CHARS:
            pieces.append(current.strip())
            current = ""
        current += word + " "
    pieces.append(current.strip())
    return pieces


def chunk_document(pdf_path: Path) -> list[dict]:
    chunks = []
    for page_number, page_text in enumerate(extract_pages(pdf_path), start=1):
        for part in CLAUSE_START.split(clean(page_text)):
            part = part.strip()
            if len(part) < MIN_CHUNK_CHARS:
                continue
            for piece in split_long(part):
                chunks.append({"source": pdf_path.name, "page": page_number, "text": piece})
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


if __name__ == "__main__":
    main()
