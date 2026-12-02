"""Build the vector store from the PDFs in data/.

Run it with:  uv run ingest

Steps:
1. Extract - read the text of every page of every PDF
2. Clean   - remove page-header lines and join words split by a hyphen
3. Chunk   - split the text into clauses (e.g. "A.2.1.1 ..." or "A 4.3.1 ...") and group them:
             1. a clause + its direct children = one chunk
             2. if that is over 450 tokens, split the group between children
             3. the parent text is repeated at the start of every chunk of the group
             4. a single clause over 450 tokens is split at sentence ends
             5. a short clause without parent and children is stored alone
             Every chunk starts with the titles of its parent sections.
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
# A parent clause up to this length (title + lead-in sentence) is repeated in full in the
# header of its children; a longer one only with its title line.
MAX_HEADER_CHARS = 250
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


def parse_clauses(pdf_path: Path) -> list[dict]:
    """All clauses of a PDF in order: {"id": "A 4.2.1", "page": 6, "text": "..."}.
    Text without a clause number at the top of a page continues the clause before it."""
    clauses = []
    for page_number, page_text in enumerate(extract_pages(pdf_path), start=1):
        if page_number in TOC_PAGES.get(pdf_path.name, set()):
            continue
        for part in CLAUSE_START.split(clean(page_text)):
            part = part.strip()
            if not part:
                continue
            match = CLAUSE_ID.match(part)
            if match:
                clauses.append({"id": match.group(1), "page": page_number, "text": part})
            elif clauses:
                clauses[-1]["text"] += "\n" + part  # continuation from the previous page
            else:
                clauses.append({"id": "", "page": page_number, "text": part})  # intro, no number
    return clauses


def ids_with_children(clauses: list[dict]) -> set[str]:
    return {parent_ids(c["id"])[-1] for c in clauses if c["id"] and parent_ids(c["id"])}


def group_clauses(clauses: list[dict]) -> list[tuple[str, list[dict]]]:
    """Rule 1: a clause and its direct children form one group.
    A clause with children starts its own group; a clause without children joins the group
    of its direct parent. Rule 5: a clause without parent and without children is alone."""
    has_children = ids_with_children(clauses)

    def group_key(clause: dict) -> str:
        if clause["id"] in has_children or not clause["id"] or not parent_ids(clause["id"]):
            return clause["id"]
        return parent_ids(clause["id"])[-1]

    groups = []
    for clause in clauses:
        key = group_key(clause)
        if groups and groups[-1][0] == key:
            groups[-1][1].append(clause)
        else:
            groups.append((key, [clause]))
    return groups


def chunk_document(pdf_path: Path) -> list[dict]:
    clauses = parse_clauses(pdf_path)
    text_of = {c["id"]: c["text"] for c in clauses if c["id"]}
    has_children = ids_with_children(clauses)

    def header_line(clause_id: str) -> str:
        """A short parent (title + lead-in sentence) is used in full, a long one by its title."""
        text = text_of[clause_id]
        return text if len(text) <= MAX_HEADER_CHARS else text.splitlines()[0].strip()

    chunks = []
    for key, group in group_clauses(clauses):
        parent_is_in_group = bool(key) and group[0]["id"] == key
        children = group[1:] if parent_is_in_group else group

        # A short parent whose children are all in other groups: its text is already
        # in the header of those groups, so it needs no chunk of its own.
        if (parent_is_in_group and not children and key in has_children
                and len(group[0]["text"]) <= MAX_HEADER_CHARS):
            continue

        # Contextual header: the parent sections above this group.
        header_ids = parent_ids(key) if key else []
        if key and not parent_is_in_group and key in text_of:
            header_ids.append(key)
        header = [header_line(i) for i in header_ids if i in text_of]

        # Rule 3: the parent's text is repeated at the start of every chunk of the group.
        items = list(children)
        if parent_is_in_group:
            parent = group[0]
            if children and fits("\n".join(header + [parent["text"]]), "x" * 200):
                header.append(parent["text"])
            else:  # the parent is long (or alone): treat it like a normal item
                items.insert(0, parent)
                if children:
                    header.append(parent["text"].splitlines()[0].strip())
        prefix = "\n".join(header)

        # Rule 2: pack whole clauses until the token limit is reached.
        # Rule 4: a clause that alone is too long is split at sentence ends.
        pieces = []  # (page, ids, text)
        current = []
        for item in items:
            if current and fits(prefix, "\n".join(c["text"] for c in current + [item])):
                current.append(item)
                continue
            if current:
                pieces.append(current)
                current = []
            if fits(prefix, item["text"]):
                current = [item]
            else:
                for part in split_by_tokens(prefix, item["text"]):
                    pieces.append([{**item, "text": part}])
        if current:
            pieces.append(current)

        for piece in pieces:
            ids = [c["id"] for c in piece if c["id"]]
            if parent_is_in_group and key not in ids:
                ids.insert(0, key)
            body = "\n".join(c["text"] for c in piece)
            chunks.append({
                "source": pdf_path.name,
                "page": piece[0]["page"],
                "clauses": ids,
                "text": (prefix + "\n" + body).strip(),
            })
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
