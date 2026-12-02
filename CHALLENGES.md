# Challenges

Problems we found while building the insurance chatbot, why they happen, and ideas to fix them.

Rule: nothing is deleted or rewritten here. A challenge stays as it was found; what we tried
and what changed is added below it under **History**, newest last.

## 1. The right clause loses its context after chunking (TF-IDF)

**Found:** 2026-12-02, Retrieve step, question `Ist Hagel in der Teilkasko versichert?`

**What happened:** The top 3 results did not contain the answer.

- The correct clause is A.2.2.1.3 (AKB, page 10): "Versichert ist die unmittelbare Einwirkung
  von Sturm, Hagel, ...". It scored only 0.12 and was not in the top 3.
- Result 1 (AKB, page 9) contains "Teilkasko" and "versichert", but says nothing about Hagel.
- Results 2 and 3 come from the building insurance (VGB), not the car insurance: one is a
  table-of-contents line (page 2), one is a section heading (page 8). Same text twice.

**Why:**

- The word "Teilkasko" is only in the parent heading (A.2.2.1), not in the clause A.2.2.1.3 itself.
  The heading was shorter than `MIN_CHUNK_CHARS`, so it was dropped, and the clause lost
  its link to "Teilkasko".
- TF-IDF only matches exact words. A chunk with "Teilkasko" + "versichert" beats the real answer.
- Table-of-contents pages are in the vector store and repeat the section titles.
- Nothing tells the search that the question is about car insurance.

**Ideas to fix:**

- Put the parent heading in front of every chunk (e.g. "A.2.2.1 Teilkasko ... A.2.2.1.3 ...").
- Remove the table-of-contents pages from the vector store.
- Filter by insurance type (car question → only AKB).
- Later: dense embeddings and hybrid search.

**History:**

- 2026-12-02, removed the table-of-contents pages (`TOC_PAGES` in `ingest.py`): the TOC result
  is gone, and the Teilkasko section A.2.2.1 (AKB, page 10) is now in the top 3. The clause
  with "Hagel" itself is still missing.
- 2026-12-02, added the parent headings in front of every chunk (contextual chunk header in
  `chunk_document`): the Hagel clause A.2.2.1.3 went from score 0.12 (not in top 3) to 0.24
  (rank 3) with TF-IDF. Rank 1 and 2 are still not the answer.
- 2026-12-02, added dense embeddings: with the embedding search the Hagel clause A.2.2.1.3 is
  rank 1 (score 0.88).

## 2. Different words for the same thing (TF-IDF)

**Found:** 2026-12-02, Retrieve step, question `Was ist bei einem Rohrbruch durch Frost versichert?`

**What happened:** The question says "Rohrbruch", the document says "Bruchschäden an Rohren".
TF-IDF sees different words and does not find the clause. The same happens with
synonyms like "Auto" vs. "Fahrzeug".

**Ideas to fix:** dense embeddings (they compare meaning, not exact words); hybrid search.

**History:**

- 2026-12-02, added dense embeddings: with the embedding search the top 3 are the right clauses
  (A 4.3.x, frost/pipe damage, VGB page 7). TF-IDF still fails.

## 3. Questions in other languages (TF-IDF)

**Found:** 2026-12-02, Retrieve step, question `Is hail covered?`

**What happened:** "I don't know". The documents are German, so an English or Persian
question shares no words with them.

**Ideas to fix:** a multilingual embedding model, or let the LLM translate the question
into German before the search.

**History:**

- 2026-12-02, added the multilingual embedding model:
  - English (`Is hail damage to my car covered?`): finds Hagel clauses, but from the building
    insurance (VGB), not the car insurance.
  - Persian (`آیا خسارت تگرگ به ماشین بیمه می‌شود؟`): best score 0.78, below the threshold
    → "I don't know". The small model is weak for Persian.

## 4. Choosing the threshold ("I don't know")

**Found:** 2026-12-02, comparing TF-IDF and embeddings on 8 questions.

- TF-IDF: an off-topic question (`Wer hat die Fußball-WM gewonnen?`) scored 0.22, above the
  threshold 0.1, so the bot returns unrelated clauses instead of "I don't know". One shared
  common word is enough.
- Embeddings: all scores are high and close together. Off-topic questions scored 0.72-0.77,
  good matches 0.85-0.88. The threshold 0.80 sits in a narrow gap.
- The two methods use different scales, so each needs its own threshold.

**Ideas to fix:** a test set of questions with known answers (and off-topic ones) to choose
the thresholds with numbers instead of by eye (Evaluate step, notebooks 05, 06).

## 5. The two store files must stay in sync

`data/vector_store.json` (text, source, page, TF-IDF) and `data/embeddings.npy` (dense vectors)
are linked only by order: row i of the embeddings belongs to the chunk with id i. No id is stored
in the `.npy` file. If one file is rebuilt without the other, the search shows the wrong text
for a score, without any error.

**Ideas to fix:** always rebuild both with `uv run ingest`; check on load that both have the same
number of chunks; later a vector database (Chroma, Qdrant, pgvector) that keeps id, vector, text
and metadata in one record.

## 6. Limits of the embedding model (multilingual-e5-small)

- Max input is 512 tokens; longer text is cut off silently. Today 3 of 458 chunks are slightly
  over (max 515 tokens), so their last words are not embedded.
- Small model: weak for Persian (see 3), and all scores are close together (see 4).
- First run downloads the model (~470 MB) and PyTorch; the model is not in git.

**Ideas to fix:** lower `MAX_CHUNK_CHARS` a little; try a larger multilingual model and compare
with the test set.

**History:**

- 2026-12-02, solved the 512-token limit: chunks are now limited by tokens of the e5 tokenizer,
  not by characters: headers + text + "passage: " have at most 450 tokens (`MAX_CHUNK_TOKENS`).
  Long clauses are split at sentence ends, with the last sentence repeated in the next piece
  (overlap). Test: 461 chunks, max 446 tokens, none over 450.

## 7. Chunking is tailored to these two PDFs

- The clause pattern (`A.2.1.1`, `A 4.3.1`) and the table-of-contents pages (`TOC_PAGES`) are
  written for AKB and VGB. A new PDF with other numbering needs new rules.
- A section title is taken from its first line only. Titles that wrap onto two lines are cut,
  e.g. "A.2 Kaskoversicherung –" loses "für Schäden an Ihrem Fahrzeug".
- Long clauses are cut every ~2000 characters in the middle of a sentence, without overlap.

**Ideas to fix:** read the full title until the first sentence; split at sentence ends with a
small overlap; a check list when adding a new document.

**History:**

- 2026-12-02, long clauses are now split at sentence ends with overlap (see 6).
- 2026-12-02, new problem found while testing: the appendix of the AKB (pages 47-55, tables and
  lists like "6.2.2", no letter in the number) is not recognized as clauses. Its chunks inherit
  the header of the last clause before it: 15 appendix chunks wrongly start with
  "L.2 Gerichtsstände / L.2.3 ...". Table text without periods is also split in the middle
  of a phrase. Not fixed yet.

## 8. The search does not know the insurance type

A car question can return clauses from the building insurance (VGB), because words like
"Hagel" or "versichert" appear in both (see 1 and 3).

**Ideas to fix:** store the insurance type with every chunk and filter by it (the user chooses,
or the LLM detects it from the question).

## 9. Long questions

A long question is still one vector. Its weight is spread over many words, so the scores drop
(maybe below the threshold), and a question about two topics gets a mix of half-matching
results. For embeddings, text over 512 tokens is cut off.

**Ideas to fix:** limit the question length; let the LLM split it into short sub-questions
(query rewriting) and search for each one.
