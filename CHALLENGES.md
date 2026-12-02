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
- 2026-12-02, after the new chunking (see 11): embedding still rank 1 (0.88). TF-IDF got
  worse: A.2.2.1.3 dropped from rank 3 to rank 5 (0.20); rank 1 is now VGB A 5.2 (0.40).
  Bigger chunks hold more words, so the weight of "Hagel" and "Teilkasko" is smaller.

## 2. Different words for the same thing (TF-IDF)

**Found:** 2026-12-02, Retrieve step, question `Was ist bei einem Rohrbruch durch Frost versichert?`

**What happened:** The question says "Rohrbruch", the document says "Bruchschäden an Rohren".
TF-IDF sees different words and does not find the clause. The same happens with
synonyms like "Auto" vs. "Fahrzeug".

**Ideas to fix:** dense embeddings (they compare meaning, not exact words); hybrid search.

**History:**

- 2026-12-02, added dense embeddings: with the embedding search the top 3 are the right clauses
  (A 4.3.x, frost/pipe damage, VGB page 7). TF-IDF still fails.
- 2026-12-02, UI test `Was passiert, wenn ein Wasserrohr platzt?` with TF-IDF: all 3 results
  are wrong (AKB accident insurance, "Was passiert, wenn Unfallfolgen ..."). The words
  "wasserrohr" and "platzt" do not exist in the documents (they say "Rohren der
  Wasserversorgung", "Bruchschäden"), so the question vector is only {"was", "passiert"}.
  German compound words make this worse: "Wasserrohr" never matches "Rohr" + "Wasser".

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

## 10. Small sub-headings end up in the wrong chunk

**Found:** 2026-12-02, UI test with embeddings, question `Ist Hagel in der Teilkasko versichert?`

**What happened:** In the AKB, a short sub-heading stands on its own line *before* the clause
number, e.g. "Sturm, Hagel, Blitzschlag, Überschwemmung" before A.2.2.1.3. The chunking splits
at the clause number, so the sub-heading is glued to the *end* of the previous chunk:

- A.2.2.1.2 (Entwendung) ends with "Sturm, Hagel, Blitzschlag, Überschwemmung"
- A.2.2.1.3 (Hagel) ends with "Zusammenstoß mit Haarwild"
- A.2.2.1.4 (Haarwild) ends with "Glasbruch"

So the theft clause A.2.2.1.2 contains the word "Hagel" and scores as high as the real answer
(both 0.88).

**Ideas to fix:** when the last line of a chunk is a short line without a period, move it to
the start of the next chunk.

**History:**

- 2026-12-02, with the new chunking (parent text repeated in every piece, see 11) the problem
  spreads: the parent G.3 ends with the sub-heading "Kündigung zum Ablauf" (which belongs to
  G.3.1). The second piece of G.3 starts with this header, followed by G.3.5 (cancellation
  after a breach of duty), so it carries a wrong sub-heading.

## 11. Short clauses are dropped, even when they hold the answer

**Found:** 2026-12-02, UI test, question `Was passiert, wenn ein Wasserrohr platzt?`

**What happened:** The answer is in the VGB, A 4.2 / A 4.2.1 (Leitungswasser = water that escaped
from pipes of the water supply) and A 4.3.1.1 (break damage to these pipes). These clauses are
not in the vector store at all. They are short list items (30-116 characters), and every part
shorter than `MIN_CHUNK_CHARS` (150) is dropped. On VGB pages 6-7 alone, 17 of 23 parts of A 4
were dropped, e.g. "A 4.2.1 Rohren der Wasserversorgung (Zu- und Ableitungen) oder damit
verbundenen Schläuchen;".

**Why:** `MIN_CHUNK_CHARS` was meant to drop table-of-contents lines and bare headings. But many
real clauses are short list items. Their titles are only kept as headers for longer child
clauses, so a list item without children is lost.

**Ideas to fix:** do not drop short parts; merge them with their siblings into one chunk per
parent section (e.g. A 4.2 + A 4.2.1 ... A 4.2.5), up to the token limit.

**History:**

- 2026-12-02, same question with embeddings: the right document (VGB) and the right section
  (A 4 Leitungswasser), but not the answer, because the answer clauses are missing from the
  store. Rank 1: A 4.4 (pipe breaks *outside* the building, partly relevant). Rank 2: A 3.5
  Implosion (wrong: "platzt" is close in meaning to "Zusammenfall eines Hohlkörpers").
  Rank 3: A 4.3.2.2 (frost damage to heaters and boilers, partly relevant).
- 2026-12-02, new chunking strategy (no clause is dropped any more):
  1. a clause + its direct children = one chunk; 2. over 450 tokens → split between children;
  3. the parent text is repeated at the start of every piece; 4. a single clause over 450
  tokens is split at sentence ends; 5. a short clause without parent and children is alone.
  Chunks now also store their clause ids (`"clauses"`). Tests: 229 chunks (was 461), max 450
  tokens, 0 clauses lost. A 4.2 + A 4.2.1-A 4.2.5 are now one chunk.
  Retrieval for `Was passiert, wenn ein Wasserrohr platzt?`: the answer chunks exist now, but
  are not in the top 3. Embedding: A 4.2.1 rank 4 (0.825), A 4.3.1.1 rank 7 (0.814); the top 3
  score 0.83 (A 3 Brand/Implosion, A 4.3.2, A 5.4.2). TF-IDF: rank 25 and 46.

- 2026-12-02, status after the UI tests: what we did so far (removed the table of contents,
  parent headers, dense embeddings, token limit, new chunking with clause groups) fixed the
  missing clauses, but these problems remain:
  - Embedding scores are too close: for the Wasserrohr question the top 4 are all 0.825-0.83,
    and the answer (A 4.2) is rank 4, just outside the top 3. Big chunks with many topics
    (e.g. A 3 Brand ... Implosion) score high for many questions.
  - TF-IDF cannot match words that are not in the documents ("Wasserrohr", "platzt").
  - TF-IDF got worse with bigger chunks (Hagel: rank 3 → rank 5).
  - Only the best score is compared with the threshold; results 2 and 3 are shown even when
    their score is below it (TF-IDF: 0.08 < 0.1 shown as rank 3).
  Next planned step: hybrid search (TF-IDF + embeddings). Not built yet.

## 12. The intro of the AKB shows up for general questions (TF-IDF)

**Found:** 2026-12-02, UI tests with TF-IDF.

**What happened:** The chunk with the AKB title page and introduction (page 1, no clause number)
appears in the top 3 for questions it does not answer:

- `Wie kann ich die Kfz-Versicherung kündigen?`: rank 2 (0.28), before the real answer G.2 (rank 3, 0.23).
- `Was passiert, wenn ein Wasserrohr platzt?`: rank 3 (0.08).

**Why:** The intro lists all insurance types and repeats general words like
"Kfz-Versicherung", "Versicherung", "Schaden", "passiert". Since the new chunking, the title page
and the intro text are one chunk.

**Ideas to fix:** leave the title page out of the store; give text without a clause number a
lower weight; hybrid search (the embedding score for this chunk is lower).

## 13. The knowledge base is incomplete: VGB has no general cancellation rules

**Found:** 2026-12-02, UI test with TF-IDF, question `Wie kann ich meinen Vertrag kündigen?`

**What happened:** All 3 results come from the car insurance (AKB G.2, G.3, G.4); G.2 (the
answer for the car) is rank 1. But "meinen Vertrag" can also mean the building insurance.
Our VGB PDF has only special cases about cancellation (A 22 Realgläubiger, A 23.2 sale of the
building), not the general rules (notice period, cancellation after a claim).

**Why:** The VGB file contains only "Teil A". The general rules for every contract (duration,
cancellation, premiums) are usually in a separate "Teil B", which we did not download.

**Ideas to fix:** add VGB Teil B to `data/` (and to `SOURCES.md`); the bot should say which
insurance its answer is about, or ask back when the question does not say it (see 8).

## 14. Test run with 20 questions (retrieval only)

**Done:** 2026-12-02, after the new chunking (see 11). 16 questions with a known answer clause,
4 that the documents cannot answer (Marder, Graffiti, Fußball-WM, prompt injection). All are in
`data/golden_set.csv`. "hit@3" = the answer clause is in the top 3 and the bot does not say
"I don't know".

| Method | hit@3 | hit@5 | correct "I don't know" |
|---|---|---|---|
| TF-IDF | 6/16 | 7/16 | 0/4 |
| Embedding | 11/16 | 14/16 | 2/4 |
| Hybrid, simple RRF (tested offline, not built) | 11/16 | 13/16 | - |

**What we learned:**

- Embedding is clearly better than TF-IDF. TF-IDF fails whenever the user's words differ from
  the document (gestohlen/Entwendung, Windschutzscheibe/Verglasung, Fluss über die Ufer/
  Überschwemmung) and for English/Persian.
- A simple hybrid (Reciprocal Rank Fusion of both rankings) did **not** beat embedding alone:
  TF-IDF pulls good embedding results down (flood: rank 4 → 25, English: 8 → 25).
- With top 5 instead of top 3, embedding finds 14/16. The misses are rank 4-5 (Wasserrohr,
  flood, alcohol) and rank 8 (English, Persian).
- The retrieval threshold cannot reliably say "I don't know": the Marder question scored 0.83
  and the prompt injection 0.82, the same as real answers. Graffiti (0.80) passed only by luck.
- Some questions are not answered by our documents at all (Marder/Tierbiss, Graffiti/
  Vandalismus). Retrieval always returns *something* similar; only the answer step can notice
  that the text does not answer the question.

**Ideas / next steps:**

- Use embedding as the main method; try `TOP_K = 5`.
- Do not build the simple hybrid as it is; if hybrid, test a weighted version on this test set.
- Let the LLM (Generate step) decide "the documents do not answer this" and refuse prompt
  injection with a system prompt; the threshold only filters clearly off-topic questions.
- Non-German questions: let the LLM translate the question into German before the search.
- Filter by insurance type (car / building), see 8.
