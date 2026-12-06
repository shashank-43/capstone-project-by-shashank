# Part D — Support assistant: triage, retrieval, grounded answers, guardrails

**Status (6 Dec 2026):** sections 1–3 are complete and verified. Section 1 is reproduced by `scripts/partD_triage.py`, section 2 by `scripts/partD_build_index.py`, and section 3 by `scripts/partD_retrieval_eval.py`, each run from the repository root with `set PYTHONPATH=.` and seed 42. Sections 4–6 follow on 7 December.

All prompts are local `Qwen/Qwen2.5-0.5B-Instruct` on CPU; all embeddings are local `all-MiniLM-L6-v2`; the vector store is ChromaDB persisted under the gitignored `chroma_store/`.

---

## 1. Prompt-engineered ticket triage

### Setup and evaluation set

`data/tickets.csv` holds 600 support tickets over six categories and 172 distinct texts: the generator builds each ticket from a small set of base complaints plus an ending, so the same sentence appears on many rows. The evaluation set is exactly the brief's draw, `tickets.sample(100, random_state=42)`:

| category | support in the 100-ticket sample |
|---|---|
| delivery_delay | 18 |
| refund | 13 |
| wrong_item | 18 |
| payment_failure | 23 |
| food_quality | 15 |
| account | 13 |

The sample contains 78 distinct texts. Both prompts were written and committed before the sample was drawn, and nothing in either was edited after seeing a prediction, so the numbers below are out-of-sample for a model that was never fine-tuned on this data.

### Prompts and callable implementation

`prompts/triage_zero_shot.txt` and `prompts/triage_few_shot.txt` are the system messages verbatim. Each states the role (food-delivery triage assistant), the task, the six allowed labels with a one-line definition each, three constraints (exactly one label, no questions or explanations, classify the most direct ask), and the exact output contract `{"category": "<label>"}`. The few-shot file adds six worked examples in the same JSON shape.

`app/triage.py` implements the brief's `prompt(model, template, text)`. The tokenizer travels with the weights inside a small `PromptModel` holder, so the function keeps the three-argument signature. Generation is deterministic greedy decoding (`do_sample=False`, `max_new_tokens=24`); the brief's warning about `temperature=0` with sampling raised by transformers 5.x is avoided by not enabling sampling at all. `apply_chat_template(..., return_dict=True)` returns the `BatchEncoding` that `generate` expects and is passed straight through, which is the transformers-5.x behaviour the brief flags.

Parsing is strict. `parse_label` strips Markdown fences, finds the first JSON object, requires the single key `category`, and checks the value against the six labels. Anything else — no JSON, bad JSON, missing key, invented label — is an **error** with a named reason, never silently mapped to a default class. Errors are counted in the invalid rate and scored as wrong for the true class; they are otherwise excluded from the 6×6 matrix, which the brief fixes at six classes.

### Few-shot examples and text-disjointness

The six examples are not hand-written: they are real tickets chosen by a rule fixed in advance — within each category, among distinct texts that do **not** occur in the evaluation sample, take the smallest `ticket_id`. The check is on text strings, not `ticket_id`, because 600 tickets share only 172 texts, so a ticket outside the sample can carry a sentence that is inside it. The rule leaves between 11 and 19 distinct unused texts per category, so the brief's "at least 11 available" precondition holds:

| category | distinct unused texts | example ticket_id | example text |
|---|---|---|---|
| delivery_delay | 17 | 21 | food arrived after an hour this is the third time |
| refund | 18 | 19 | how do I get a refund for cancelled order very disappointed |
| wrong_item | 14 | 2 | received a different dish |
| payment_failure | 11 | 4 | money was deducted but order failed this is the third time |
| food_quality | 15 | 5 | biryani tasted bad and smelled off please help |
| account | 19 | 8 | want to delete my account please help |

The script asserts twice: that none of the six example strings occurs among the 78 distinct evaluation texts, and that the committed few-shot template really contains the six strings the rule selects. Both assertions pass.

### Results

The same 100 tickets, greedy decoding, one pass per prompt:

| prompt | correct | accuracy | invalid | invalid rate | macro precision | macro recall | macro F1 | wall clock |
|---|---|---|---|---|---|---|---|---|
| zero_shot | 91 / 100 | 0.910000 | 0 | 0.000000 | 0.932151 | 0.897027 | 0.904210 | 125.4 s (1.254 s/ticket) |
| few_shot | 98 / 100 | 0.980000 | 2 | 0.020000 | 1.000000 | 0.974359 | 0.986111 | 170.2 s (1.702 s/ticket) |

Per-class precision, recall and F1 (`support` is the number of true tickets):

| category | support | zero P | zero R | zero F1 | few P | few R | few F1 |
|---|---|---|---|---|---|---|---|
| delivery_delay | 18 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 |
| refund | 13 | 1.000000 | 0.692308 | 0.818182 | 1.000000 | 1.000000 | 1.000000 |
| wrong_item | 18 | 0.818182 | 1.000000 | 0.900000 | 1.000000 | 1.000000 | 1.000000 |
| payment_failure | 23 | 0.846154 | 0.956522 | 0.897959 | 1.000000 | 1.000000 | 1.000000 |
| food_quality | 15 | 1.000000 | 0.733333 | 0.846154 | 1.000000 | 1.000000 | 1.000000 |
| account | 13 | 0.928571 | 1.000000 | 0.962963 | 1.000000 | 0.846154 | 0.916667 |

Zero-shot confusion matrix (rows true, columns predicted):

| | delivery_delay | refund | wrong_item | payment_failure | food_quality | account | total |
|---|---|---|---|---|---|---|---|
| delivery_delay | 18 | 0 | 0 | 0 | 0 | 0 | 18 |
| refund | 0 | 9 | 0 | 4 | 0 | 0 | 13 |
| wrong_item | 0 | 0 | 18 | 0 | 0 | 0 | 18 |
| payment_failure | 0 | 0 | 0 | 22 | 0 | 1 | 23 |
| food_quality | 0 | 0 | 4 | 0 | 11 | 0 | 15 |
| account | 0 | 0 | 0 | 0 | 0 | 13 | 13 |

Few-shot confusion matrix (valid outputs only; two invalid outputs are excluded from the matrix but counted as errors above):

| | delivery_delay | refund | wrong_item | payment_failure | food_quality | account | total |
|---|---|---|---|---|---|---|---|
| delivery_delay | 18 | 0 | 0 | 0 | 0 | 0 | 18 |
| refund | 0 | 13 | 0 | 0 | 0 | 0 | 13 |
| wrong_item | 0 | 0 | 18 | 0 | 0 | 0 | 18 |
| payment_failure | 0 | 0 | 0 | 23 | 0 | 0 | 23 |
| food_quality | 0 | 0 | 0 | 0 | 15 | 0 | 15 |
| account | 0 | 0 | 0 | 0 | 0 | 11 | 11 |

### What few-shot changed

Accuracy rose from 0.91 to 0.98 and macro F1 from 0.904 to 0.986, but the mechanism is more interesting than the headline: the few-shot prompt did not make the model generally smarter, it fixed three specific phrasings and broke one.

All nine zero-shot errors are concentrated on three sentences, not spread across categories:

- **"refund not received yet" ×4 → payment_failure.** The zero-shot prompt describes refunds as "money back for a cancelled, failed, or unsatisfactory order" and defines payment failure as "money was debited", so a *missing* refund looks like a payment problem. One worked example in that wording anchors it to `refund`.
- **"found a hair in my food" ×4 → wrong_item.** A foreign object reads like a wrong item; the zero-shot label definition of `food_quality` talks about cold, stale or spoiled food, not contamination.
- **"wallet balance deducted without order" ×1 → account.** A wallet deduction with no order is a payment failure, but the zero-shot prompt gives `account` the broad "login problems, OTP issues, phone-number changes, or account deletion requests" description, which the weak model over-applies.

The few-shot prompt classifies all nine of those correctly (zero confusion-matrix errors on valid outputs), which is the expected effect of showing the model what the boundary looks like.

The cost is visible in the invalid rate. Two evaluation tickets read **"change my phone number"** (ticket ids 119 and 536), and the few-shot model answers `{"category": "phone-number-changes"}` — it copies the *description* of the account label instead of the label itself. Both are counted as errors because the label is outside the six, and they are also the only reason `account` recall falls from 1.000000 to 0.846154. This is the honest summary: few-shot raised accuracy by 7 points by teaching three phrasings, while adding a 2% label-hallucination failure on one phrase that the zero-shot prompt handled. In production the fix is code, not prompting — validate against the allowed set and, if desired, map a small alias table (`phone-number-changes` → `account`) before counting the output as invalid.

Inference time also rose from 1.254 s to 1.702 s per ticket, because the few-shot system message is roughly twice as long; on 600 tickets that is about 4.5 minutes extra, which matters only for offline batch re-labelling, not for interactive use.

---

## 2. Retrieval index

### Corpus and indexed strings

The corpus is the 18 help-centre policies in `data/help_center.json`. Every retriever and the section-4 guardrail index the string `"<doc_id>: <text>"` rather than the policy text alone, because customers quote identifiers (`What does ZPOL-GC-04 say?`, `Which form is used for ZF-330 disputes?`) and a plain-text index cannot match an identifier that lives only in the metadata.

| measurement | value |
|---|---|
| documents | 18 |
| longest policy text alone | 130 characters |
| longest indexed string `<doc_id>: <text>` | 142 characters |
| shortest indexed string | 73 characters |
| categories | AC 2, DL 2, GC 1, PR 2, PY 2, QL 2, RF 3, RP 2, SF 2 |

Example indexed string: `ZPOL-DL-01: If delivery exceeds the promised arrival time by more than 30 minutes, a delay credit of INR 75 is added to the wallet.`

### Chunking: measured, then refused

`app/retrieval.py` contains a recursive character splitter written in-repo (no `langchain-text-splitters` dependency) that tries separators in order — blank line, newline, sentence end, space, then a hard cut — and merges pieces while the next one fits in 300 characters.

Every document is measured, not assumed: the longest indexed string is 142 characters, so the chunk-size test never even reaches its first separator, and all 18 documents come out as exactly one chunk. The script asserts that chunk count and the 300-character ceiling. Splitting would only damage this corpus: each policy is one or two self-contained sentences that begin with its identifier (`ZPOL-RF-03: An order cancelled after preparation has started receives ...`), and a 300-character cut inside a 142-character document cannot happen without an artificial reason. A splitter adds value for long documents with multiple topics; these are short documents with exactly one topic each, and cutting one would separate the identifier from its rule and hand the answer generator two half-answers.

### Embeddings

Documents are embedded with the local `all-MiniLM-L6-v2` model and L2-normalised, the same model and the same call for queries. The script asserts the shape is `(18, 384)` and that every vector has unit length within `1e-6`; the measured maximum deviation is `1.192e-07`. Dimension is asserted at 384, the model's `get_embedding_dimension()` value.

### Persisted ChromaDB collection

`scripts/partD_build_index.py` deletes and recreates the `help_center_policies` collection on every run, so the gitignored `chroma_store/` is always reproducible from a clean checkout. The collection is created with cosine space explicitly:

```python
configuration={"hnsw": {"space": "cosine"}}
```

This matters: ChromaDB's default space is squared Euclidean, and with unit-length vectors a default-space distance would need `1 - distance / 2` to become a cosine similarity. With the cosine space the conversion is `1 - distance`, which is what `app/retrieval.py::dense_search` uses. Metadata is `{"category": <two letters after ZPOL>}` for every document.

The build prints `collection count: 18` and reopens the store from a second `PersistentClient` to assert the count survives a process boundary.

### Metadata-filtered query

A demonstration query with a metadata filter, `where={"category": "RF"}` (refund policies only):

| doc_id | category | cosine similarity | text |
|---|---|---|---|
| ZPOL-RF-02 | RF | 0.652772 | An order cancelled before the restaurant accepts it is refunded in full to the original payment method within 5 to 7 working days. |
| ZPOL-RF-01 | RF | 0.527769 | Refunds for wrong or missing items are approved within 24 hours of delivery when the issue is reported in the app. |
| ZPOL-RF-03 | RF | 0.496496 | An order cancelled after preparation has started receives a refund of at most 50 percent of the food value. |

The filter keeps the three refund policies and ranks the cancelled-before-acceptance rule first for a cancellation-refund question, which is the correct answer to the query shown. The full-corpus top-10 used by the retrievers is produced by `scripts/partD_retrieval_eval.py`.

---

## 3. Retrieval strategies and measurement

### The four retrievers

All four work over the same 18 indexed strings and all are cut at the top 10, so their ranks are directly comparable.

| id | retriever | implementation |
|---|---|---|
| (a) | dense | cosine similarity between the query embedding and the 18 document embeddings, queried from the cosine-space Chroma collection; similarity = `1 - distance` |
| (b) | BM25 | `rank_bm25.BM25Okapi` (k1 = 1.5, b = 0.75) over tokens from `re.findall(r"[a-z0-9]+", text.lower())`; only documents with a **positive** score are returned |
| (c) | hybrid | reciprocal rank fusion of the dense and BM25 top-10 lists: `score = 1/(60 + rank_dense) + 1/(60 + rank_bm25)`; fused top 10 |
| (d) | cross-encoder | the hybrid top 10 re-ordered by `cross-encoder/ms-marco-MiniLM-L-6-v2`, run locally on CPU |

The letter/digit tokenizer is the brief's explicit requirement: `zPOL-GC-04` becomes `zpol`, `gc`, `04`, so a query containing `GC-04` can match; a whitespace split would keep one hyphenated token that no query contains. Ties are broken by the lexicographically smaller `doc_id`, so every row is deterministic. Cross-encoder outputs are ranking scores, compared only with each other and never thresholded as probabilities.

### Rank of the expected document per question

| question | expected | dense | BM25 | hybrid | cross-encoder |
|---|---|---|---|---|---|
| I never received the paneer roll I paid for, can I get compensated? | ZPOL-RF-01 | 2 | 8 | 3 | 8 |
| How long until my cancelled order's money comes back? | ZPOL-RF-02 | 1 | 3 | 2 | 1 |
| The restaurant already started cooking and I cancelled, what do I get back? | ZPOL-RF-03 | 1 | 1 | 1 | 2 |
| My food came 40 minutes later than promised, do I get anything? | ZPOL-DL-01 | 6 | 1 | 3 | 1 |
| The delivery partner is not picking up calls | ZPOL-DL-02 | 5 | miss | 9 | 6 |
| UPI debited my bank but there is no order in the app | ZPOL-PY-01 | 1 | 1 | 1 | 1 |
| Can I pay cash for a 4,500 rupee party order? | ZPOL-PY-02 | 1 | 2 | 1 | 1 |
| I want all my personal data erased | ZPOL-AC-01 | 1 | miss | 1 | 1 |
| How can I change the mobile number linked to my profile? | ZPOL-AC-02 | 1 | 1 | 1 | 1 |
| The dal was spoiled, until when can I complain? | ZPOL-QL-01 | 1 | miss | 8 | 1 |
| I am allergic to peanuts, can the kitchen be told? | ZPOL-QL-02 | 1 | 2 | 1 | 1 |
| I have two coupon codes, can both be applied to one order? | ZPOL-PR-01 | 1 | 1 | 1 | 1 |
| What does ZPOL-GC-04 say? | ZPOL-GC-04 | 10 | 1 | 2 | 1 |
| Which form is used for ZF-330 disputes? | ZPOL-RP-07 | 1 | 1 | 1 | 1 |
| On which weekday do partners receive payouts? | ZPOL-RP-09 | 1 | 2 | 1 | 1 |
| Do Gold members pay delivery fee on a 250 rupee order from a restaurant 3 km away? | ZPOL-PR-02 | 1 | 1 | 1 | 1 |

### Hit Rate at 3 and MRR

`HR@3` is the share of the 16 questions whose expected document is ranked 1–3; `MRR` is the mean of `1/rank` over all 16, with a miss contributing 0.

| retriever | found in top 10 | hits at 3 | HR@3 | MRR |
|---|---|---|---|---|
| dense | 16 | 13 | 0.812500 | 0.810417 |
| BM25 | 13 | 12 | 0.750000 | 0.622396 |
| hybrid | 16 | 14 | 0.875000 | 0.743924 |
| cross-encoder | 16 | 14 | 0.875000 | 0.861979 |

The four columns tell four different stories:

- **Dense is the strongest single retriever** and only misses the top 3 three times: the 40-minutes-late question (rank 6), the rider-calls question (5) and the gift-card identifier question (10). It finds all 16, so its weakness is ordering, not recall.
- **BM25 is exactly what it should be: unbeatable when the query shares a rare token with the policy, useless when it does not.** It ranks the identifier questions first (`ZPOL-GC-04` → 1, `ZF-330` → 1) and the "UPI debited" / "40 minutes later" questions first, but returns **no document at all** for three questions with zero content-word overlap ("personal data erased", "dal was spoiled", "delivery partner is not picking up calls"). It reaches fewer questions (13/16) than any other retriever, which drags its MRR to 0.622396.
- **Hybrid has the best recall and a worse average rank than dense.** It finds all 16 and gets 14 into the top 3, but its MRR (0.743924) is *below* dense (0.810417). The reason is visible in the last two failure cases below: a document found by only one retriever receives a single vote, so it can be overtaken by a document that both retrievers ranked badly but did rank.
- **The cross-encoder has the best MRR (0.861979)** and ties the best HR@3 (0.875), because it fixes the two ordering failures dense had (gift-card 10 → 1, 40-minutes 6 → 1) and the QL-01 fusion penalty (8 → 1). It is not a free win: it pushes the paneer-roll document from dense's rank 2 down to rank 8, and the rider-calls document from 5 to 6, which is a domain mismatch — an MS MARCO web-QA re-ranker scoring 100-character policy sentences.

### Failure analyses

**(i) Vocabulary mismatch — "I want all my personal data erased" (ZPOL-AC-01), BM25 miss.** The query tokens are `want, all, my, personal, data, erased`; the policy text is `An account deletion request is completed within 30 days; only invoices required by law are retained.` The only shared token is `all`-class filler, so every BM25 score is zero and the brief's "positive score only" rule returns an empty list. Dense and the cross-encoder both rank the document first, because embeddings place "erased" near "deletion"; hybrid also ranks it first through the dense vote. The fix for a lexical retriever is stemming plus synonym expansion, not a larger BM25 parameter sweep.

**(ii) Morphology and an RRF penalty — "The dal was spoiled, until when can I complain?" (ZPOL-QL-01), BM25 miss, hybrid rank 8.** BM25 fails because `complain` is not `complaints` (no stemming) and `dal`/`spoiled` appear nowhere; dense and the cross-encoder rank the policy first, so the *retrieval* problem is solved. Hybrid nevertheless buries the correct document at rank 8: reciprocal rank fusion gives ZPOL-QL-01 only the dense vote (`1/61 = 0.016393`), while documents that BM25 matched spuriously collect a second vote and overtake it. This is a fusion artefact, not a vocabulary one; it is why the hybrid MRR sits below dense. The fix is stemming the BM25 tokens before indexing, or weighting the dense list above the lexical list instead of treating both votes equally.

**(iii) No retriever fixes it — "The delivery partner is not picking up calls" (ZPOL-DL-02).** Dense ranks it 5, BM25 misses, hybrid 9, cross-encoder 6. The query is a pure paraphrase — "delivery partner" for "rider", "not picking up calls" for "cannot be reached" — with no content-word overlap, and the dense model prefers the safety and payment policies. Every retriever therefore leaves the expected document outside the top 3, and a grounded assistant built on these rankings would answer from the wrong policy or refuse. This is a valid finding, not a bug to hide: the fix is a **query rewrite or alias list before retrieval** (`delivery partner` → `rider`, `not picking up` → `cannot be reached`, plus doc-id aliases), or a cross-encoder fine-tuned on this policy corpus. A fourth observation from the first failure: the cross-encoder's weakest case is the paneer-roll question, where it demotes a correct dense rank-2 document to rank 8. That is the same domain mismatch — MS MARCO relevance is not policy-compliance relevance — and it is why the report keeps all four rows instead of reporting only the winner.

### Which retriever the assistant will use

Section 4 generates answers from the **cross-encoder** ranking: it has the highest MRR (0.861979) and a joint-best HR@3 (0.875), and it is the only retriever that puts the expected document first on 13 of the 16 questions. The cost is that each query needs ten cross-encoder pair scores in addition to the hybrid ranking, which is still fast on CPU for 18 documents but would not scale to thousands without batching or a smaller candidate set. The dense-only ranking remains the cheap fallback (5 MRR points behind, one embedding and one vector query), and the section-4 similarity guardrail is computed from dense cosine similarity regardless of which ranker produced the answer, because that threshold is defined on embedding geometry, not on cross-encoder scores.
