## S1: the baseline (the whole repository in one prompt)

| Question | Files | Tokens (counting call) | Seconds | Cost | Answer |
|---|---|---|---|---|---|
| How many coupons can a customer use on one order? (ShopLite `main`) | 68 | 46,581 | 2.7 | $0.0142 | one coupon: right for `main` |
| The same, after `feat/coupon-stacking` changed the rule | 68 | 46,861 | 3.0 | $0.0142 | two coupons: right, but only because the whole repository was pasted again |

The pasted copy goes stale the moment the code changes, and every fresh
paste costs the whole repository again. This is the row the rest of the
module has to beat.

## S2: the smallest search that works (whole files, search by meaning)

| Measure | Result |
|---|---|
| Indexed with gemini-embedding-2 | 68 files, one vector each, embedded in 162.4 s (6 batches, 30 s apart, on the free tier); uploaded in 6.0 s |
| Recall at 5, the first ten questions | 10/10 |
| Exact error code `SL-ORD-409` (raised in `services/refunds.py` and `services/shipping.py`) | searched alone: `refunds.py` fifth (0.6438), `shipping.py` not in the top 5; asked as a question: neither file in the top 5. The five scores are within 0.03 of each other: the search is not sure |

Whole files are big targets, and an exact code fell through. Meaning finds
the topic of a question, not an exact string.

## S3: chunks on syntax, five ways compared, and version one

| Chunking | Chunks | Right file in the top 5 | Answer in a chunk | Characters sent (mean) |
|---|---|---|---|---|
| Whole files | 68 | 10/10 | 10/10 | 12,988 |
| On syntax (functions, classes, headings) | 313 | 10/10 | 10/10 | 4,585 |
| Fixed, 20 lines | 233 | 10/10 | 9/10 | 3,925 |
| Fixed, 40 lines | 134 | 9/10 | 9/10 | 7,015 |
| Fixed, 80 lines with 20 overlapping | 87 | 10/10 | 10/10 | 12,555 |

A generated, minified `docs/openapi.json` (70 files, 315 chunks) added one 14,247-character chunk and more embedding time; on these ten questions it changed nothing else. It is left out of the corpus list (`corpus.toml`), where the fix belongs.

Version one (`ask`): the closest five chunks go into one prompt, and the answer is printed with the file and lines of every chunk underneath.

## S4: the answer contract, two rates, and keyword search

The corpus now holds ShopLite 2.0 and 1.1 and the warehouse 1.0: 119 files and 514 chunks, each chunk with its version. There is one search by meaning, top five, no version filter yet, and 40 labelled questions.

| Measure | Result |
|---|---|
| Index | 514 chunks, embedded in 429.0 s, uploaded in 7.9 s |
| Recall at 5 (30 answerable questions) | right file 26/30; answer in a passage 21/30; 4,328 characters sent on average |
| Recall at 5, meaning and keyword (BM25) fused by rank | right file 23/30; answer in a passage 20/30; 4,905 characters |
| Refusal rate (no-answer questions refused) | 10/10 |
| Answer rate (answerable questions answered) | 22/30 |
| Broken contracts | 0 |
| Answers that cite an older version (contract kept, maybe not current) | 9 |
| Cost of the 40 answers | $0.025 (40 Gemini calls); a rerun costs nothing, the replies are saved in `runs/cache` |

**A missing function:** `reserve_stock_for_cart()` is in no file of the corpus. Version one answered about `reserve_for_order` instead; with the contract, the answer is a refusal.

**A stale answer:** "When does checkout take units out of stock?" was answered from the 1.1 copy of `stock.py` (`take_stock`, which 2.0 no longer has), and marked `(version 1.1, not on disk)`. A version filter is needed to fix it.

**The exact code `SL-ORD-409`:** by meaning, `docs/api.md` (which lists it) is third; fused, it is first. Fusion alone does not beat meaning on these questions, so the default setup stays `meaning`.


## S5: the version filter and the reranker

The same 514 chunks (nothing embedded again). Every search now keeps to the newest version of each repository (`{"latest": True}` in Pinecone and in the keyword index), and a third setup reranks the top 20 fused passages with Pinecone's hosted `bge-reranker-v2-m3`, keeping five. 30 answerable questions.

| Setup (newest version only) | Right file in the top 5 | Answer in a passage | Characters sent | Seconds per question |
|---|---|---|---|---|
| Search by meaning | 27/30 | 22/30 | 4,341 | 0.94 |
| Meaning and keyword, fused by rank | 25/30 | 22/30 | 4,556 | 0.84 |
| Fused, then the top 20 reranked | 25/30 | 22/30 | 7,115 | 1.78 |

- **Reranked against meaning:** finds Q01, Q07, Q11, Q29; loses Q03, Q06, Q14, Q30. **Against fusion:** finds Q05, Q19, Q28; loses Q06, Q14, Q30.
- **The exact code `SL-ORD-409`:** by meaning, neither file that raises it is in the top five; reranked, `services/refunds.py` is first (0.74), then `docs/api.md` (0.69); the next passage scores 0.17.
- **The stale answer is fixed:** "When does checkout take units out of stock?" is answered from 2.0 (`stock.commit_reservations`, `services/checkout.py:43-93`), not 1.1's `take_stock`.
- **Answers, 40 questions, reranked:** answer rate 24/30, refusal rate 10/10, 0 broken contracts, 0 answers citing an older version; the six refused questions (Q12, Q25, Q26, Q27, Q28, Q29) are about data in the database, which code search cannot reach.
- **The hosted reranker against a local one:** about 1 s a question against about 2.5 s (Qwen3-Reranker-0.6B on this laptop's CPU), and nothing to download.


## S6: the agent, the judge and version two

`ask` and `evaluate --answers` now use the agent: `search_code` (fused, filtered, reranked, at most four searches a question) and `query_database` (one read-only SELECT, 50 rows, 2 seconds). `--pipeline` keeps the one-search answer. 40 labelled questions.

| Measure | Result |
|---|---|
| Answer rate, agent, before the name guard | 30/30 |
| Refusal rate, agent, before the name guard | 10/10 (the agent refused the missing function on its own in this run) |
| Answer rate, agent, with the guard (version two) | 29/30 |
| Refusal rate, agent, with the guard (version two) | 10/10 |
| Broken contracts (no answer) | before 0, version two 1 (Q27) |
| Answers citing an older version | 0 |
| Judge, version two: supported / answers the question / relevant sources / reference found | 0.937 / 0.962 / 0.251 / 0.897 |
| Judge on the saved hand-labelled run: faithfulness, and disagreements with the 20 hand labels | 0.989 and 2 of 20 on the judge's word alone; 0.906 and 0 of 20 with the quote and names checks |

- **A question about a missing function:** with only an instruction, the agent answered about `reserve_for_order()` (a similar function) with real citations; with the guard in code, the same question is refused: "The code I searched has no reserve_stock_for_cart."
- **Cost:** the 40 questions cost about $0.13 to $0.16 with the agent, and judging them about $0.06.
- **Honest notes:** a supported claim is not always a true one; relevant sources is low (0.251) because the agent can see up to 20 passages for one answer; agent results vary from run to run.
