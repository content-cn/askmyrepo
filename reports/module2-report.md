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
