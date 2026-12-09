## S1: the baseline (the whole repository in one prompt)

| Question | Files | Tokens (counting call) | Seconds | Cost | Answer |
|---|---|---|---|---|---|
| How many coupons can a customer use on one order? (ShopLite `main`) | 68 | 46,581 | 2.7 | $0.0142 | one coupon: right for `main` |
| The same, after `feat/coupon-stacking` changed the rule | 68 | 46,861 | 3.0 | $0.0142 | two coupons: right, but only because the whole repository was pasted again |

The pasted copy goes stale the moment the code changes, and every fresh
paste costs the whole repository again. This is the row the rest of the
module has to beat.
