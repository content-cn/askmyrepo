# try_tokens.py
"""Demo for step 5.1: the default words of bm25s against ours, on one passage."""

import bm25s

from keyword_index import TOKEN_PATTERN, tokenize

text = (
    "raise Conflict(f'cannot refund an order with status {order.status}',"
    " code='SL-ORD-409') # inv_reservation_ledger"
)
default = bm25s.tokenize([text], stopwords="en", return_ids=False, show_progress=False)[0]
print("default:", default)
print("ours:   ", tokenize([text])[0])
