# try_words.py
"""Demo for step 5.1: the words a question and a passage share."""

from keyword_index import tokenize

passage = "raise Conflict(f'cannot refund an order with status {order.status}', code='SL-ORD-409')"
question = "Where is the error SL-ORD-409 raised?"
words = tokenize([passage])[0]
asked = tokenize([question])[0]
print("passage: ", words)
print("question:", asked)
print("shared:  ", [word for word in asked if word in words])
