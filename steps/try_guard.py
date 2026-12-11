# try_guard.py
"""Demo for step 4.1: the code names in three questions, and the guard on an answer (no call)."""

from answer import Answer, Claim, guard_names, names_in

for question in [
    "How does reserve_stock_for_cart() handle two carts?",
    "What does CheckoutService do with a declined card?",
    "How much does shipping cost?",
]:
    print(f"{names_in(question)!s:28} {question}")
question = "How does reserve_stock_for_cart() handle two carts?"
answer = Answer(
    answered=True,
    refusal="",
    claims=[Claim(statement="It reads the count, then writes it.", passage=1)],
)
sources = [
    "def reserve_for_order(order):\n    ...",
    "def get_inventory(product_id):\n    ...",
]
print(guard_names(answer, question, sources).model_dump_json())
