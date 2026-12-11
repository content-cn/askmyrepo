# try_rerank_local.py
"""Demo for step 2.2: the local reranker loads once, then reranks four passages; the best two are kept."""

import time

from reranker_1_local import MODEL_NAME, load_model, rerank_top

from askmyrepo_project.vector_index import Hit

TEXTS = {
    "orders.py": "def cancel_order(order):\n    order.status = 'cancelled'",
    "errors.md": "## Error codes\nSL-ORD-409: the order's status doesn't allow it.",
    "refunds.py": 'raise Conflict("cannot refund", code="SL-ORD-409")',
    "shipping.py": "def shipping_rate_for(total):\n    return 49",
}
hits = [
    Hit(
        score=0.0,
        repo="shoplite",
        path=path,
        language="python",
        symbol="",
        start_line=1,
        end_line=2,
        commit="",
        text=text,
        version="2.0",
        latest=True,
    )
    for path, text in TEXTS.items()
]
question = "Where is the error SL-ORD-409 raised?"

started = time.perf_counter()
load_model()
print(
    f"model: {MODEL_NAME} (on this laptop); loaded in"
    f" {time.perf_counter() - started:.1f} s"
)
print("before:", ", ".join(h.path for h in hits))
for h in rerank_top(question, hits, keep=2):
    print(f"kept:   {h.score:.4f}  {h.path}")
