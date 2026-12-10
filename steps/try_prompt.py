# try_prompt.py
"""Demo for step 3.1: build the prompt from two short made-up passages, with no model call."""

from answer import build_prompt
from vector_index import Hit

hits = [
    Hit(
        1.0,
        "shoplite",
        "shoplite/services/shipping.py",
        "python",
        "shipping_rate_for",
        12,
        14,
        "demo",
        "def shipping_rate_for(total):\n    return 0 if total >= 999 else 49",
    ),
    Hit(
        0.9,
        "shoplite",
        "docs/api.md",
        "markdown",
        "Checkout",
        40,
        41,
        "demo",
        "## Checkout\nShipping is added at checkout.",
    ),
]
print(build_prompt("How much does shipping cost?", hits))
