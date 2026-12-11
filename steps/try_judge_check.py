# try_judge_check.py
"""Demo for step 3.3: the judge's two checks in code, on the two claims the hand check caught.

Each claim is checked against the passage it cited (read from ShopLite's main branch): is the
judge's quote really in the passage, and is every number and name in the claim in it too?
No model is called; the quotes are the ones the judge gave in the saved run.
"""

import subprocess
from pathlib import Path

from judge import names_are_in_source, quote_is_in, specifics

SHOPLITE = Path(__file__).parent.parent / "shoplite"
CLAIMS = [
    (
        "Failed payments keep their stock holds until they expire after 15 minutes.",
        "shoplite/services/checkout.py",
        43,
        93,
        "Failed payments keep their holds until they expire (see stock.RESERVATION_TTL).",
    ),
    (
        "The inv_reservation_ledger table is written to by reserve_for_order(order: Order) in "
        "shoplite/shoplite/services/stock.py when stock is held for an order.",
        "shoplite/services/stock.py",
        41,
        53,
        "db.session.add(ReservationEntry(product_id=line.product_id, order_id=order.id, "
        "quantity=line.quantity, expires_at=expires_at))",
    ),
]


def passage(path: str, start: int, end: int) -> str:
    """Lines start..end of a file on ShopLite's main branch."""
    text = subprocess.run(
        ["git", "-C", str(SHOPLITE), "show", f"main:{path}"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return "\n".join(text.splitlines()[start - 1 : end])


for claim, path, start, end, quote in CLAIMS:
    text = passage(path, start, end)
    source = {"location": f"shoplite/{path}:{start}-{end}", "text": text}
    where = (source["location"] + " " + text).lower()
    missing = sorted(name for name in specifics(claim) if name not in where)
    print(claim)
    print(f"  quote in the passage: {quote_is_in(quote, text)}")
    print(f"  names and numbers:    {sorted(specifics(claim))}")
    print(
        f"  all in the passage:   {names_are_in_source(claim, source)}"
        f"  (missing: {missing})"
    )
