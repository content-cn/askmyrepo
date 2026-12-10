# try_fuse.py
"""Demo for step 5.3: fuse two ranked lists by rank, with two values of k."""

from search import fuse_by_rank
from vector_index import Hit


def hit(path: str) -> Hit:
    """A made-up passage, only its path matters here."""
    return Hit(0.0, "shoplite", path, "python", "", 1, 1, "demo", "", "2.0", True)


# the same four passages, in the order of each search
by_meaning = ["orders.py", "refunds.py", "shipping.py"]
by_keyword = ["refunds.py", "errors.md", "orders.py"]

for k in (60, 1):
    fused = fuse_by_rank(
        [hit(p) for p in by_meaning], [hit(p) for p in by_keyword], k=k
    )
    print(f"k={k:<3}" + "  ".join(f"{h.path} {h.score:.4f}" for h in fused))
