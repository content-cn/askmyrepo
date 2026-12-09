# try_patterns.py
"""Demo for step 1.2: check seven paths against the ShopLite patterns."""

from manifest import matches_any, pattern_to_regex

INCLUDE = ["**/*.py", "**/*.md", "**/*.sql", "docs/**"]
EXCLUDE = ["tests/**", "fixtures/**"]

for pattern in ("docs/**", "**/*.py"):
    print(f"{pattern} becomes {pattern_to_regex(pattern).pattern}")

for path in [
    "shoplite/services/stock.py",
    "setup.py",
    "docs/api.md",
    "docs/openapi.json",
    "tests/test_cart.py",
    "fixtures/products.csv",
    "uv.lock",
]:
    kept = matches_any(path, INCLUDE) and not matches_any(path, EXCLUDE)
    print(f"{'kept' if kept else 'left out':<10}{path}")
