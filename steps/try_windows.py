# try_windows.py
"""Demo for step 1.1: cut stock.py every 20 and every 25 lines, and show the window with reserve_for_order."""

import subprocess
from pathlib import Path

SHOPLITE = Path(__file__).parent.parent / "shoplite"
text = subprocess.run(
    ["git", "-C", str(SHOPLITE), "show", "main:shoplite/services/stock.py"],
    capture_output=True,
    text=True,
    check=True,
).stdout
lines = text.splitlines()

for size in (20, 25):
    for start in range(0, len(lines), size):
        window = lines[start : start + size]
        if any("def reserve_for_order" in line for line in window):
            print(f"--- fixed {size}-line window: lines {start + 1}-{start + len(window)}")
            print("\n".join(window))
            print()
