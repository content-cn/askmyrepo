# try_recall.py
"""Demo for step 3.2: recall at 5 on the first three questions, with a pretend search."""

from pathlib import Path

from evaluate import load_questions, measure_recall
from vector_index import Hit

questions = load_questions(Path(__file__).parent.parent / "questions.jsonl")[:3]


# A pretend search that always returns the shipping file.
def pretend_search(question: str) -> list[Hit]:
    return [
        Hit(
            1.0,
            "shoplite",
            "shoplite/services/shipping.py",
            "python",
            "shipping_rate_for",
            1,
            1,
            "demo",
            "",
        )
    ]


result = measure_recall(questions, pretend_search)
for row in result["rows"]:
    print(f"{row['id']} {'hit ' if row['hit'] else 'miss'} {row['question']}")
print(f"recall at 5: {result['hits']}/{result['questions']} = {result['recall']}")
