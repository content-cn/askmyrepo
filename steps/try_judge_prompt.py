# try_judge_prompt.py
"""Demo for step 3.1: what the judge is shown for one answer, built from a saved row (no call)."""

from judge import Judgement, build_judge_prompt

row = {
    "question": "How many card payments were declined?",
    "answered": True,
    "sources": [
        {
            "sql": "SELECT COUNT(*) FROM payments WHERE status = 'declined'",
            "text": "COUNT(*)\n26",
        }
    ],
    "claims": [
        {"statement": "26 card payments were declined.", "source": 1}
    ],
}
print(
    build_judge_prompt(
        row, reference="26 payments were declined, all with SL-PAY-402."
    )
)
print()
print(
    "the reply's fields:", list(Judgement.model_json_schema()["properties"])
)
