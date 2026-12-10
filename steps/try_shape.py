# try_shape.py
"""Demo for step 2.1: build one answer of each kind, and print the JSON the model must send."""

from answer import Answer, Claim

answered = Answer(
    answered=True,
    claims=[Claim(statement="Shipping is free from 999 rupees.", passage=1)],
    refusal="",
)
refused = Answer(
    answered=False,
    claims=[],
    refusal="No passage mentions gift wrapping.",
)
print("answered:", answered.model_dump_json())
print("refused: ", refused.model_dump_json())
print("fields the model must fill:", list(Answer.model_fields))
