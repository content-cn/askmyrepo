# try_check.py
"""Demo for step 2.2: four answers with a valid shape, checked against five passages."""

from answer import Answer, Claim, ContractBroken, check_contract

cases = {
    "one sourced claim": Answer(
        answered=True,
        claims=[Claim(statement="Shipping is free from 999.", passage=1)],
        refusal="",
    ),
    "answered, no claims": Answer(answered=True, claims=[], refusal=""),
    "cites passage 9 of 5": Answer(
        answered=True,
        claims=[Claim(statement="Shipping is free from 999.", passage=9)],
        refusal="",
    ),
    "refusal, no reason": Answer(answered=False, claims=[], refusal=""),
}
for name, answer in cases.items():
    try:
        check_contract(answer, passage_count=5)
        print(f"{name:<22}kept")
    except ContractBroken as exc:
        print(f"{name:<22}BROKEN {exc}")
