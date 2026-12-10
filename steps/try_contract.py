# try_contract.py
"""Demo for the contract: five replies written by hand, checked in code, with no model call."""

import json

from answer import ContractBroken, parse_answer

replies = {
    "sourced claims": {
        "answered": True,
        "claims": [{"statement": "Shipping is free from 999.", "passage": 2}],
        "refusal": "",
    },
    "a refusal": {
        "answered": False,
        "claims": [],
        "refusal": "No passage mentions gift wrapping.",
    },
    "a claim citing passage 7": {
        "answered": True,
        "claims": [{"statement": "Shipping is free.", "passage": 7}],
        "refusal": "",
    },
    "a refusal with claims": {
        "answered": False,
        "claims": [{"statement": "Shipping is free.", "passage": 1}],
        "refusal": "",
    },
}
texts = {name: json.dumps(reply) for name, reply in replies.items()}
texts["not JSON at all"] = "Shipping is free from 999 rupees."

for name, text in texts.items():
    try:
        answer = parse_answer(text, passage_count=5)
        print(f"{name:<26}kept   answered={answer.answered}")
    except ContractBroken as exc:
        print(f"{name:<26}BROKEN {exc}")
