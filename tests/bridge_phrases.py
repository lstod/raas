"""The bridge relation phrases of `corpus/plants.py:471-533`, copied once as test data.

`BRIDGE_DOC_PHRASES` link a bridge entity to its intermediate; `ANSWER_DOC_PHRASES` link the intermediate to the
answer. The second-hop extractor's source and the held-out generator's templates must contain none of them;
`test_second_hop.py` checks that every phrase still occurs in `corpus/plants.py`.
"""

BRIDGE_DOC_PHRASES = [
    "is operated by the",
    "is handled by",
    "is provided by the",
    "reports into the",
    "are prepared by the",
    "are leased through the",
    "is subcontracted to",
    "sits under the",
    "are dispatched by the",
    "is processed by the",
]
ANSWER_DOC_PHRASES = [
    "are reimbursed",
    "rotates on",
    "is staffed from",
    "can sign off spending",
    "charges an internal fee",
    "are covered for roadside assistance by",
    "invoices are paid on",
    "maintenance allocation of",
    "escalates any job",
    "issues pay stubs",
]
BRIDGE_PHRASES = BRIDGE_DOC_PHRASES + ANSWER_DOC_PHRASES
