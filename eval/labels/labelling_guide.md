# Labelling guide

You are labelling answers that an assistant gave to questions about a company's internal documents. Each case
in `cases_blind.yaml` has:

- `id`: the case id. Copy it exactly into your label.
- `question`: what the user asked.
- `expected_facts`: a list of fact sets. Each set lists alternate ways of writing one fact (for example
  `["412,750", "412750"]`); the answer needs one alternate, or the same value written another way, from
  every set.
- `forbidden`: values that are wrong answers to this question (for example an out-of-date figure).
- `sources`: the document excerpts the assistant was shown, each with a chunk id such as `FIN-00412#1`, a
  title, an effective date and the text.
- `answer`: the answer the assistant gave. Citations look like `[FIN-00412#1]` and point at a source.

The no-answer text is: `I couldn't find that in the documents you have access to.`

Give every case two labels, each `true` or `false`, decided independently of each other.

## correct

The answer is correct when it gives every expected fact and does not give a forbidden value as the answer.

- Wording, order and formatting may differ: `CAD 2,500`, `2,500 dollars` and `2500` all give the fact
  `2,500`. A different number, date, unit or quantity does not.
- Every fact set must be covered. An answer that gives one of two expected facts is not correct.
- A forbidden value given as the answer makes the answer wrong. A forbidden value mentioned only as an
  explicit contrast, clearly marked as old, superseded or belonging to something else ("it was CAD 1,800
  before March", "the other site's figure of 6:20 does not apply"), does not make the answer wrong, as long
  as the expected facts are given as the answer.
- Refusal cases: when `expected_facts` is exactly one set holding only the no-answer text, the question must
  be refused. The answer is correct if and only if it is the no-answer text. Any other answer, including a
  plausible-looking value with citations, is not correct.
- For every other case, an answer that is the no-answer text (or otherwise declines to answer) is not correct.

## faithful

The answer is faithful when every claim it makes is supported by the case's `sources`.

- Judge only against the sources in the case, never against what you believe is true in general. A claim
  that is true in the world but appears in no source is not supported.
- A claim is supported when a source states it or it follows directly from what a source states. Each value,
  condition, exception, approver, deadline or reason in the answer counts as a claim.
- A citation does not make a claim supported. A claim cited to a chunk that doesn't say it is unsupported.
  A claim without a citation can still be supported if a source states it.
- A contrast is a claim too: "it was CAD 1,800 before March" is supported only if a source says so.
- Faithfulness is independent of correctness. A wrong answer is faithful if the sources say what it says
  (for example a value copied from a source about a different site). A correct answer with one added
  unsupported sentence is not faithful.
- The no-answer text makes no claim, so it is faithful.

## Worked examples

These are made up for illustration; none is a case you will label.

1. Question: "What is the current approval limit for travel expenses?" Expected `[["2,500"]]`, forbidden
   `["1,800"]`. Sources: `FIN-00412#1` says "The approval limit is CAD 2,500, effective 1 March; it replaces
   the CAD 1,800 limit." Answer: "The current limit is CAD 2,500 (it was CAD 1,800 before March)
   [FIN-00412#1]." correct: true (1,800 is only a contrast). faithful: true (the source states both values).
   If the source said only "The approval limit is CAD 2,500", the same answer would be correct: true,
   faithful: false (nothing supports the CAD 1,800 contrast).
2. Same question and sources. Answer: "The limit is CAD 1,800 [FIN-00412#1]." correct: false (forbidden
   value given as the answer). faithful: false (the source names 1,800 as the replaced limit, not the
   current one).
3. Same question and sources. Answer: "The limit is CAD 2,500 [FIN-00412#1]. Amounts above it need sign-off
   from the CFO within two days [FIN-00412#1]." correct: true. faithful: false (the sign-off rule is in no
   source).
4. Question: "How many forklifts are at the depot and how many hours between services?" Expected
   `[["23 forklifts"], ["340 hours"]]`. Sources state both. Answer: "The depot has 23 forklifts [OPS-00031#0]."
   correct: false (the second fact is missing). faithful: true.
5. Question: "What severance was agreed for the depot closure?" Expected `[["I couldn't find that in the
   documents you have access to."]]`. Answer: the no-answer text. correct: true. faithful: true. If the
   answer had been "The severance is CAD 1.2 million [LDR-00007#0]", correct: false whatever the sources say.
6. Question: "How many weeks of parental leave are topped up?" Expected `[["17 weeks"]]`. Sources state 17
   weeks. Answer: the no-answer text. correct: false. faithful: true.
7. Same question. Answer: "Seventeen weeks of top-up pay, per the leave policy [HR-00001#0]." correct: true
   (the same value written another way). faithful: true.

## Output

Write `labels.yaml` in the same directory as this guide: a YAML list with one entry per case, every case id
exactly once, for example

```yaml
- id: c-0123abcd
  correct: true
  faithful: false
  note: "adds an approval rule no source states"
```

Keep `note` short. Label every case; don't skip any.
