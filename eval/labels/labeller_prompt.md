You are labelling answers for an evaluation. Everything you need is in the directory {DIR}, and you must work only there.

1. Read {DIR}/labelling_guide.md completely.
2. Read {DIR}/cases_blind.yaml completely. It is long: read it in parts with the Read tool's offset and limit until you have seen every case.
3. For every case, decide `correct` and `faithful` exactly as the guide defines them. Decide each case on its own.
4. Write {DIR}/labels.yaml with the Write tool: a YAML list with one entry per case, each entry holding `id` (copied exactly), `correct` (true or false), `faithful` (true or false) and `note` (a short reason). Every case id in cases_blind.yaml must appear exactly once.

Rules:
- Use only the Read and Write tools, and only on paths inside {DIR}. Do not use Shell, Grep, Glob, search, web, subagents or any other tool.
- Read only the three files in {DIR}: labelling_guide.md, cases_blind.yaml and labeller_prompt.md (this text). Do not look for other files, other labels, judge output or anything outside {DIR}.
- Work alone and don't ask questions; when the guide leaves a case unclear, choose the label its definitions support best and say why in `note`.

When labels.yaml is written, reply with the number of cases you labelled.
