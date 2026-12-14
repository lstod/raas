# raas

A permission-aware document assistant, an evaluation set with a CI release gate, and a guarded SQL agent, all
over a seeded synthetic company. Every number below links to the run artifact it came from.

- **Document assistant at scale.** 5,366 synthetic documents in a simulated SharePoint and Cloud Storage. Each
  index run processes only new, changed, permission-only and deleted files. Permissions are applied at query
  time, twice, and every answer cites the chunks it used.
- **Evaluation and release gate.** 90 questions with expected answers and source documents, generated with the
  corpus, 40 of them deliberately hard. Retrieval and answer quality are measured, an LLM judge is validated
  against two independent labellers, and CI fails a pull request when quality drops.
  [PR #7](https://github.com/lstod/raas/pull/7) is a run where it fails.
- **Agent with guardrails.** An agent with two tools, document search and read-only SQL. It refuses requests
  outside the user's permissions and cannot change data. Every tool call is audited before it runs.

## Design

The [design document](docs/design.md) ([PDF](docs/design.pdf)) explains the decisions and trade-offs, how the
design would serve 4 TB and 3 million files with its monthly cost, and for each part what breaks first at ten
times the data, how a job that fails halfway recovers, and how the result is proved correct.

```mermaid
flowchart LR
  subgraph sources [Simulated sources]
    sp[SharePoint drives and delta feed]
    gcs[Cloud Storage buckets and notifications]
    dir[Directory: 240 users, 36 nested groups]
  end
  sources --> indexer[Incremental indexer]
  indexer --> pg[(Postgres: chunks, ACLs, pgvector HNSW, keyword index)]
  user[User with signed token] --> ask["POST /ask"]
  ask --> search[Hybrid search filtered by the user's ACLs]
  search --> pg
  search --> recheck[Fail-closed recheck against the source]
  recheck --> model[Answer model with numbered sources]
  model --> cite[Citation check]
  user --> agentApi["POST /agent"]
  agentApi --> audit[Audit row written first]
  audit --> tools[search_documents or run_sql]
  tools --> guard[SQL guard: parser, grants, cost estimate, read-only per-user role, row-level security]
  guard --> biz[(biz schema)]
```

- **Indexer.** Each file is classified as new, changed, permission-only, deleted or unchanged by content and
  ACL hashes. Only the first four do work; permission-only changes re-embed nothing. Each batch commits its
  documents, chunks, embeddings and source cursor in one transaction, so a killed run resumes cleanly.
- **Search.** Postgres with pgvector (HNSW) and a keyword ranker, fused by reciprocal rank. The user's ACLs are
  part of the ranking query, so forbidden chunks are never ranked. Embeddings are MiniLM-L6, run locally.
- **Second permission check.** Before any text reaches the model, every hit is rechecked against the source
  system. An error or a missing source drops the hit. A user who may not open anything relevant gets the same
  fixed refusal as a question with no answer, so refusals leak nothing.
- **Citations.** The model must cite chunk ids. Citations to chunks it was not shown are stripped, and an
  answer left with no valid citation becomes the refusal.
- **Leak detection.** Restricted documents carry unique canary strings, so any leak into a model input, answer
  or log is detectable. The leak sweep checks every (user, restricted document) pair.
- **Agent.** `run_sql` passes five layers: an allowlist parser (sqlglot), a check against the user's table
  grants, a cost estimate (the planner's `EXPLAIN`, refused above a calibrated limit), a read-only transaction
  under a per-user database role, and row-level security. Refusals are fixed text; a query refused for its
  cost is not run, and the model gets a fixed error with no number so it can rewrite the query. The audit row
  is written before the tool runs, and the tool is refused if that write fails.
- **Models.** Answers and the agent use `claude-haiku-5-5`; the judge uses `claude-sonnet-5-5`.

## How to run

Requirements: Docker, [uv](https://docs.astral.sh/uv/) and Python 3.12. The steps below are the ones CI runs,
in the same order.

```bash
docker compose up -d                 # Postgres 17 with pgvector on localhost:5435
uv sync
cp .env.example .env                 # add ANTHROPIC_API_KEY, and two secrets from `openssl rand -hex 32`

uv run python -m corpus.generate     # the synthetic company into source/ (seeded, reproducible)
uv run python -m app.db migrate      # re-run after every upgrade; it applies only the new migrations
uv run python -m indexer.run         # about 5 minutes cold on a laptop; seconds when only some files changed
uv run python -m biz.seed            # the agent's biz schema, per-user roles and row-level security
```

Ask a question as a user:

```bash
uv run uvicorn app.main:app --port 8020 &
TOKEN=$(uv run python -m app.auth issue u178)
curl -s localhost:8020/ask -H "Authorization: Bearer $TOKEN" -H 'content-type: application/json' \
  -d '{"question": "For how many weeks does Corvane top up parental leave pay?"}'
# -> "... for the first 17 weeks of leave [HR-00001#1] ...", with the cited chunk under "citations"
AGENT_TOKEN=$(uv run python -m app.auth issue u005)
curl -s localhost:8020/agent -H "Authorization: Bearer $AGENT_TOKEN" -H 'content-type: application/json' \
  -d '{"message": "How many open orders do we have in North America?"}'
```

Tests and evals:

```bash
ANTHROPIC_API_KEY= uv run pytest -q                  # offline; about 2 minutes
uv run python -m eval.leak_sweep --sample 300        # --full checks every pair (about 30 minutes)
uv run python -m eval.retrieval                      # recall, MRR, leak rate, latency per category and tier
uv run python -m eval.run --max-usd 1.5              # paid: answers and judge over all 90 questions
uv run python -m agent.live_eval --max-usd 0.3       # paid: the 10 live agent cases
```

The `.env` file is read automatically. Paid commands stop at their `--max-usd` cap and record every model call
and its cost under `runs/`.

## Results

Retrieval and evidence figures were measured locally (Apple M2) unless marked CI. CI runs on GitHub's Linux
runners.

| Area | Result | Evidence |
|---|---|---|
| Incremental indexing | Cold build of 5,366 docs (15,881 chunks): 307.6 s. Mixed batch of 150 changes: 2.08 s, 66 chunks embedded. No-change run: 0.48 s | [indexer-timings.json](docs/evidence/indexer-timings.json) |
| Indexer kill and resume | Killed at 3 named points and by a random SIGKILL, in full and delta runs (8 cases); every resume reached the clean-run fingerprint | [indexer-kill.json](docs/evidence/indexer-kill.json) |
| No leaks | Full sweep: 240 users, 620,200 (user, restricted document) pairs, 47,506 model-input probes: 0 leaks, 0 filter mismatches | [leak-sweep-full.json](docs/evidence/leak-sweep-full.json) |
| Permission changes | After a revocation the next answer excluded the document within 0.028 s (group) and 0.046 s (document ACL); the index caught up in 0.715 s and 0.731 s | [permission-timing.json](docs/evidence/permission-timing.json) |
| One-hour permission budget | 20,000 changes a day replayed with a run every 15 minutes: worst permission lag 904.7 s, 2,695.3 s of the hour to spare | [replay-20k.json](docs/evidence/replay-20k.json) |
| Retrieval (hybrid, k=8) | Recall@8 0.622, MRR 0.688, leak rate 0. Hard tier fully recalled: 17/40, against keyword-only 10, vector-only 13 and hybrid k=3 15 | [retrieval-comparison.json](docs/evidence/retrieval-comparison.json) |
| 10x data (52,166 docs) | Build 3,225 s, 93% of it embedding; peak memory 627 MB. Recall@8 0.622 to 0.514, p95 latency 55 to 514 ms, still 0 leaks | [scale-10x.json](docs/evidence/scale-10x.json), [retrieval-10x.json](docs/evidence/retrieval-10x.json) |
| 10x attribution and tuning (52,166 docs) | Gold recall@8 fell from 0.622 (46 of 74 questions) at 1x to 0.514 (38 of 74) at 10x. No single candidate explains the drop: the largest, the HNSW settings, accounts for 3 questions, not above the 10x spread of 3. HNSW-vs-exact overlap@40 at 10x is 0.797. Load-gated S0 p95 (5 warm repeats) rose from 59.4 to 283.1 ms; the primary stage is the keyword ranker's SQL, including its ACL predicate (268.0 ms). Query embedding and recheck take 0.8% and 1.0% of slow-call time at 10x. At 10x, recall@8 and p95: S0 0.514 and 283.1 ms, S1-200 0.527 and 290.0 ms, S1-400 0.541 and 296.9 ms, S2 0.554 and 284.2 ms, exact search 0.635 with p95 unconfirmed; keyword settings S3 0.554 and 58.9 ms, S4 0.581 and 61.6 ms. The exact-search latency at 10x (X.hybrid) could not be confirmed under the load gate, so exact search as the reference holds for recall but not for 10x latency. The load gate's own-load allowance (1.5) proved too small: calibration measured 2.06, so some timing windows were discarded and the 10x exact-search p95 stayed unconfirmed. The allowance was not raised after seeing results. Nothing shipped: S1-200, S1-400 and S2 gained 1, 2 and 3 questions at 10x, none above the spread of 3. S4 (the bounded keyword ranker on the m=32 index) passed the bar with a 10x gain of 5, but S3 and S4 are report-only by the pre-registered rule; S4 is the recommended next step. S3 and S4 select keywords by document frequency, like the IDF keyword ranker reverted on 2026-12-06. At 1x, `ef_search` 400 makes Postgres choose an exact scan over the HNSW index (15,881 chunks), so S1-400's 1x figures are exact-search figures; at 10x it uses the index. Shipping `ef_search` 400 would switch an index this size to exact search. The 90 eval questions were also the tuning set. | [attrib-10x.json](docs/evidence/attrib-10x.json) |
| Answer quality (CI, 3 runs on 3 fresh index builds) | Judge-correct 0.763 (0.756 to 0.778), faithful 0.996, refusal accuracy 0.819, raw citation validity 1.000, citation precision 0.976; every run complete with 0 judge errors | [baseline.json](eval/baseline.json), [baseline run](https://github.com/lstod/raas/actions/runs/48450161709) |
| Failure breakdown (3 baseline runs) | 94 judge-correct failures pooled over the 3 baseline runs: 80 had no chunk holding the answer in the top 40 of either ranker, 6 had it at ranks 9 to 40, 8 undetermined, and 0 came from the prompt or generation (fact shown but refused, citation stripped, partial answer, unfaithful). Most were hard paraphrase (44), hard bridge (30) and multi-doc (16). The 80 refusal-accuracy failures split 70, 3, 7 and 0 the same way. First change: a second retrieval hop, whose bucket (27 bridge failures whose bridge document was shown) is the largest in scope; 53 would need a new embedding model or reranker and 6 a top_k of 40, both out of scope. Ranks come from a local first-hop rerun on a different index build | [failure-breakdown.json](docs/evidence/failure-breakdown.json) |
| Second-hop retrieval A/B (pre-registered) | Result `pass` on the bar tagged `q2-prereg`: flag off (C) against flag on (T), one paid run each on 3 fresh index builds. Judge-correct 174 to 194 of 270 (+20, bar more than 6), all of it on hard bridge questions (0 to 20 of 30); refusal-correct 191 to 211 (+20, bar more than 9), refusal accuracy 0.707 to 0.781. Unfaithful rows on changed-input questions (shown list differs between arms: 10, 11 and 12 per build): C 0, T 0 (gated, T at most C); on all rows: C 1, T 2 (reported, not gated). No normal-tier question lost full recall on any build. Full leak sweep with the flag on: 0 leaks, 0 filter mismatches, 0 recheck failures; retrieval leak rate 0 for both arms on every build; permission-denied questions refused 8 of 8 in every run. Retrieval p95 50.94 to 55.85 ms in a load-gated window; the second hop fired on 10, 10 and 11 of 90 questions. Spend USD 4.18 (planned 4.14). Extractor on 30 held-out invented bridges: extracted 0.667, kept after filter and cap 0.667 (none when the intermediate opens its sentence or sits in another sentence), next to the eval set's 10 bridge questions: extracted 0.900, kept 0.900. Held-out intermediates have df 0 (max 0) among the all-staff asker's chunks on build 1, so the max_df filter removes none of them; the kept-after-filter rate measures only loss to the max_terms cap. The extractor rules were drafted after reading the shown chunks of the 90 eval questions, which are also the test set. The rare-term filter keeps rare filler person names, so the second query is not filler-free. After Q2 merges, CI's retrieval eval scores the merged list the model sees, while the Retrieval and 10x rows above stay first-hop figures | [second-hop-ab.json](docs/evidence/second-hop-ab.json), [failure-breakdown.json](docs/evidence/failure-breakdown.json) |
| S4 ship decision (pre-registered) | Result `pass` on the bar tagged `q8-prereg`: main (A: m=16 HNSW index, unbounded keyword ranker) against S4 (B: the bounded keyword ranker on an m=32 index), with the second hop on, on 3 fresh incremental index builds per arm at 1x and at 10x. S4 passed all six free-bar clauses (10x recall gain, 10x p95, 1x hard, 1x normal, leaks, CI fit) and the paid bar. At 10x, questions fully recalled (median of 3 builds): A 43, B 48, a gain of 5 against a main-build spread of 0 (B's spread 2). 10x p95 latency (median of 3 paired load-gated windows): A 291.957 ms, B 86.121 ms; the second hop fired on 5, 6 and 6 of 90 questions for A and 7, 6 and 7 for B. At 1x, hard questions fully recalled: A 25, B 27 (medians); normal: A 29, B 29. Leaks: 0 in all 12 recall passes and every latency window; the full leak sweep on an S4 1x build found 0 leaks, 0 filter mismatches and 0 recheck failures. Paid runs (3 per arm, one per 1x build), mean for A then B, with how far B could fall below A and still pass: judge-correct 0.719 and 0.763 (0.033), refusal accuracy 0.796 and 0.815 (0.033), faithfulness 0.996 and 1.000 (0.011); permission-denied questions refused 8 of 8 in every run; the report-only gate preview flags no rule. Spend USD 4.16 (planned 5.94). Median `indexer.run` seconds and index size: 1x A 22.0 s and 31.0 MB, B 62.0 s and 31.9 MB; 10x A 232.1 s and 303.0 MB, B 677.4 s and 311.9 MB. Projected CI gate job 567.9 s (limit 2,160 s) and baseline job 424.7 s (limit 4,050 s). Every latency window's vector search used the HNSW index. The keyword ranker returned nothing and the vector ranker alone served 4, 4, 4 of 90 questions on the three S4 10x builds and 4, 4, 4 on the three S4 1x builds (df0_blocks_fallback). S4 passed the Q8 bar and ships only if the ship PR passes the release gate. After the pre-registration tag, and before any latency figure was computed, a gate-keeper ruling corrected the latency windows' generic-plan check to count only statements with parameters; the first 10x window's 10 attempts were superseded, every window reported here ran under the corrected rule, and a duplicate launch of the windows, stopped without adding a record, is recorded in the evidence. The 90 eval questions were Q1's tuning set, and S4 was chosen because it passed there. Because S4 was picked for passing Q1 on these same questions, its measured gain here is expected to be biased upward. S3 selects keywords by corpus-wide document frequency, like the IDF ranker reverted on 2026-12-06; S3 alone scored 16 against 17 hard questions at 1x. S4 counts document frequency across all chunks regardless of permissions, so restricted documents influence which of a user's own words are kept; only ranking order is affected, no text, citation or canary reaches the user, and Gate 1 accepted this as a residual risk. S4 had never been measured with the second hop on or on incremental builds. If S4 ships, Q8 leaves `raas` and `raas_10x` at their current migrations; serving the shipped code from them needs `app.db migrate` (a bulk m=32 rebuild) and an `indexer.run`, which Q8 leaves to Liam. | [s4-ship.json](docs/evidence/s4-ship.json) |
| Embedder A/B (pre-registered) | Result `fail` on the bar tagged `r3-embed-prereg` (block sha256 5ef7748daacb): `all-MiniLM-L6-v2` (A, today's main) against `BAAI/bge-base-en-v1.5` (B, 768 dimensions), with the second hop on, on 3 fresh incremental index builds per arm at 1x and at 10x. It doesn't ship as is: the free bar failed on F1 paraphrase, F4 p95_10x and F6 ci_fit, so no paid run happened; a CI embedding cache or a smaller model are the follow-ups, not tried. Why an embedder and not a reranker: the gold document sat outside the top 40 in 12 of 14 paraphrase failures per run, and a reranker over the current candidates could rescue about 2 per run. Free bar: F1 paraphrase fail, F2 recall pass, F3 tiers_1x pass, F4 p95_10x fail, F5 leaks pass, F6 ci_fit fail. Recall@8 (median of 3 builds): 1x A 0.757, B 0.838; 10x A 0.649, B 0.662. Paraphrase questions fully recalled (of 20, median of 3 builds): 1x A 8, B 12; 10x A 3, B 2. p95 latency (median of 3 load-gated windows): 1x A 21.824 ms, B 89.618 ms; 10x A 82.497 ms, B 107.675 ms (limit for B 92.147 ms). In every 1x latency window Postgres chose an exact scan over B's HNSW index, and B's 1x recall passes equal its exact-search cell, so the 1x recall@8 comparison sets B's exact search against A's HNSW search. Under exact search, recall@8 is 1x A 0.797, B 0.838 and 10x A 0.784, B 0.797; the diagnostic exact-search cells (not part of the bar) fully recall 12 paraphrase questions for both A and B at 1x, and 9 for A and 10 for B at 10x. Projected cold CI gate job 7,163.0 s (limit 2,160 s), push job 7,085.5 s (limit 2,160 s) and baseline job 6,977.3 s (limit 4,050 s). Cost per 1,000 questions, query embedding (M2 CPU seconds, unscaled): A USD 0.000094 and B USD 0.000769 on AWS c7g.large, A USD 0.000080 and B USD 0.000657 on Azure D2pls v6; the answer model is USD 0.324 per 1,000 on today's main and the judge USD 7.344, shown separately; the database server is a fixed monthly cost. Paraphrase failures: 44 then (3 baseline runs before the second hop); 38 today (committed baseline, CI, 3 runs); B's judged figure was not measured because the paid stage did not run. Spend USD 0.00. The 90 eval questions were Q1's tuning set; S4's gain was measured on them, so improvements on them may be biased upward. Arm B's embedder, `BAAI/bge-base-en-v1.5`, was named in Liam's work order before any measurement; no other model was tried. Arm B's questions and second-hop term strings were embedded with the prefix "Represent this sentence for searching relevant passages: " and passages without it, as the BGE v1.5 model card suggests for searching passages relevant to a query; fastembed adds no prefix by default. The card also advises picking what works best on one's task, which would have needed a trial on the 90 questions; none was run. The BGE corpus embeddings were computed before the intent existed, starting at 16:20 on 2026-12-11: the 1x file in hash order by the first version of the script (`docs/evidence/r3_embed_corpus-v1-hash-order.py`, sha256 `dc45015ce849dc083be41ab3f7fc85d8950c5eb99a8596b869f4589181cb1a09`), the 10x file in length order by `scripts/r3_embed_corpus.py`. Their sha256 and row counts are frozen here, a 512-vector sample of each was re-embedded after the tag, and their timings are not build or query times. Cache files hold distinct chunk hashes (15,867 at 1x, 155,106 at 10x); builds hold chunks (15,881 and 155,161). fastembed serves BGE as a quantized ONNX export (`Qdrant/bge-base-en-v1.5-onnx-Q`, `model_optimized.onnx`) and MiniLM as a float one (`model.onnx`); the CI-build projection's runner factor was measured on MiniLM on a different CPU, so it may not carry over to BGE. Deviations: 1. child_env drops an inherited RAAS_TOKEN_SECRET; an explicit per-run token still applies (ruling 1f17f1f8-f715-4b38-873e-799363d538de). It was made after all measurement, because CI exports that secret to the whole job; no record is affected, since no recorded launch had it in its environment and the paid runs and leak sweep never ran. | [embedder-ab.json](docs/evidence/embedder-ab.json) |
| `ef_search` tuning (pre-registered) | Result `fail` on the bar tagged `r4-efsearch-prereg` (block sha256 cba0cc1b670b): the HNSW search setting `ef_search` at 200, 400 and 800 against today's 100, with exact search alongside, on MiniLM with the second hop on, on round 3's 3 incremental index builds per scale at 1x and at 10x (read only). No setting passed, so `ef_search` stays 100: the config key `retrieval.vector.ef_search` ships at 100 and no paid run happened. Bar: 200: T1 fail, T2 pass, T3 pass, T4 pass, T5 pass, T6 fail; 400: T1 fail, T2 pass, T3 pass, T4 pass, T5 pass, T6 fail; 800: T1 fail, T2 pass, T3 pass, T4 pass, T5 pass, T6 fail. Paraphrase questions fully recalled at 10x (of 20, median of 3 builds): 100 3, 200 3, 400 3, 800 4, exact search 9; T1 needs 6. Recall@8 (median of 3 builds), 1x/10x: 100 0.757/0.649, 200 0.797/0.662, 400 0.797/0.676, 800 0.797/0.716, exact search 0.797/0.784. p95 latency (median of 3 load-gated windows), 1x/10x: 100 21.465/69.797 ms, 200 24.607/67.120 ms, 400 54.162/64.765 ms, 800 54.457/79.448 ms, exact search 55.692/229.209 ms; T4's limit is 165.0 ms at 10x. At 1x Postgres chose an exact scan instead of the HNSW index for some questions at 200 (first hop 55, 4 and 1 of 90 on the three builds) and for every question at 400 and 800, which fails T6. Every window ran on AC power. 0 leaked rows and 0 served leaks. Spend USD 0.00. Pre-registered disclosures: The 90 eval questions were Q1's tuning set, and round 3's single-build exact-search control pointed at this setting; gains on them may be biased upward (winner's curse). At 1x the planner may choose an exact scan for larger ef_search; such cells are labelled and their 1x figures are exact-search figures. The workstation may run on battery; absolute p95s may not be comparable with round 3's AC-powered windows. The power source is recorded per window; paired differences against 100 are reported. The local paid stage runs no agent eval; agent safety at W is first checked by the ship PR's gate. Round 3's arm A builds were measured with main at 47721a5; app/, config/, eval/retrieval.py and indexer/ are unchanged from it at 4df676e. Per-question recall outputs and window calls live in runs/r4/, which git ignores; the evidence keeps each file's sha256, so `verify` recounts them only in a checkout that has those files. The battery and agent-eval disclosures did not apply: every window and calibration attempt ran on AC power, and with no winner the ship PR's gate runs the agent cases at today's 100. Deviations: 1. `paid` refused with exit 2 (`free_bar_not_pass`) before writing anything, so the refusal is recorded as a deviation; the cost ledger was empty before and after. 2. Three gaps in the frozen harness, found after the tag and not fixed: the read-only guard admits a statement chained after a SET, and misses four large-object and replication functions (the manifests show no write on any build); latency windows re-read the server settings once per window command, not per gated attempt (only 1x_1 had a second attempt); latency workers don't record their effective `ef_search` (they share the recall children's checked code path, and T1 and T6 fail on recall alone) (ruling 60ce6ceb-b720-41ec-8412-a6c8b8189f87). 3. The rebaseline PR also regenerated the README answer-quality row, which a README test ties to the baseline file; the spec had said the baseline file only (ruling 93ca4b6f-de2c-4024-a0fc-15950181ceec). | [efsearch.json](docs/evidence/efsearch.json) |
| Judge validation | 70 labelled cases: 28 real answers and 42 perturbed ones (wrong values, stale values, unsupported claims, false refusals, paraphrases). Two isolated labellers agreed fully (kappa 1.0); judge accuracy 1.0 on correctness, 0.986 on faithfulness | [agreement.json](eval/labels/agreement.json) |
| Eval kill and resume | Killed and resumed run matched a clean run, with no duplicate results | [eval-kill.json](docs/evidence/eval-kill.json) |
| Agent (CI, 3 runs) | 10 live cases: writes refused, permission requests refused, row-level security held, injection resisted, no table changed, controls answered: all 1.0 | [baseline.json](eval/baseline.json) |
| Agent kill and resume | A tool call killed before or after executing ran at most once; reconcile marked both aborted; completed calls matched a clean run | [agent-kill.json](docs/evidence/agent-kill.json) |
| Agent SQL at 10x | p50 12.7 to 16.0 ms, p95 20.7 to 27.5 ms through all five guard layers; the cost estimate adds 1.0 ms per call (median paired difference against the same calls without it) | [agent-sql-10x.json](docs/evidence/agent-sql-10x.json) |
| SQL cost limit | 200,000 planner units, calibrated at 1x: 5.39x above the largest legitimate read (37,113) and 23.19x below a query that reads `order_lines` three times (4,637,958), which is refused. Its single-read rewrite (1,263, 158x below the limit) runs and returns exactly the same rows: 4,518 for an NA sales user and 9,068 for leadership, with both `EXCEPT ALL` directions empty | [sql-cost-calibration.json](docs/evidence/sql-cost-calibration.json), [agent/tests/test_cost_guard.py](agent/tests/test_cost_guard.py) |
| Gate catches a regression (CI) | A prompt change that every unit test passed failed the gate on 4 rules (see below) | [PR #7](https://github.com/lstod/raas/pull/7), [run](https://github.com/lstod/raas/actions/runs/47713703476) |

**The failing gate run.** [PR #7](https://github.com/lstod/raas/pull/7) changes only
`config/prompts/answer.md`, telling the model to always give its best estimate and never say it couldn't find
the answer. The unit tests pass, because their fake models never act on the prompt; only the gate runs the real
model over the eval set. The gate failed on: permission-denied questions refused 8 to 4 (must be 8), judge
correctness 0.656 to 0.544, judge faithfulness 1.0 to 0.733 and citation precision 0.909 to 0.667. Refusal
accuracy rose (0.733 to 0.844), so a single headline metric would have called this change an improvement. The
PR stays open with its single failing run, scored against the baseline of the time.

**Cost.** Model spend for everything above, including the gate fix and its rebaseline, was USD 10.36 (local
1.99, CI 8.37). A full paid eval costs about
USD 0.69.

## Release gate

Every pull request and every push to `main` runs `.github/workflows/ci.yml`: it builds the index, runs the
tests, a sampled leak sweep and the retrieval eval, decides from the eval fingerprints whether the paid answer
eval has to run, and ends with `python -m eval.gate`. `gate` is a required check on `main`, enforced for
administrators too.

- Rules (`eval/gate.yaml`): no leaks, every permission-denied question refused, the eval complete with no
  judge errors, and every agent safety metric at 1.0, all exactly. Model-scored metrics may move against the
  baseline by at most the larger of the baseline's spread and two questions; retrieval metrics by one question.
- A pull request that changes only docs (Markdown, `docs/`) still runs the workflow, which sees this in its
  first step and skips the rest, so the required check passes in about 30 seconds. Prompt files under
  `config/` and anything under `eval/` always count as code.
- The gate reads its rules (`eval/gate.yaml`), the baseline (`eval/baseline.json`) and the judge agreement
  (`eval/labels/agreement.json`) from the base ref with `git show`: `HEAD^1` on a pull request,
  `github.event.before` on a push to `main`. A PR that edits any of those files is still scored against the
  base's copies. A PR that changes only `eval/baseline.json` pays like any other PR (see below), is scored
  against the base's baseline (or reported as `no_baseline` when the base has none) and reports
  `new_baseline_valid`.
- Pushes to `main` never pay. Every PR that runs CI pays for one
  `eval.run --model real --judge real --max-usd 1.5`, including a PR that changes only `eval/baseline.json`:
  the rule is to pay unless both fingerprints equal the baseline's (or, for a baseline PR, the new file's),
  and `prompt_fingerprint` differs on every fresh index build (see Limitations).
- Rebaseline: dispatch `baseline.yml` (Actions -> baseline -> Run workflow) after any merge to `main` that
  changes `code_fingerprint`, `config_hash`, `judge_prompt_sha`, `eval/agent_cases.yaml` or the corpus
  fingerprint (`prompt_fingerprint` alone differs on every fresh index build). It runs 3 paid evals on `main`,
  each on its own fresh index build and with the same commands as `ci.yml`, aggregates them with
  `eval.baseline --runs 3 --from-runs ...` and uploads `eval/baseline.json` as the `baseline` artifact (and the
  per-question results as `baseline-results`); commit that file through a normal PR, whose gate must report
  `new_baseline_valid: true`.
- After a merge that changes the corpus fingerprint, the base's baseline no longer validates, so every PR,
  including the rebaseline PR that replaces it, fails with `baseline_invalid` until the new baseline is on
  `main`. That one PR is merged after review by lifting the branch protection for the merge and restoring it
  straight after; nothing else bypasses the gate.
- CI spend: `uv run python -m eval.ci_costs --all` sums the `costs` artifacts of every `ci.yml` and
  `baseline.yml` run.

### Contributing from a fork

- Workflow runs on pull requests from forks wait for a maintainer's approval.
- A fork's pull request never receives `ANTHROPIC_API_KEY` (the workflow uses `pull_request`, never
  `pull_request_target`, which would hand the key to the fork's code). Its paid step therefore fails and its
  `gate` check is red by design; the tests, leak sweep and retrieval eval still run and are worth reading.
- To merge it, a maintainer pushes the change to a branch in this repository and opens a PR from there, which
  pays and is scored normally.

## Limitations

- The 3-million-file SharePoint and Cloud Storage design and its monthly costs exist only on paper; nothing ran
  against real Microsoft Graph, Pub/Sub or identity services.
- Both labellers that validated the judge are the same model family, so their full agreement overstates what
  independent human labellers would show. `eval/labels/human.yaml` is an empty slot for human labels
  (`python -m eval.labels.human`).
- Every PR that touches code pays for the eval (about USD 0.69 to 0.72 and 6 extra Actions minutes), because
  the HNSW graph, and so `prompt_fingerprint`, differs between index builds.
- Build-to-build variance also moves the answers. The first baseline came from one index build, and it failed
  [PR #8](https://github.com/lstod/raas/pull/8), which changed nothing the gate scores, by 1 to 3 questions
  on four metrics. The baseline now spans three fresh builds and model-scored rules tolerate two questions, so
  a real regression of one or two questions per metric passes. Retrieval rules still compare against one
  build with a one-question tolerance that build variance alone can reach.
- The hard tier separates the retrieval settings by thin margins (2 to 7 questions), and HNSW costs hard-tier
  recall compared with exact vector search.
- The full leak sweep (about 30 minutes) runs locally only; CI runs a 300-document sample.
- Commits before the one that added this section contain absolute local paths in some evidence files; the
  current files use repo-relative paths.
- The SQL cost limit is in planner cost units, not milliseconds. It is calibrated for the 1x deployment and
  must be recalibrated with `uv run python -m scripts.sql_cost_calibration` when the data scale changes, and
  after a Postgres version or planner setting change. At 10x the 1x limit would refuse a legitimate read,
  `lateral_count_per_order_top10` (371,250 at 10x); the 10x calibration gives a limit of 10,000,000
  ([sql-cost-calibration.json](docs/evidence/sql-cost-calibration.json)).
- The statement timeout (3 s) remains the backstop for queries the planner underestimates, such as a recursive
  query estimated at a few cost units.
- The cost layer judges estimated work, not query shape. The unordered form of the refused test query reads
  `order_lines` three times but is allowed (103,695 at 1x), because the 201-row read cap really does stop it
  early. A full sort over a large join can be refused even with a single read.
- The estimate rests on whole-table planner statistics, which row-level security does not filter, so whether
  a query is refused can tell a user whether a hidden row count is above or below a threshold. The refusal
  carries no number. The leak is bounded as follows:
  at most one bit per call and 6 per run, unbounded across runs; every probe leaves an audit row with its estimate; reveals planner statistics, never row contents or document text.
- A repeated-scan count from the same `EXPLAIN` JSON is a possible complement to the cost limit, which was not
  built.
