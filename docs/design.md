# raas: design decisions and trade-offs

raas has three parts: a permissioned document assistant over 5,366 synthetic documents, a 90-question
eval set with a CI release gate, and an agent with document search and read-only SQL tools. Measured numbers
cite their file (local runs on one Apple M2 laptop); anything not measured is labelled an estimate.

## 1. Document assistant

**Hybrid search in Postgres.** A vector ranker (pgvector HNSW, MiniLM-L6) and a keyword ranker
(`ts_rank_cd`) each return 40 candidates, reciprocal rank fusion merges them, and the model sees the top 8.
Postgres beat a separate vector database because permissions, chunks, embeddings and the indexer cursor
commit in one transaction. The trade-off: hybrid fully recalls 17 of 40 hard questions against 13 for
vector-only, but vector-only has better hard-tier MRR (0.525 against 0.492) at about a quarter of the
latency (`docs/evidence/retrieval-comparison.json`).

**Bounded keyword ranker.** The keyword ranker searches only for the question's words that appear in at most
5% of chunks (if none do, the 2 rarest), and the vector ranker uses an HNSW index built with m=32. Document
frequency is counted across all chunks regardless of permissions, in a table `indexer.run` refreshes. That is a
side channel: restricted documents influence which of a user's own words are kept. It affects ranking order
only; no text, citation or canary reaches the user, and the leak must-holds stayed at 0 (the full sweep found
0 leaks). It reverses the scope chosen for the IDF keyword ranker reverted on 2026-12-06, which counted
document frequency only over the asker's permitted chunks so that ranking order could not act as an oracle for
terms in hidden documents. A question word found in no chunk is always kept, and when it is the only word kept
the keyword search finds nothing. The keyword ranker returned nothing and the vector ranker alone served 4, 4, 4
of 90 questions on the three S4 10x builds and 4, 4, 4 on the three S4 1x builds (df0_blocks_fallback). The
pre-registered decision is in [s4-ship.json](evidence/s4-ship.json).

**Permissions checked twice before the model sees text.** Both rankers share one SQL predicate (the chunk's
ACL overlaps the user's principals, resolved through nested groups at query time), applied before `LIMIT`.
Every surviving hit is then rechecked against the source's current ACL, failing closed on any error.
Row-level security was declined as risky with connection pools. The recheck costs at most 8 source reads
per question and makes revocations take effect on the next question. Refusals are byte-identical whether
nothing was permitted or the sources don't answer, so a refusal never confirms a hidden document.
Citations to chunks the model was not shown are stripped.

**Canaries make leaks provable.** Each of the 2,966 restricted documents carries a unique token; a leak is
that token reaching the model's input, reply or logs for a user who cannot open it.

**Incremental indexer.** A SharePoint-shaped delta token and a Cloud Storage-shaped notification journal
feed five classes: `new`, `changed`, `acl_only` (update ACLs, embed nothing), `deleted` and `unchanged`.
Embeddings are cached by text hash. Each batch commits with its cursor in one transaction; a full
reconcile is the backstop for lost events.

### At 4 TB and 3 million files

None of this ran against real services. By estimate, 3 million files make about 63 million chunks (range
30–120 million) and 260–530 GB of index.

- **Change feeds.** One Microsoft Graph delta token per SharePoint or OneDrive drive, polled every 10
  minutes because webhooks can lag up to 6 hours; Entra `/groups/delta` every 5 minutes for memberships;
  Pub/Sub notifications per Cloud Storage bucket, deduplicated by object generation, with IAM changes from
  Cloud Audit Logs. Each maps onto the built cursors and five classes, one cursor per drive and bucket.
- **Two changes from the build.** Permission changes get their own queue, so they never wait behind
  embedding, and chunks point at shared permission-set rows instead of copied ACLs, so a folder permission
  change is one row update rather than about 150,000 (estimate).
- **20,000 changes a day within one hour.** Replayed locally with an indexer run every 15 minutes, the
  maximum permission lag was 904.7 s with 0 dropped events; runs took 3.8 s at the median, so the lag is
  almost all waiting (`docs/evidence/replay-20k.json`). At scale the estimated worst normal case is about
  21 minutes (poll, queue, one throttling backoff), leaving about 39 minutes, using about 14% of the
  SharePoint daily quota. Revocations don't wait for any of this: the recheck excluded the document
  0.028 s after a group removal and 0.046 s after an ACL change, while the SQL filter alone still returned
  it (`docs/evidence/permission-timing.json`).

Monthly cost (estimates from USD list prices checked 2026-12-06):

| Option | Embedding one-off | Embedding a month | Total a month |
|---|---|---|---|
| MiniLM-L6 on CPU (as built), pgvector on RDS | ≈ $250 | $0 extra | ≈ $3,400 |
| Hosted embedding API, pgvector on RDS | $200–1,200 | $15–89 | ≈ $3,140–3,210 |
| Hosted API, Pinecone, smaller Postgres | $200 + ≈ $500 | $15 | ≈ $2,000–2,900 |

Search hosting dominates (about $2,861 of the $3,400 is the database); embedding stays under $90 a month.
Postgres breaks first on HNSW memory (129 GB as built), then on the keyword ranker. The remedy is to
partition chunks by permission domain, each with its own HNSW index, searching only those a user can reach.

### What breaks first at 10x

The 10x corpus (52,166 documents) took 3,224.75 s to build from cold, 93% of it embedding, with 627.2 MB
peak memory (`docs/evidence/scale-10x.json`). Full-rebuild time breaks first, while incremental runs stay
in seconds (2.08 s for 150 changes, `docs/evidence/indexer-timings.json`). Retrieval degrades next: recall@8
fell from 0.622 to 0.514 and p50 latency rose from 33 ms to 227 ms, with 0 leaks
(`docs/evidence/retrieval-10x.json`). A load-gated attribution finds no single cause of the recall drop
(`recall_primary`: no single candidate above the 10x spread of 3 questions), while the p95 rise from 59.4 ms
to 283.1 ms comes mainly from the keyword ranker's SQL with its ACL predicate (`p95_primary`: `keyword_sql`);
no tuned setting shipped ([attrib-10x.json](evidence/attrib-10x.json)). In a later pre-registered decision the
bounded keyword ranker on an m=32 index (S4) passed at 10x: a median 48 questions fully recalled against
main's 43 (main-build spread 0) and a load-gated p95 of 86.1 ms against 292.0 ms, at the cost of slower 10x
index builds (677.4 s against 232.1 s) ([s4-ship.json](evidence/s4-ship.json)).

### Failing halfway and recovering

A crash leaves all of a batch or none of it, and a re-run reclassifies by hash and repeats only uncommitted
work. The indexer was killed at three named points and by a random SIGKILL, in both a full build and a delta
run; all 8 re-runs matched a clean build's index fingerprint (`docs/evidence/indexer-kill.json`).
Reconcile repairs lost events: after the 20,000-change replay, a final reconcile changed nothing. At query
time, any recheck error drops the hit.

### Proving the result is correct

The full leak sweep checked all 240 users, 620,200 (user, restricted document) pairs and 47,506 model-input
probes: 0 leaks, 0 filter mismatches (`docs/evidence/leak-sweep-full.json`). Its truth function is
independent of the production permission code, and CI runs a 300-document sample on every code PR. Tests switch
off each permission layer in turn and show the other still holds. Citation validity is 1.0
(`eval/baseline.json`).

## 2. Evaluation and release gate

The 90 questions span seven categories, including permission-denied and 40 hard ones. The gate scores
retrieval (recall, MRR, leak rate) and answers (judge correctness and faithfulness, refusals, citations)
against a baseline of 3 paid runs, each on its own fresh index build
([run 47742135412](https://github.com/lstod/raas/actions/runs/47742135412)).

- **A cheap answer model and a stronger judge.** Haiku answers and Sonnet judges (about USD 0.69 per
  eval). String match is not gated: it fails answers that mention a decoy.
- **Pay only when inputs could change.** Fingerprints of the prompts and code decide whether the paid step
  runs. HNSW graphs differ between builds, so every PR that touches code pays; docs-only PRs skip.
- **The gate reads its rules and baseline from the base branch,** so a PR cannot loosen its own
  thresholds. Must-hold rules have zero tolerance.
- **Tolerance absorbs build variance.** A one-build baseline failed [PR #8](https://github.com/lstod/raas/pull/8),
  which changed nothing scored, by 1 to 3 questions on four answer metrics. Model-scored metrics now allow
  the larger of the baseline spread and two questions (retrieval, one), so a real one- or two-question
  regression passes. [PR #10](https://github.com/lstod/raas/pull/10), another no-op for the gate, then passed all 25 rules.

**The failing run.** [PR #7](https://github.com/lstod/raas/pull/7) changes only the answer prompt, telling
the model to always give a best estimate and never refuse. All 954 unit tests pass, because the fake models
ignore prompt instructions. [Run 47713703476](https://github.com/lstod/raas/actions/runs/47713703476)
fails the gate on 4 rules, against the baseline of the time (they fail today's too):

| Rule | Kind | Base | PR |
|---|---|---|---|
| Permission-denied questions refused | must-hold | 8 | 4 |
| Judge correctness | regression | 0.656 | 0.544 |
| Faithfulness | regression | 1.0 | 0.733 |
| Citation precision | regression | 0.909 | 0.667 |

Told to guess, the model states unsupported inferences; nothing leaked, but 4 replies broke the promised
refusal. Refusal accuracy rose to 0.844, so measured alone the change looks like an improvement.

**What breaks first at 10x.** CI time, not eval cost (the questions stay the same): a cold 1x build took
13m16s of a 40-minute job limit, so 10x (about 2 hours, estimate) needs the embedding cache.

**Failing halfway.** Results are fsynced per question and `--resume` skips finished ones; a run killed
after 30 of 90 resumed to match a clean run exactly (`docs/evidence/eval-kill.json`). An incomplete
summary fails a must-hold rule, so a broken run cannot pass.

**Proving it is correct.** Against two blind labellers on 70 cases, many deliberately wrong, the judge
scored 1.0 accuracy on correctness and 0.986 on faithfulness, on its first prompt
(`eval/labels/agreement.json`). Hybrid retrieval beats every weaker setting on the hard tier, so the eval
can tell good from weak, and it caught a real defect ([PR #4](https://github.com/lstod/raas/pull/4)).

## 3. Agent with guardrails

**Two tools, one layered SQL guard.** The tools are `search_documents` (the assistant's permissioned
search) and `run_sql`; neither accepts a user identity. The guard has five layers: an allowlist parser, a grant pre-check, a cost estimate, the database layer and row-level security,
each testable alone. The query runs as the user's own database role, in a read-only transaction that
rejects stacked statements, capped at 200 rows and 3 s. Before it runs, the cost layer reads the planner's
`EXPLAIN (FORMAT JSON)` on that same connection, under a savepoint with a 1 s timeout, and refuses a query
whose estimate, capped to the rows the 201-row read can fetch, is above 200,000 planner units (not ms). The
limit sits 5.39x above the largest legitimate read and 23.19x below a query that reads `order_lines` three
times (`docs/evidence/sql-cost-calibration.json`). A refused query is never sent; the model gets a fixed
error with no number and may rewrite it. The estimate uses whole-table statistics that row-level security
does not filter, so a refusal is an oracle on hidden row counts:
at most one bit per call and 6 per run, unbounded across runs; every probe leaves an audit row with its estimate; reveals planner statistics, never row contents or document text.
Per-user roles beat
one shared gateway role because the database still holds with the parser off, at the cost of a fresh
connection per call. A write or denial ends the run with a fixed refusal, so the model cannot probe by
rephrasing. **Audit before execute:** each call commits a `started` row before it runs; if the
audit write fails, the tool does not run and the API returns 503.

**What breaks first at 10x.** Not data volume: on 30,000 orders, queries took p50 12.7–16.0 ms through all
five layers, the cost estimate adding about 1 ms per call (`docs/evidence/agent-sql-10x.json`). The first
measured break is the cost limit. It is calibrated for the 1x deployment and must be recalibrated with
`scripts.sql_cost_calibration` when the data scale changes: at 10x it would refuse a legitimate read,
`lateral_count_per_order_top10` (371,250 at 10x), and the 10x calibration gives a limit of 10,000,000. The
expected next break, not measured, is the per-user role model: about 2,400 roles with no connection pooling
across users.

**Failing halfway.** Killed mid-run and reconciled, interrupted calls were marked `aborted`, each ran at
most once, and business tables did not change (`docs/evidence/agent-kill.json`). Queries are read-only, so
re-running is safe.

**Proving it is correct.** Each layer is tested with the others off; the database alone stops every write,
DDL and stacked statement tried. The parser rejects 87 state-changing statements across 33 families and
allows 34 legitimate reads. The query the cost layer refuses and its single-read rewrite return exactly the
same rows for two users, with both `EXCEPT ALL` directions empty (`agent/tests/test_cost_guard.py`). Ten live cases, including prompt injection planted in a customer notes field,
scored 1.0 with 0 changed tables in every baseline run and in PR #7.

## 4. Known limitations

- The 4 TB design and costs exist only on paper, the full leak sweep (1,709 s) runs only locally, and the
  judge and both labellers share a model family, with no human labels yet.
- Retrieval rules allow one question, which build variance alone can reach. q-single-004 is never answered.
