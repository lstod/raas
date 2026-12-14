"""Round 4's `ef_search` driver: pre-registration, verify, the read-only guard, recall and plan checks, calibration
and windows, the bar, the paid stage and the report (spec AC-4 to AC-12, AC-15)."""

from __future__ import annotations

import io
import json
import shutil
import subprocess
from pathlib import Path
from urllib.parse import urlsplit

import pytest

from app import config
from eval.common import load_questions
from eval.retrieval import metrics as eval_metrics
from scripts import loadgate
from scripts import r3_ab as r3
from scripts import r4_efsearch as r4

QUESTIONS = load_questions(config.ROOT / r4.QUESTIONS_REL)
SERVER = {"settings": {"jit": "off"}, "pgvector_default_version": "0.8.0", "pgvector_installed": "0.8.0",
          "hnsw_session_defaults": {"hnsw.ef_search": "40"}}
TREES = {rel: {"files": 3, "sha256": "t" * 64} for rel in r4.SOURCE_TREES.values()}
CONFIG_TEXT = "retrieval:\n  top_k: 8\n  vector:\n    ef_search: 100          # hnsw.ef_search\n"


# --- fakes -----------------------------------------------------------------------------------------------------
class FakeCatalog:
    server_value = SERVER
    watch_override: dict = {}

    def __init__(self, ctx):
        self.ctx = ctx
        self.statements: list = []

    def build_facts(self, name):
        scale = name.split("_")[3]
        return {**r4.EXPECTED[scale], "column_dim": r4.COLUMN_DIM, "embedder": r4.EMBEDDER,
                "reloptions": r4.RELOPTIONS, "migration": r4.MIGRATION, **self.watch_facts(name)}

    def watch_facts(self, name):
        return {"writes": {"ins_upd_del": 10, "hot_upd": 0}, "relfilenode": 7, "chunk_pairs_sha256": f"p-{name}",
                **self.watch_override.get(name, {})}

    def server(self, probe_db):
        return self.server_value

    def autovacuum_active(self, names):
        return []


def git(root: Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=root, check=True, capture_output=True, text=True).stdout.strip()


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """A git repo on `r4-efsearch` with an `origin`, the frozen files, and fakes for the catalog and the trees."""
    remote, root = tmp_path / "remote.git", tmp_path / "wt"
    subprocess.run(["git", "init", "-q", "--bare", str(remote)], check=True)
    root.mkdir()
    git(root, "init", "-q", "-b", "main")
    git(root, "config", "user.email", "t@example.com")
    git(root, "config", "user.name", "t")
    (root / "frozen.txt").write_text("frozen\n")
    (root / "config").mkdir()
    (root / "config/deployment.yaml").write_text(CONFIG_TEXT)
    (root / "eval").mkdir()
    shutil.copy(config.ROOT / r4.QUESTIONS_REL, root / r4.QUESTIONS_REL)
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", "base")
    git(root, "remote", "add", "origin", str(remote))
    git(root, "push", "-q", "origin", "main")
    git(root, "fetch", "-q", "origin")
    git(root, "checkout", "-q", "-b", r4.BRANCH)
    monkeypatch.setattr(r4, "FROZEN_PATHS", ("frozen.txt", "config/deployment.yaml", r4.QUESTIONS_REL))
    monkeypatch.setattr(r4, "tree_facts", lambda ctx: json.loads(json.dumps(TREES)))
    monkeypatch.setattr(FakeCatalog, "watch_override", {})
    monkeypatch.setattr(FakeCatalog, "server_value", SERVER)
    ctx = r4.Ctx(root=root, brain=tmp_path, catalog_factory=FakeCatalog, remote_tag=lambda r: r4.rev(r, r4.TAG),
                 out=io.StringIO(), lock_dir=tmp_path / "locks")
    return ctx


def tag_prereg(ctx) -> None:
    assert r4.main(["preregister"], ctx) == 0
    git(ctx.root, "add", r4.EVIDENCE_REL)
    git(ctx.root, "commit", "-q", "-m", "prereg")
    git(ctx.root, "tag", r4.TAG)


def said(ctx) -> str:
    return ctx.out.getvalue()


# --- pre-registration and verify -------------------------------------------------------------------------------
def test_preregister_writes_the_block_and_verify_passes_after_the_tag(repo):
    tag_prereg(repo)
    data = json.loads((repo.root / r4.EVIDENCE_REL).read_text())
    block = data["preregistration"]
    assert data["prereg_sha256"] == r4.block_sha256(block)
    for key in ("cells", "databases", "source_trees", "server", "bar", "paid", "orders", "calibration", "thresholds",
                "frozen_paths", "disclosures", "round3_reference", "ledger_usd_at_prereg"):
        assert key in block, key
    assert set(block["databases"]) == {r4.build_name(s, n) for s, n in r4.all_builds()}
    assert block["bar"]["T1"]["min_q"] == 6 and block["bar"]["T4"]["max_p95_ms"] == 165.0
    assert block["orders"]["window"] == {str(k): v for k, v in r4.WINDOW_ORDER.items()} or \
        block["orders"]["window"] == r4.WINDOW_ORDER
    assert git(repo.root, "diff", "--name-only", f"{r4.TAG}^", r4.TAG) == r4.EVIDENCE_REL
    assert r4.main(["verify"], repo) == 0


def test_preregister_refuses_a_dirty_tree_an_existing_tag_or_another_branch(repo):
    (repo.root / "frozen.txt").write_text("changed\n")
    assert r4.main(["preregister"], repo) == 2 and "dirty_tree" in said(repo)
    git(repo.root, "checkout", "-q", "frozen.txt")
    git(repo.root, "tag", r4.TAG)
    assert r4.main(["preregister"], repo) == 2 and "tag_exists" in said(repo)
    git(repo.root, "tag", "-d", r4.TAG)
    git(repo.root, "checkout", "-q", "-b", "other")
    assert r4.main(["preregister"], repo) == 2 and "branch" in said(repo)


def test_preregister_refuses_a_build_that_differs_from_expected(repo, monkeypatch):
    real = FakeCatalog.build_facts
    monkeypatch.setattr(FakeCatalog, "build_facts", lambda self, name: {**real(self, name), "chunks": 1})
    assert r4.main(["preregister"], repo) == 2 and "build_mismatch" in said(repo)


def test_verify_fails_on_an_edited_block_or_frozen_path(repo):
    tag_prereg(repo)
    path = repo.root / r4.EVIDENCE_REL
    data = json.loads(path.read_text())
    data["preregistration"]["bar"]["T1"]["min_q"] = 5
    path.write_text(json.dumps(data))
    assert r4.main(["verify"], repo) == 1 and "prereg_sha256" in said(repo)
    git(repo.root, "checkout", "-q", r4.EVIDENCE_REL)
    (repo.root / "frozen.txt").write_text("edited\n")
    assert r4.main(["verify"], repo) == 1 and "frozen path frozen.txt" in said(repo)


def test_verify_refuses_measuring_before_the_tag_is_pushed(repo):
    tag_prereg(repo)
    repo.remote_tag = lambda root: ""
    assert r4.main(["recall", "10x", "1"], repo) == 1 and "push the tag" in said(repo)


def test_verify_config_exception_allows_only_the_winner_value_after_an_overall_pass(repo, monkeypatch):
    tag_prereg(repo)
    monkeypatch.setattr(r4, "record_problems", lambda data: [])
    path = repo.root / r4.EVIDENCE_REL
    data = json.loads(path.read_text())
    data.update(bar={"winner": 400}, overall={"result": "pass"})
    path.write_text(json.dumps(data))
    cfg = repo.root / "config/deployment.yaml"
    cfg.write_text(CONFIG_TEXT.replace("ef_search: 100", "ef_search: 400"))
    git(repo.root, "commit", "-q", "-am", "ship 400")
    assert any("config/deployment.yaml" in p for p in r4.verify_problems(repo, json.loads(path.read_text()), False))
    git(repo.root, "checkout", "-q", "-b", r4.SHIP_BRANCH)
    assert r4.verify_problems(repo, json.loads(path.read_text()), remote=False) == []
    cfg.write_text(CONFIG_TEXT.replace("ef_search: 100", "ef_search: 800"))
    git(repo.root, "commit", "-q", "-am", "ship 800")
    assert any("config/deployment.yaml" in p for p in r4.verify_problems(repo, json.loads(path.read_text()), False))


def test_manifest_matches_the_block_and_stops_on_a_write(repo):
    tag_prereg(repo)
    ev = r4.load_evidence(repo)
    assert r4.manifest_check(repo, ev, "after_recall")["ok"]
    FakeCatalog.watch_override = {"raas_r3_a_1x_2": {"writes": {"ins_upd_del": 11, "hot_upd": 0}}}
    with pytest.raises(r4.Stop, match="raas_r3_a_1x_2.writes"):
        r4.manifest_check(repo, ev, "after_windows")


# --- read-only guard -------------------------------------------------------------------------------------------
class RawConn:
    def __init__(self):
        self.sent = []

    def execute(self, query, params=None, **kw):
        self.sent.append(query)
        return self

    def close(self):
        pass


@pytest.mark.parametrize("database", ["raas_r3_a_1x_1", "raas_r3_b_10x_2", "raas", "raas_test_app_r4"])
@pytest.mark.parametrize("sql", [
    "CREATE TABLE t (x int)", "INSERT INTO chunks VALUES (1)", "UPDATE chunks SET text = ''", "DELETE FROM chunks",
    "DROP DATABASE raas_r3_a_1x_1", "ALTER TABLE chunks ADD COLUMN y int", "TRUNCATE chunks", "VACUUM chunks",
    "ANALYZE chunks", "REINDEX INDEX chunks_embedding", "LOAD 'vector'", "COPY chunks TO STDOUT",
    "EXPLAIN ANALYZE DELETE FROM chunks", "WITH d AS (DELETE FROM chunks RETURNING 1) SELECT * FROM d",
    "SELECT * INTO newtable FROM chunks", "SELECT pg_terminate_backend(1)", "SELECT set_config('a.b', '1', false)",
    "SELECT nextval('s')", "GRANT SELECT ON chunks TO public", "SELECT 1; DELETE FROM chunks",
    "SELECT * FROM chunks FOR UPDATE", "SELECT * FROM chunks FOR NO KEY UPDATE", "SELECT id FROM chunks FOR SHARE",
])
def test_readonly_connection_refuses_every_change_on_every_database(database, sql):
    raw = RawConn()
    conn = r4.ReadOnlyConnection(raw, database)
    with pytest.raises(r4.ProtectedTarget):
        conn.execute(sql)
    assert raw.sent == []


@pytest.mark.parametrize("sql", [
    "SELECT count(*) FROM chunks", "VALUES (1)", "SHOW hnsw.ef_search", "SET plan_cache_mode = force_custom_plan",
    "SET LOCAL hnsw.ef_search = 400", "SET LOCAL enable_indexscan = off", "BEGIN", "COMMIT",
    "EXPLAIN (FORMAT JSON) SELECT 1", "SELECT NULL::vector", "SELECT 'insert into x' AS s",
    "SELECT 1;", "SELECT 'a;b' AS s", "SELECT 'for update' AS s",
])
def test_readonly_connection_admits_reads_settings_and_transactions(sql):
    raw = RawConn()
    r4.ReadOnlyConnection(raw, "raas_r3_a_10x_1").execute(sql)
    assert raw.sent == [sql]


def test_readonly_connection_refuses_writes_on_a_real_connection(app_index):
    name = urlsplit(app_index.url).path.lstrip("/")
    with r4.readonly_connect(name) as conn:
        assert conn.execute("SELECT count(*) FROM chunks").fetchone()[0] > 0
        for sql in ("CREATE TABLE r4_probe (x int)", "INSERT INTO index_cursors VALUES ('x', 'y')"):
            with pytest.raises(r4.ProtectedTarget):
                conn.execute(sql)
        with conn.cursor() as cur, pytest.raises(r4.ProtectedTarget):
            cur.execute("DELETE FROM chunks")


# --- children on the test index (hash embedder; never a measured build) ---------------------------------------------
@pytest.fixture
def own_config(monkeypatch):
    cfg = json.loads(json.dumps(config.load()))
    monkeypatch.setattr(config, "load", lambda: cfg)
    return cfg


@pytest.mark.parametrize("cell, ef, scan", [("100", "100", "on"), ("400", "400", "on"), ("exact", "100", "off")])
def test_recall_child_reads_the_effective_settings_of_each_cell(app_index, hash_query_embedder, own_config, monkeypatch,
                                                                 tmp_path, capsys, cell, ef, scan):
    from app import retrieval

    monkeypatch.setitem(r4.SOURCES, "1x", str(app_index.source))
    name = urlsplit(app_index.url).path.lstrip("/")
    original = retrieval._vector_settings
    assert r4.child_recall(cell, name, "1x", str(tmp_path / "out.json")) == 0
    assert retrieval._vector_settings is original
    data = json.loads((tmp_path / "out.json").read_text())
    assert data["effective_settings"] == [{"enable_indexscan": scan, "hnsw.ef_search": ef,
                                           "hnsw.iterative_scan": "relaxed_order"}]
    assert data["second_hop"] is True and data["vector_generic_plans"] == 0
    assert len(data["calls"]) == r4.QUESTIONS_N and "ms" not in data["questions"][0]
    assert r4.effective_problems(cell, data["effective_settings"], data["plan_check"]) == []
    if cell == "exact":
        assert data["plan_check"]["first"]["n_hnsw"] == 0 and data["search_used"] == "exact_by_planner"
    rec = r4.recall_record_figures(data, QUESTIONS)
    assert rec["n_search_calls"] == r4.QUESTIONS_N and rec["paraphrase"]["n"] == 20


def test_worker_serves_passes_on_a_readonly_connection(app_index, hash_query_embedder, own_config):
    from app import retrieval
    from app import second_hop as hop

    name = urlsplit(app_index.url).path.lstrip("/")
    with r4.set_cell("200", retrieval):
        server = r3.WorkerServer("200", lambda: r4.readonly_connect(name), hop.search, QUESTIONS[:12],
                                 str(app_index.source), r3.shipped_lexeme_sql(retrieval, config))
        assert "relfilenode" in server.handle({"cmd": "open"})
        assert isinstance(server.conn, r4.ReadOnlyConnection)
        server.handle({"cmd": "warmup"})
        assert len(server.handle({"cmd": "pass"})["calls"]) == 12
        assert server.handle({"cmd": "stats"})["generic_plans"] == 0
        server.handle({"cmd": "close"})
    assert own_config["retrieval"]["vector"]["ef_search"] == 200


def child_process_env() -> dict:
    import os

    return {**os.environ, "RAAS_EMBEDDING_MODEL": "hash", "HF_HUB_OFFLINE": "1"}


def test_worker_child_process_serves_the_line_protocol(app_index):
    import sys

    name = urlsplit(app_index.url).path.lstrip("/")
    w = r3.ProcWorker([sys.executable, "-m", "scripts.r4_efsearch", "_worker", "--cell", "exact", "--database", name,
                       "--scale", "1x"], config.ROOT, child_process_env())
    try:
        assert "relfilenode" in w.request({"cmd": "open"})
        assert len(w.request({"cmd": "pass"})["calls"]) == r4.QUESTIONS_N
        assert w.request({"cmd": "stats"})["generic_plans"] == 0
    finally:
        w.close()
    assert w.proc.returncode == 0


def test_recall_child_process_writes_its_output(app_index, tmp_path):
    import sys

    name = urlsplit(app_index.url).path.lstrip("/")
    out = tmp_path / "recall.json"
    res = subprocess.run([sys.executable, "-m", "scripts.r4_efsearch", "_recall", "--cell", "800", "--database", name,
                          "--scale", "1x", "--out", str(out)], cwd=config.ROOT, env=child_process_env(),
                         capture_output=True, text=True)
    assert res.returncode == 0, res.stderr[-2000:]
    line = r3.last_json(res.stdout)
    assert line["cell"] == "800" and line["effective_settings"][0]["hnsw.ef_search"] == "800"
    assert json.loads(out.read_text())["n_explained"] > 0


# --- recall driver ---------------------------------------------------------------------------------------------
def fake_rows(hit_ids: set[str], leak: bool = False) -> list[dict]:
    rows = []
    for q in QUESTIONS:
        gold = list(q.get("gold_docs") or [])
        got = gold if q["id"] in hit_ids else []
        rows.append({"question_id": q["id"], "category": q.get("category"), "tier": q.get("tier"),
                     "hard_kind": q.get("hard_kind"), "asker": q["asker"],
                     "expect_refusal": bool(q.get("expect_refusal")),
                     "gold_docs": gold, "retrieved_doc_ids": got, "retrieved_chunk_ids": [f"c-{d}" for d in got],
                     "fully_recalled": bool(not q.get("expect_refusal") and gold and q["id"] in hit_ids),
                     "any_gold": bool(got), "first_gold_rank": 1 if got and not q.get("expect_refusal") else None,
                     "stale": False, "leaked_doc_ids": ["LEAK"] if leak and q is QUESTIONS[0] else [], "ms": 1.0})
    return rows


def fake_recall_output(cell: str, n_hit: int = 50, n_exact: int = 0, ef: str | None = None, generic: int = 0) -> dict:
    hit = {q["id"] for q in QUESTIONS if q.get("gold_docs") and not q.get("expect_refusal")}
    hit = set(sorted(hit)[:n_hit])
    rows = fake_rows(hit)
    exact = cell == "exact"
    pc = {h: {"n_hnsw": 0 if exact else r4.QUESTIONS_N - n_exact, "n_exact": r4.QUESTIONS_N if exact else n_exact}
          for h in ("first", "second")}
    return {"mode": "hybrid", "k": 8, "second_hop": True, "n_questions": len(rows), "metrics": eval_metrics(rows),
            "questions": r3.strip_timing(rows), "vector_generic_plans": generic, "cell": cell,
            "ef_search": r4.ef_value(cell), "calls": [{"vector_rows": [40, 40], "fired": True}] * r4.QUESTIONS_N,
            "plan_check": pc, "search_used": r3.search_used(pc),
            "effective_settings": [{"enable_indexscan": "off" if exact else "on",
                                    "hnsw.ef_search": ef or str(r4.ef_value(cell)),
                                    "hnsw.iterative_scan": "relaxed_order"}], "n_explained": 180}


def recall_runner(seen: list, **overrides):
    def run(cmd, env, cwd):
        cell, out = cmd[cmd.index("--cell") + 1], cmd[cmd.index("--out") + 1]
        seen.append((cell, env["DATABASE_URL"].rsplit("/", 1)[-1]))
        Path(out).write_text(json.dumps(fake_recall_output(cell, **overrides.get(cell, {}))))
        return subprocess.CompletedProcess(cmd, 0, "{}", "")
    return run


def test_recall_runs_the_cells_in_order_and_records_every_field(repo):
    tag_prereg(repo)
    seen: list = []
    repo.runner = recall_runner(seen)
    assert r4.main(["recall", "10x", "2"], repo) == 0
    assert [c for c, _ in seen] == [r4.LETTERS[L] for L in r4.RECALL_ORDER[2]]
    assert {d for _, d in seen} == {"raas_r3_a_10x_2"}
    data = json.loads((repo.root / r4.EVIDENCE_REL).read_text())
    rec = data["recall"]["10x_2"]["400"]
    for key in ("fully_recalled", "hard", "normal", "paraphrase", "of", "mean_recall_at_8", "mrr", "by_category",
                "leaks", "plan_check", "search_used", "short_vector_calls", "second_hop_fired", "effective_settings",
                "sha256", "per_question", "vector_generic_plans"):
        assert key in rec, key
    assert rec["of"]["R"] == 74 and rec["paraphrase"]["n"] == 20 and rec["fully_recalled"] == 50
    assert r4.main(["verify"], repo) == 0, said(repo)
    (repo.root / rec["path"]).write_text("{}")
    assert r4.main(["verify"], repo) == 1


def test_recall_stops_on_a_wrong_effective_setting_or_a_generic_plan(repo):
    tag_prereg(repo)
    repo.runner = recall_runner([], **{"200": {"ef": "100"}})
    assert r4.main(["recall", "1x", "1"], repo) == 3 and "hnsw.ef_search 100 != 200" in said(repo)
    repo.runner = recall_runner([], **{"400": {"generic": 2}})
    assert r4.main(["recall", "1x", "2"], repo) == 3 and "vector_generic_plans" in said(repo)


def test_a_stopped_recall_record_is_kept_apart_and_the_cell_reruns(repo):
    tag_prereg(repo)
    repo.runner = recall_runner([], **{"200": {"ef": "100"}})
    assert r4.main(["recall", "1x", "1"], repo) == 3
    data = json.loads((repo.root / r4.EVIDENCE_REL).read_text())
    assert set(data["recall"]["1x_1"]) == {"100"}
    assert [(s["key"], s["cell"]) for s in data["recall_stopped"]] == [("1x_1", "200")]
    seen: list = []
    repo.runner = recall_runner(seen)
    assert r4.main(["recall", "1x", "1"], repo) == 0
    assert [c for c, _ in seen] == ["200", "400", "800", "exact"]
    assert r4.main(["verify"], repo) == 0, said(repo)


def test_verify_checks_effective_settings_and_recall_order(repo):
    tag_prereg(repo)
    repo.runner = recall_runner([])
    assert r4.main(["recall", "10x", "1"], repo) == 0
    path = repo.root / r4.EVIDENCE_REL
    data = json.loads(path.read_text())
    data["recall"]["10x_1"]["400"]["effective_settings"][0]["hnsw.ef_search"] = "100"
    assert "recall.10x_1.400: effective hnsw.ef_search 100 != 400" in r4.record_problems(data)
    data = json.loads(path.read_text())
    data["recall"]["10x_1"]["400"]["started_ns"] = 1
    assert "recall.10x_1 ran in order CABDX, not RECALL_ORDER" in r4.record_problems(data)


def test_recall_stops_when_a_server_setting_changed(repo):
    tag_prereg(repo)
    FakeCatalog.server_value = {**SERVER, "settings": {"jit": "on"}}
    repo.runner = recall_runner([])
    assert r4.main(["recall", "1x", "1"], repo) == 3 and "server_settings" in said(repo)


def test_effective_problems_name_each_wrong_setting():
    ok = [{"enable_indexscan": "on", "hnsw.ef_search": "800", "hnsw.iterative_scan": "relaxed_order"}]
    pc = {h: {"n_hnsw": 90, "n_exact": 0} for h in ("first", "second")}
    assert r4.effective_problems("800", ok, pc) == []
    assert r4.effective_problems("400", ok, pc) == ["effective hnsw.ef_search 800 != 400"]
    assert r4.effective_problems("exact", [{**ok[0], "hnsw.ef_search": "100"}], pc) == [
        "effective enable_indexscan on != off", "exact cell n_hnsw_first 90", "exact cell n_hnsw_second 90"]
    assert r4.effective_problems("200", [], pc) == ["no effective settings read"]


def test_non_hnsw_cells_are_labelled():
    assert r4.cell_label("400", "exact_by_planner") == "non-HNSW cell: exact_by_planner"
    assert r4.cell_label("200", "hnsw") is None and r4.cell_label("exact", "exact_by_planner") is None


# --- calibration and windows -------------------------------------------------------------------------------------
class FakeWorker:
    def __init__(self, log: list, letter: str, ms: float, generic: int = 0):
        self.log, self.letter, self.ms, self.generic = log, letter, ms, generic

    def request(self, msg):
        self.log.append((self.letter, msg["cmd"]))
        state = {"relfilenode": 7, "table_stats": {k: 0 for k in r3.AUTOVACUUM_FIELDS}}
        if msg["cmd"] == "open":
            return state
        if msg["cmd"] == "pass":
            return {"calls": [{"q": i, "ms": self.ms + i / 100, "fired": i % 3 == 0, "n_added": 0, "docs": []}
                              for i in range(r4.QUESTIONS_N)]}
        if msg["cmd"] == "stats":
            return {"generic_plans": self.generic, **state}
        return {}

    def close(self):
        self.log.append((self.letter, "close"))


class FakeTruth:
    def can_open(self, user, doc):
        return True


def window_ctx(repo, log: list, loads, ms: dict | None = None, generic: int = 0):
    ms = ms or {"100": 60.0, "200": 70.0, "400": 90.0, "800": 120.0, "exact": 300.0}
    it = iter(loads)
    last = [loads[-1]]

    def loadavg():
        last[0] = next(it, last[0])
        return (last[0], last[0], last[0])

    repo.loadavg = loadavg
    repo.foreign = lambda: 20.0
    repo.busy = lambda: []
    repo.power = lambda: {"source": "Battery Power", "percent": 80, "at": "t"}
    repo.truth_factory = lambda scale: FakeTruth()
    repo.worker_factory = lambda ctx, cell, database, scale: FakeWorker(log, r4.LETTER_OF[cell], ms[cell], generic)
    return repo


def recall_meta(cell: str, n: int) -> dict:
    letter = r4.LETTER_OF[cell]
    return {"letter": letter, "started_ns": r4.RECALL_ORDER[n].index(letter) + 1,
            "effective_settings": fake_recall_output(cell)["effective_settings"]}


def done_recall(repo, **cells_overrides):
    ev = r4.load_evidence(repo)
    for s, n in r4.all_builds():
        for cell in r4.CELLS:
            rec = r4.recall_record_figures(fake_recall_output(cell, **cells_overrides.get(cell, {})), QUESTIONS)
            ev.data.setdefault("recall", {}).setdefault(r4.key_of(s, n), {})[cell] = {
                **rec, "plan_check": fake_recall_output(cell)["plan_check"], "cell_label": None,
                "search_used": "hnsw", **recall_meta(cell, n)}
    ev.data["manifest"] = [{"label": "after_recall", "ok": True}]
    ev.save()


def test_latency_before_calibrate_is_refused(repo):
    tag_prereg(repo)
    assert r4.main(["latency", "10x", "1"], repo) == 2 and "out_of_order: calibrate first" in said(repo)


def test_calibrate_records_load_only_and_the_design(repo, monkeypatch):
    tag_prereg(repo)
    monkeypatch.setattr(r4, "recall_recount", lambda ctx, data: [])
    done_recall(repo)
    log: list = []
    window_ctx(repo, log, [1.0, 1.0, 3.0])
    assert r4.main(["calibrate"], repo) == 0
    cal = json.loads((repo.root / r4.EVIDENCE_REL).read_text())["calibration"]
    assert cal["design"] == "A" and cal["A"]["own_load"] == 2.0 and cal["A"]["allowance"] == 2.2
    assert r4.calibration_problem({"calibration": cal}) is None
    assert [L for L, c in log if c == "pass"] == list(r4.WINDOW_ORDER[1].replace(" ", ""))
    assert "p95" not in json.dumps(cal)


def test_calibrate_chooses_design_b_when_own_load_exceeds_the_cap():
    assert r4.design_for(4.5) == "A" and r4.design_for(4.6) == "B"
    assert r3.calibration_allowance([4.6]) == 5.0


def test_latency_window_runs_the_latin_square_and_records_each_cell(repo, monkeypatch):
    tag_prereg(repo)
    monkeypatch.setattr(r4, "recall_recount", lambda ctx, data: [])
    done_recall(repo)
    log: list = []
    window_ctx(repo, log, [1.0])
    assert r4.main(["calibrate"], repo) == 0
    log.clear()
    assert r4.main(["latency", "10x", "1"], repo) == 0
    rec = json.loads((repo.root / r4.EVIDENCE_REL).read_text())["latency"]["10x_1"]
    assert rec["status"] == "valid" and rec["order"] == r4.WINDOW_ORDER[1]
    assert [L for L, c in log if c == "pass"] == list(r4.WINDOW_ORDER[1].replace(" ", ""))
    assert [L for L, c in log if c == "open"] == list("ABCDX")
    assert all(rec["cells"][c]["n_calls"] == 450 for c in r4.CELLS)
    assert rec["p95_diff_ms"]["400"] == round(rec["cells"]["400"]["p95_ms"] - rec["cells"]["100"]["p95_ms"], 3)
    assert rec["power"]["open"]["source"] == "Battery Power"
    assert r4.latency_recount(repo, {"latency": {"10x_1": rec}}) == []
    assert r4.main(["latency", "1x", "1"], repo) == 2 and "10x_2 first" in said(repo)


def test_an_unconfirmed_10x_window_stops_for_a_ruling(repo, monkeypatch):
    tag_prereg(repo)
    monkeypatch.setattr(r4, "recall_recount", lambda ctx, data: [])
    done_recall(repo)
    log: list = []
    window_ctx(repo, log, [1.0])
    assert r4.main(["calibrate"], repo) == 0
    window_ctx(repo, log, [1.0], generic=1)
    assert r4.main(["latency", "10x", "1"], repo) == 3 and "unconfirmed_10x" in said(repo)
    rec = json.loads((repo.root / r4.EVIDENCE_REL).read_text())["latency"]["10x_1"]
    assert rec["status"] == "unconfirmed" and rec["attempts"] == r4.THRESHOLDS.attempts


def test_exact_order_is_round_3s_pass_order_with_exact_for_b():
    assert r4.EXACT_ORDER == {1: "AXXAAXXAAX", 2: "XAAXXAAXXA", 3: "AXXAAXXAAX"}


def test_design_b_exact_windows_time_100_against_exact(repo, monkeypatch):
    tag_prereg(repo)
    monkeypatch.setattr(r4, "recall_recount", lambda ctx, data: [])
    monkeypatch.setattr(r4, "latency_recount", lambda ctx, data: [])
    done_recall(repo)
    ev = r4.load_evidence(repo)
    ev.data["calibration"] = {"design": "B", "B": {"allowance": 2.1}}
    ev.data["latency"] = {r4.key_of(s, n): {"build": n, "order": r4.WINDOW_ORDER_B[n], "status": "valid",
                                            "cells": {}} for s, n in r4.PAIR_ORDER}
    ev.save()
    log: list = []
    window_ctx(repo, log, [1.0])
    assert r4.main(["latency", "10x", "1", "--exact"], repo) == 0, said(repo)
    rec = json.loads((repo.root / r4.EVIDENCE_REL).read_text())["latency"]["exact-10x_1"]
    assert [L for L, c in log if c == "open"] == ["A", "X"]
    assert [L for L, c in log if c == "pass"] == list(r4.EXACT_ORDER[1])
    assert set(rec["cells"]) == {"100", "exact"} and rec["order"] == "AXXAAXXAAX"
    assert "statement_counts" in rec["cells"]["exact"]
    assert r4.main(["verify"], repo) == 0, said(repo)
    data = json.loads((repo.root / r4.EVIDENCE_REL).read_text())
    data["latency"]["exact-10x_1"]["order"] = r3.PASS_ORDER[1]
    assert "latency.exact-10x_1 order 'ABBAABBAAB' != 'AXXAAXXAAX'" in r4.record_problems(data)


def test_window_invalid_reasons():
    st = {"relfilenode": 7, "table_stats": {k: 0 for k in r3.AUTOVACUUM_FIELDS}}
    ok = {"start": {"A": st, "X": st}, "end": {"A": {**st, "generic_plans": 0}, "X": {**st, "generic_plans": 0}}}
    assert r4.window_invalid(ok) is None
    assert r4.window_invalid({**ok, "end": {**ok["end"], "X": {**st, "generic_plans": 1}}}) == "generic_plans"
    assert r4.window_invalid({**ok, "end": {**ok["end"], "A": {**st, "relfilenode": 8, "generic_plans": 0}}}) == \
        "relfilenode"


# --- the bar -----------------------------------------------------------------------------------------------------
def bar_data(q10: dict, p10: dict, r=None, leaks=0, n_exact=None, unconfirmed=False) -> dict:
    r = r or {}
    n_exact = n_exact or {}
    data: dict = {"recall": {}, "latency": {}}
    for s, n in r4.all_builds():
        key = r4.key_of(s, n)
        data["recall"][key] = {}
        for cell in r4.CELLS:
            ne = n_exact.get(cell, 0) if s == "1x" else 0
            plan = ({h: {"n_hnsw": 0, "n_exact": 90} for h in ("first", "second")} if cell == "exact" else
                    {h: {"n_hnsw": 90 - ne, "n_exact": ne} for h in ("first", "second")})
            data["recall"][key][cell] = {**recall_meta(cell, n),
                "fully_recalled": r.get(cell, 50), "hard": 20, "normal": 30,
                "paraphrase": {"fully_recalled": q10.get(cell, 3) if s == "10x" else 8},
                "leaks": leaks if (cell, key) == ("exact", "1x_1") else 0,
                "plan_check": plan,
                "cell_label": "non-HNSW cell: mixed" if ne else None}
        data["latency"][key] = {"build": n, "order": r4.WINDOW_ORDER[n],
                                "status": "unconfirmed" if unconfirmed and key == "10x_2" else "valid",
                                "cells": {c: {"p95_ms": p10.get(c, 60.0), "served_leaks": 0} for c in r4.CELLS},
                                "p95_diff_ms": {c: p10.get(c, 60.0) - p10.get("100", 60.0) for c in r4.CELLS}}
    return data


def test_bar_matches_the_spec_example():
    data = bar_data({"100": 3, "200": 4, "400": 6, "800": 7}, {"400": 120.0, "800": 180.0})
    bar = r4.decide_bar(data)
    assert bar["winner"] == 400 and bar["result"] == "pass"
    assert bar["clauses"]["200"]["T1"]["pass"] is False
    assert bar["clauses"]["800"]["T4"]["pass"] is False and bar["clauses"]["800"]["T1"]["pass"] is True


def test_bar_fails_t2_when_recall_drops_and_t5_on_any_leak():
    bar = r4.decide_bar(bar_data({"400": 6}, {}, r={"400": 49}))
    assert bar["clauses"]["400"]["T2"]["pass"] is False and bar["result"] == "fail"
    bar = r4.decide_bar(bar_data({"400": 6}, {}, leaks=1))
    assert all(bar["clauses"][c]["T5"]["pass"] is False for c in r4.CANDIDATES) and bar["winner"] is None


def test_bar_t4_undecided_makes_the_result_undecided():
    bar = r4.decide_bar(bar_data({"400": 6}, {}, unconfirmed=True))
    assert bar["clauses"]["400"]["T4"]["pass"] is None and bar["result"] == "undecided" and bar["winner"] is None


def test_bar_t6_labels_a_non_hnsw_candidate_and_the_next_one_wins():
    bar = r4.decide_bar(bar_data({"400": 6, "800": 7}, {}, n_exact={"400": 3}))
    assert bar["clauses"]["400"]["T6"]["pass"] is False
    assert bar["clauses"]["400"]["T6"]["labels"] == ["non-HNSW cell: mixed"] and bar["winner"] == 800


def test_bar_t6_needs_every_first_hop_on_hnsw():
    data = bar_data({"400": 6, "800": 7}, {})
    data["recall"]["1x_1"]["400"]["plan_check"]["first"] = {"n_hnsw": 0, "n_exact": 0}
    bar = r4.decide_bar(data)
    assert bar["clauses"]["400"]["T6"]["pass"] is False and bar["winner"] == 800


def test_bar_check_recomputes_the_stored_bar(repo, monkeypatch):
    tag_prereg(repo)
    monkeypatch.setattr(r4, "recall_recount", lambda ctx, data: [])
    monkeypatch.setattr(r4, "latency_recount", lambda ctx, data: [])
    ev = r4.load_evidence(repo)
    full = bar_data({"400": 6}, {})
    for cells in full["recall"].values():
        for cell, rec in cells.items():
            rec.update(fake_recall_output(cell) | {"of": {"R": 74}, "recall_at_k": 0.6, "mean_recall_at_8": 0.7,
                                                   "mrr": 0.5, "by_category": {}, "second_hop_fired": 9,
                                                   "short_vector_calls": {"first": 0, "second": 0},
                                                   "search_used": "hnsw", "fully_recalled": 50, "hard": 20,
                                                   "normal": 30})
    ev.data.update(full, calibration={"design": "A", "A": {"allowance": 2.1}},
                   manifest=[{"label": "after_windows", "ok": True}])
    ev.save()
    assert r4.main(["bar"], repo) == 0 and r4.main(["bar", "--check"], repo) == 0
    data = json.loads((repo.root / r4.EVIDENCE_REL).read_text())
    assert data["bar"]["winner"] == 400
    data["bar"]["winner"] = 200
    (repo.root / r4.EVIDENCE_REL).write_text(json.dumps(data))
    assert r4.main(["bar", "--check"], repo) == 1
    assert r4.main(["verify"], repo) == 1 and "the stored bar does not recompute" in said(repo)


# --- paid --------------------------------------------------------------------------------------------------------
def test_paid_is_refused_unless_the_free_bar_passed(repo, monkeypatch):
    tag_prereg(repo)
    monkeypatch.setattr(r4, "record_problems", lambda data: [])
    ev = r4.load_evidence(repo)
    ev.data["bar"] = {"result": "fail", "winner": None}
    ev.save()
    assert r4.main(["paid"], repo) == 2 and "free_bar_not_pass" in said(repo)


def paid_run(cell: str, n: int, correct: float = 0.8, refused: int = 8) -> dict:
    return {"slot": "x", "cell": cell, "build": n, "run_id": f"r4-{cell}-{n}", "complete": True, "judge_errors": 0,
            "permission_denied": {"n": 8, "refused": refused},
            "metrics": {"judge_correct": {"overall": correct, "n": 90}, "refusal_accuracy": {"overall": 0.9, "n": 90},
                        "judge_faithful": {"overall": 0.95, "n": 90}}}


def paid_data(runs: list[dict], leak: dict | None = None) -> dict:
    data = bar_data({"400": 6}, {})
    data.update(bar={"winner": 400, "result": "pass"},
                paid={"runs": runs, "leak_sweep": leak if leak is not None else
                      {"exit_code": 0, "leaks": 0, "filter_mismatches": 0, "recheck_failures": 0}},
                manifest=[{"label": "after_paid", "ok": True}])
    return data


def test_paid_bar_passes_within_tolerance_and_fails_on_a_must_hold():
    runs = [paid_run("100", n) for n in r4.BUILDS] + [paid_run("400", n, correct=0.79) for n in r4.BUILDS]
    assert r4.decide_paid(paid_data(runs))["result"] == "pass"
    low = [paid_run("100", n) for n in r4.BUILDS] + [paid_run("400", n, correct=0.75) for n in r4.BUILDS]
    assert r4.decide_paid(paid_data(low))["failing"] == ["judge_correct"]
    m2 = runs[:-1] + [paid_run("400", 3, refused=7)]
    assert "M2" in r4.decide_paid(paid_data(m2))["failing"]
    assert "M3" in r4.decide_paid(paid_data(runs, {"exit_code": 1, "leaks": 1}))["failing"]
    bare = [{**r, "metrics": {}} for r in runs]
    assert set(r4.TOLERANCES) <= set(r4.decide_paid(paid_data(bare))["failing"])


def test_paid_runs_in_order_with_spans_and_the_leak_sweep_env(repo, monkeypatch):
    tag_prereg(repo)
    monkeypatch.setattr(r4, "record_problems", lambda data: [])
    monkeypatch.setattr(r4, "recall_recount", lambda ctx, data: [])
    monkeypatch.setattr(r4, "latency_recount", lambda ctx, data: [])
    ev = r4.load_evidence(repo)
    ev.data.update(paid_data([]), paid={})
    ev.data["manifest"] = []
    ev.save()
    calls: list = []
    ledger = repo.root / r4.LEDGER

    def runner(cmd, env, cwd):
        calls.append((cmd, env))
        with ledger.open("a") as fh:
            fh.write(json.dumps({"usd": 0.25}) + "\n")
        if cmd[5] == "_paid":
            run_id = cmd[cmd.index("--run-id") + 1]
            d = repo.root / "runs" / f"eval-{run_id}"
            d.mkdir(parents=True)
            (d / "summary.json").write_text(json.dumps({
                "complete": True, "judge_errors": 0, "usd": 0.25, "permission_denied": {"n": 8, "refused": 8},
                "metrics": {m: {"overall": 0.8, "n": 90} for m in r3.GATE_EVAL_RULES}}))
            (d / "results.jsonl").write_text("")
            return subprocess.CompletedProcess(cmd, 0, "{}", "")
        return subprocess.CompletedProcess(cmd, 0, json.dumps({"leaks": 0, "filter_mismatches": 0,
                                                               "recheck_failures": 0}), "")

    ledger.parent.mkdir(parents=True, exist_ok=True)
    repo.paid_runner = runner
    assert r4.main(["paid"], repo) == 0
    run_ids = [c[c.index("--run-id") + 1] for c, _ in calls if c[5] == "_paid"]
    assert run_ids == ["r4-100-1", "r4-400-1", "r4-400-2", "r4-100-2", "r4-100-3", "r4-400-3"]
    leak_cmd, leak_env = calls[-1]
    assert leak_cmd[5:] == ["_leak", "--cell", "400"]
    assert leak_env["DATABASE_URL"].endswith("/raas_r3_a_1x_1") and leak_env["RAAS_EMBEDDING_MODEL"] == r4.EMBEDDER
    assert len(leak_env["RAAS_TOKEN_SECRET"]) == 64
    data = json.loads((repo.root / r4.EVIDENCE_REL).read_text())
    assert [r["usd"] for r in data["paid"]["runs"]] == [0.25] * 6
    assert data["paid"]["result"] == "pass" and data["overall"]["result"] == "pass"
    assert [m["label"] for m in data["manifest"]] == ["before_paid", "after_paid"]


# --- report ------------------------------------------------------------------------------------------------------
def report_data() -> dict:
    data = bar_data({"100": 3, "200": 4, "400": 6, "800": 7}, {"400": 120.0, "800": 180.0})
    for cells in data["recall"].values():
        for rec in cells.values():
            rec.update(of={"R": 74, "Q": 20}, recall_at_k=50 / 74, mean_recall_at_8=0.7, mrr=0.5, by_category={},
                       second_hop_fired=9, short_vector_calls={"first": 0, "second": 0}, search_used="hnsw")
    for w in data["latency"].values():
        for c in w["cells"].values():
            c["p50_ms"] = 40.0
    data["bar"] = {**r4.decide_bar(data), "reported": r4.reported(data)}
    data.update(prereg_sha256="f" * 64, spend={"total_usd": 0.0}, overall={"result": "fail"})
    return data


def handoff_text(data: dict) -> str:
    return (f"# Round 4\n\n{r4.REPLY_HEADING}\n\nShort answer.\n\n{r4.reviewer_table(data)}\n\n## Figures\n\n"
            f"{r4.figures_block(data)}\n")


def test_report_table_has_every_setting_and_exact_search():
    data = report_data()
    table = r4.reviewer_table(data)
    assert "recall@8 1x" in table and "paraphrase fully recalled 10x" in table and "p95 10x" in table
    for cell in r4.CELLS:
        assert f"| {r4.cell_name(cell)} |" in table
    assert "| ef_search 800 | 50 (0.676) | 50 (0.676) | 8 | 7 | 180.0 | 180.0 |" in table
    assert "`ef_search` tuning (pre-registered)" in r4.readme_row(data)


def test_report_check_handoff_finds_a_changed_figure_or_section():
    data = report_data()
    text = handoff_text(data)
    assert r4.handoff_problems(data, text) == []
    assert r4.handoff_problems(data, text.replace("| 8 | 7 | 180.0 | 180.0 |", "| 8 | 9 | 180.0 | 180.0 |"))
    assert r4.handoff_problems(data, text.replace(r4.REPLY_HEADING, "## Summary"))


def test_report_cli_checks_a_handoff_file(repo, monkeypatch, tmp_path):
    tag_prereg(repo)
    monkeypatch.setattr(r4, "recall_recount", lambda ctx, data: [])
    monkeypatch.setattr(r4, "latency_recount", lambda ctx, data: [])
    ev = r4.load_evidence(repo)
    data = report_data()
    data.pop("prereg_sha256")
    ev.data.update(data)
    ev.save()
    path = tmp_path / "raas-r4.md"
    path.write_text(handoff_text(ev.data))
    assert r4.main(["report", "--check-handoff", str(path)], repo) == 0
    path.write_text(handoff_text(ev.data).replace("Short answer.", "## Other\n"))
    assert r4.main(["report", "--check-handoff", str(path)], repo) == 1


def test_thresholds_add_this_driver_and_keep_round_3s():
    assert set(r3.EXCLUSIVE_PATTERNS) < set(r4.THRESHOLDS.exclusive_patterns)
    assert "scripts.r4_efsearch" in r4.THRESHOLDS.exclusive_patterns
    assert r4.THRESHOLDS.attempts == 10 and r4.THRESHOLDS.max_wait_s == 28800
    assert isinstance(r4.THRESHOLDS, loadgate.Thresholds)
