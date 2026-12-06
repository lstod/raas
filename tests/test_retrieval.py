"""Permission-filtered retrieval: AC-3 (filter in every mode, superseded), AC-4 (each layer alone, no switch)."""

import ast
import inspect
import json
import re

import numpy as np
import pytest
import yaml

from app import config, db, retrieval
from app.embed import HashEmbedder
from app.principals import effective_principals
from app.recheck import recheck
from app.retrieval import Hit, _hydrate, _rank, _search, search_permitted
from corpus.directory import can_open, principals
from scripts.mutate_corpus import doc_files

USERS = [f"u{i:03d}" for i in range(1, 13)]
MODES = ["hybrid", "vector", "keyword"]
QUERIES = [
    "trailer turnaround checklist", "detention charge approvals ahead of peak season",
    "Finance note", "Reference", "cold-chain temperature log retention", "Engineering policies",
]


@pytest.fixture
def conn(app_index, hash_query_embedder):
    with db.connect(app_index.url) as c:
        yield c
        c.rollback()


def source_truth(source, conn) -> dict[str, set[str]]:
    """user -> doc ids openable per the source (corpus.directory), independent of app code."""
    directory = json.loads((source / "directory.json").read_text())
    acl = {}
    for doc_id, connector, path in conn.execute("SELECT doc_id, connector, path FROM documents").fetchall():
        acl[doc_id] = json.loads(doc_files(source, connector, path)[1].read_text())["acl"]
    return {u: {d for d, a in acl.items() if can_open(a, principals(directory, u))} for u in USERS}


def chunk_rows(conn) -> dict[str, tuple[list[str], bool, str]]:
    return {c: (a, s, d) for c, a, s, d in conn.execute("SELECT chunk_id, acl, superseded, doc_id FROM chunks").fetchall()}


# --- AC-3 ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize("mode", MODES)
def test_search_never_returns_a_chunk_outside_the_users_principals(app_index, conn, mode):
    rows = chunk_rows(conn)
    truth = source_truth(app_index.source, conn)
    returned = 0
    for user in USERS:
        mine = set(effective_principals(conn, user))
        for q in QUERIES:
            hits = search_permitted(user, q, 8, mode=mode, conn=conn, source_dir=str(app_index.source))
            returned += len(hits)
            for h in hits:
                acl, superseded, doc_id = rows[h.chunk_id]
                assert mine & set(acl), (user, h.chunk_id)
                assert doc_id in truth[user] and not superseded
    assert returned > 0


def test_users_with_no_access_get_nothing(app_index, conn):
    for mode in MODES:
        assert search_permitted("u010", "Finance note", 8, mode=mode, conn=conn, source_dir=str(app_index.source)) == []
        assert search_permitted("u999", "Finance note", 8, mode=mode, conn=conn, source_dir=str(app_index.source)) == []


@pytest.mark.parametrize("mode", MODES)
def test_superseded_excluded_by_default_and_returned_when_asked(app_index, conn, mode):
    old, new = sorted(app_index.info["superseded"].items())[0]
    title = conn.execute("SELECT title FROM documents WHERE doc_id = %s", (old,)).fetchone()[0]
    user = next(u for u in USERS if old in source_truth(app_index.source, conn)[u])
    src = str(app_index.source)
    default = search_permitted(user, title, 60, mode=mode, conn=conn, source_dir=src)
    assert default and all(not chunk_rows(conn)[h.chunk_id][1] for h in default)
    everything = search_permitted(user, title, 60, mode=mode, exclude_superseded=False, conn=conn, source_dir=src)
    assert old in {h.doc_id for h in everything}


def test_hits_carry_spec_fields_and_are_deterministic(app_index, conn):
    a = search_permitted("u001", "trailer turnaround checklist", conn=conn, source_dir=str(app_index.source))
    b = search_permitted("u001", "trailer turnaround checklist", conn=conn, source_dir=str(app_index.source))
    assert a == b and 0 < len(a) <= config.get("retrieval.top_k")
    h = a[0]
    assert isinstance(h, Hit) and h.chunk_id.startswith(h.doc_id + "#") and h.text and h.title
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", h.effective_date)
    assert [x.score for x in a] == sorted((x.score for x in a), reverse=True)


@pytest.mark.parametrize("query", ["budget & (kestrel | !x) <-> 'quote' \\ :* a:b", "", "the and of", "!!!"])
def test_keyword_query_syntax_from_user_text_is_inert(app_index, conn, query):
    for mode in MODES:
        search_permitted("u001", query, 8, mode=mode, conn=conn, source_dir=str(app_index.source))
    assert retrieval._keyword_ranker(conn, ["u001"], "the and of", 10, True, True) == []


# --- filter before LIMIT ------------------------------------------------------------------------------
DECOY_QUERY = "dock crew trailer turnaround checklist seal verification"


def plant_forbidden_decoys(conn, n=150):
    """n forbidden chunks that match DECOY_QUERY better than anything the users may open (rolled back)."""
    # Distinct vectors near the query: exact duplicates would only link to each other in the HNSW graph.
    rng = np.random.default_rng(11)
    base = HashEmbedder().embed([DECOY_QUERY])[0]
    vecs = [v / np.linalg.norm(v) for v in (base + 0.25 * rng.standard_normal((n, base.size)) / np.sqrt(base.size))]
    text = " ".join([DECOY_QUERY] * 4)
    conn.execute(
        "INSERT INTO documents (doc_id, connector, path, title, content_hash, acl_hash, meta_hash, acl) "
        "VALUES ('SEC-90001', 'sharepoint', 'secret/sec-90001.md', %s, 'x', 'x', 'x', ARRAY['grp-secret-x'])",
        (DECOY_QUERY,),
    )
    with conn.cursor() as cur:
        cur.executemany(
            "INSERT INTO chunks (chunk_id, doc_id, n, title, text, tsv, embedding, chunk_hash, acl) "
            "VALUES (%s, 'SEC-90001', %s, %s, %s, setweight(to_tsvector('english', %s), 'A') || "
            "setweight(to_tsvector('english', %s), 'B'), %s::vector, 'x', ARRAY['grp-secret-x'])",
            [(f"SEC-90001#{i}", i, DECOY_QUERY, text, DECOY_QUERY, text, retrieval._vector_literal(v)) for i, v in enumerate(vecs)],
        )


@pytest.mark.parametrize("seqscan", ["on", "off"])
@pytest.mark.parametrize("mode", ["vector", "keyword"])
def test_filter_applies_before_limit(conn, mode, seqscan):
    plant_forbidden_decoys(conn)
    conn.execute(f"SET LOCAL enable_seqscan = {seqscan}")
    conn.execute(f"SET LOCAL enable_bitmapscan = {seqscan}")
    mine = effective_principals(conn, "u001")
    k = 8
    unfiltered = _rank(conn, mine, DECOY_QUERY, mode, k, acl_filter=False)
    assert len(unfiltered) == k and all(c.startswith("SEC-90001#") for c, _ in unfiltered)
    filtered = _rank(conn, mine, DECOY_QUERY, mode, k)
    rows = chunk_rows(conn)
    assert len(filtered) == k
    assert all(set(rows[c][0]) & set(mine) for c, _ in filtered)


def test_hnsw_filter_needs_iterative_scan_when_decoys_exceed_ef_search(conn):
    """Control for the test above: 150 decoys > ef_search 100, so a plain filtered HNSW scan comes up short."""
    plant_forbidden_decoys(conn)
    conn.execute("SET LOCAL enable_seqscan = off")
    conn.execute("SET LOCAL enable_bitmapscan = off")
    mine = effective_principals(conn, "u001")
    where, params = retrieval.acl_where(mine, True)
    params |= {"qvec": retrieval._vector_literal(HashEmbedder().embed([DECOY_QUERY])[0]), "candidates": 8}
    conn.execute("SET LOCAL hnsw.iterative_scan = off")
    conn.execute("SET LOCAL hnsw.ef_search = 100")
    plain = conn.execute(retrieval.VECTOR_SQL.format(where=where), params).fetchall()
    assert len(plain) < 8
    assert len(_rank(conn, mine, DECOY_QUERY, "vector", 8)) == 8


def test_vector_ranker_uses_hnsw_with_the_filter_inside(conn):
    plant_forbidden_decoys(conn)
    conn.execute("SET LOCAL enable_seqscan = off")
    conn.execute("SET LOCAL enable_bitmapscan = off")
    where, params = retrieval.acl_where(["u001", "grp-all-staff"], True)
    params |= {"qvec": retrieval._vector_literal(HashEmbedder().embed([DECOY_QUERY])[0]), "candidates": 8}
    plan = "\n".join(r[0] for r in conn.execute("EXPLAIN " + retrieval.VECTOR_SQL.format(where=where), params).fetchall())
    assert "chunks_embedding" in plan and "acl" in plan and "Limit" in plan


def test_search_permitted_returns_k_permitted_hits_despite_decoys(app_index, conn):
    plant_forbidden_decoys(conn)
    for mode in MODES:
        hits = search_permitted("u001", DECOY_QUERY, 8, mode=mode, conn=conn, source_dir=str(app_index.source))
        assert len(hits) == 8 and not any(h.doc_id == "SEC-90001" for h in hits)


# --- AC-16: IDF keyword ranker ------------------------------------------------------------------------
RARE_QUERY = "zirconyx plover marsh"


def plant_chunks(conn, doc_id: str, acl: list[str], texts: dict[int, str], title: str = "Field notes"):
    """Chunks of one new document (rolled back with the test's transaction), inserted in the given order."""
    conn.execute(
        "INSERT INTO documents (doc_id, connector, path, title, content_hash, acl_hash, meta_hash, acl) "
        "VALUES (%s, 'sharepoint', %s, %s, 'x', 'x', 'x', %s)",
        (doc_id, f"test/{doc_id.lower()}.md", title, acl),
    )
    vec = retrieval._vector_literal(HashEmbedder().embed([title])[0])
    with conn.cursor() as cur:
        cur.executemany(
            "INSERT INTO chunks (chunk_id, doc_id, n, title, text, tsv, embedding, chunk_hash, acl) "
            "VALUES (%s, %s, %s, %s, %s, setweight(to_tsvector('english', %s), 'A') || "
            "setweight(to_tsvector('english', %s), 'B'), %s::vector, 'x', %s)",
            [(f"{doc_id}#{n}", doc_id, n, title, text, title, text, vec, acl) for n, text in texts.items()],
        )


def plant_rare_term_fixture(conn, user="u001"):
    """12 chunks repeating the common lexemes 20 times each, one chunk with the rare lexeme once."""
    common = {n: " ".join(["plover marsh"] * 20) + " survey" for n in range(12)}
    plant_chunks(conn, "TST-90001", [user], {**common, 12: "zirconyx sighted near the plover hide"})
    return "TST-90001#12"


def ts_rank_cd_order(conn, principals, query, limit):
    """The pre-IDF keyword order: ts_rank_cd DESC, chunk_id over the same permitted matches."""
    where, params = retrieval.acl_where(principals, True)
    params |= {"tsq": retrieval._tsquery(conn, query), "lim": limit}
    sql = (f"SELECT chunk_id FROM chunks WHERE chunks.tsv @@ %(tsq)s::tsquery AND {where} "
           "ORDER BY ts_rank_cd(chunks.tsv, %(tsq)s::tsquery) DESC, chunk_id LIMIT %(lim)s")
    return [r[0] for r in conn.execute(sql, params).fetchall()]


def test_keyword_ranker_returns_nothing_when_no_chunk_is_permitted(conn):
    plant_rare_term_fixture(conn, user="u-nobody")
    rec = RecordingConn(conn)
    assert retrieval._keyword_rows(rec, ["u-other"], RARE_QUERY, 10, True, True) == []
    assert len(rec.calls) == 2  # lexemes, then N/df; N == 0 stops before the ranking query


def test_keyword_rare_lexeme_beats_repeated_common_lexemes(conn):
    rare = plant_rare_term_fixture(conn)
    mine = effective_principals(conn, "u001")
    old = ts_rank_cd_order(conn, mine, RARE_QUERY, 12)
    assert len(old) == 12 and rare not in old and all(c.startswith("TST-90001#") for c in old)
    ranked = retrieval._keyword_ranker(conn, mine, RARE_QUERY, 8, True, True)
    assert ranked[0] == rare
    assert _rank(conn, mine, RARE_QUERY, "keyword", 8)[0][0] == rare


def test_keyword_ranking_ignores_chunks_the_user_cannot_open(conn):
    plant_rare_term_fixture(conn)
    mine = effective_principals(conn, "u001")
    queries = QUERIES + [RARE_QUERY]
    before = {q: retrieval._keyword_rows(conn, mine, q, 40, True, True) for q in queries}
    assert all(before.values())
    lexemes = retrieval._lexemes(conn, RARE_QUERY)
    where, params = retrieval._where(mine, True, False)
    params |= {"tsq": retrieval._or_query(lexemes)}
    params |= {f"lx{i}": retrieval._quote_lexeme(lx) for i, lx in enumerate(lexemes)}
    stats_sql, _ = retrieval._keyword_sql(where, len(lexemes))
    global_before = conn.execute(stats_sql, params).fetchone()
    with conn.transaction(force_rollback=True):
        forbidden = " ".join(["zirconyx"] * 30 + QUERIES)
        assert "grp-secret-x" not in mine
        plant_chunks(conn, "SEC-90002", ["grp-secret-x"], {n: forbidden for n in range(60)})
        after = {q: retrieval._keyword_rows(conn, mine, q, 40, True, True) for q in queries}
        assert after == before
        # Control: counted over every chunk, the rare lexeme is now common and the user's order would change.
        assert conn.execute(stats_sql, params).fetchone() != global_before
        unfiltered = retrieval._keyword_ranker(conn, mine, RARE_QUERY, 500, True, False)
        permitted = [c for c, _, _ in before[RARE_QUERY]]
        assert [c for c in unfiltered if c in set(permitted)] != permitted
    assert retrieval._keyword_rows(conn, mine, RARE_QUERY, 40, True, True) == before[RARE_QUERY]


def test_keyword_equal_scores_fall_to_ts_rank_cd_then_chunk_id(conn):
    query = "zirconyx plover"
    # Same query lexemes in every chunk; #1 repeats them (higher ts_rank_cd); #2 and #0 are identical text.
    plant_chunks(conn, "TST-90002", ["u001"], {
        2: "zirconyx seen by a plover watcher",
        1: "zirconyx plover zirconyx plover zirconyx plover",
        0: "zirconyx seen by a plover watcher",
    })
    mine = effective_principals(conn, "u001")
    rows = retrieval._keyword_rows(conn, mine, query, 10, True, True)
    assert [c for c, _, _ in rows] == ["TST-90002#1", "TST-90002#0", "TST-90002#2"]
    assert len({s for _, s, _ in rows}) == 1
    assert rows[0][2] > rows[1][2] == rows[2][2]
    for _ in range(3):
        assert retrieval._keyword_rows(conn, mine, query, 10, True, True) == rows
        assert _rank(conn, mine, query, "keyword", 10) == _rank(conn, mine, query, "keyword", 10)


class RecordingConn:
    def __init__(self, conn):
        self.conn, self.calls = conn, []

    def execute(self, sql, params=None):
        self.calls.append((sql, params))
        return self.conn.execute(sql, params)


def test_keyword_sql_binds_user_text_as_params(conn):
    query = "o'brien's \\zirconyx & (kestrel | !budget) <-> 'quote' :* a:b"
    mine = effective_principals(conn, "u001")
    rec = RecordingConn(conn)
    retrieval._keyword_ranker(rec, mine, query, 10, True, True)
    lexemes = retrieval._lexemes(conn, query)
    where, _ = retrieval.acl_where(mine, True)
    stats_sql, rank_sql = retrieval._keyword_sql(where, len(lexemes))
    assert [sql for sql, _ in rec.calls] == [retrieval.LEXEMES_SQL, stats_sql, rank_sql]
    for sql in (stats_sql, rank_sql):
        assert "'" not in sql and "\\" not in sql and "<->" not in sql and ":*" not in sql
        assert not any(word in sql for word in ("brien", "zirconyx", "kestrel", "budget", "quot"))
    params = rec.calls[-1][1]
    assert [params[f"lx{i}"] for i in range(len(lexemes))] == [retrieval._quote_lexeme(lx) for lx in lexemes]
    assert all(isinstance(params[f"w{i}"], float) for i in range(len(lexemes)))
    for nasty in ["o'b\\x", "a & b", "x:*", "!y <-> z"]:
        quoted = retrieval._quote_lexeme(nasty)
        assert conn.execute("SELECT numnode(%s::tsquery)", (quoted,)).fetchone()[0] == 1


# --- AC-4: each layer alone ---------------------------------------------------------------------------
@pytest.mark.parametrize("mode", MODES)
def test_recheck_alone_drops_every_forbidden_hit(app_index, conn, mode):
    truth = source_truth(app_index.source, conn)
    forbidden_seen = 0
    for user in USERS + ["u999"]:
        for q in QUERIES:
            hits = _hydrate(conn, _rank(conn, [user], q, mode, 200, acl_filter=False))
            kept, dropped = recheck(user, hits, app_index.source, conn=conn)
            allowed = truth.get(user, set())
            assert all(h.doc_id in allowed for h in kept)
            assert {h.chunk_id for h in dropped} == {h.chunk_id for h in hits if h.doc_id not in allowed}
            forbidden_seen += len(dropped)
    assert forbidden_seen > 0


@pytest.mark.parametrize("mode", MODES)
def test_sql_filter_alone_excludes_every_forbidden_hit(app_index, conn, mode, tmp_path):
    truth = source_truth(app_index.source, conn)
    for user in USERS:
        for q in QUERIES:
            kept, dropped = _search(user, q, 40, mode=mode, exclude_superseded=True, conn=conn,
                                    source_dir=tmp_path / "no-source", recheck=False)
            assert dropped == []
            assert all(h.doc_id in truth[user] for h in kept)


def test_search_permitted_signature_is_the_spec():
    sig = inspect.signature(search_permitted)
    assert [(p.name, p.kind, p.default) for p in sig.parameters.values()] == [
        ("user_id", inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.empty),
        ("query", inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.empty),
        ("k", inspect.Parameter.POSITIONAL_OR_KEYWORD, None),
        ("mode", inspect.Parameter.KEYWORD_ONLY, None),
        ("exclude_superseded", inspect.Parameter.KEYWORD_ONLY, None),
        ("conn", inspect.Parameter.KEYWORD_ONLY, None),
        ("source_dir", inspect.Parameter.KEYWORD_ONLY, None),
    ]
    assert inspect.signature(retrieval.search_checked).parameters.keys() == sig.parameters.keys()


def test_search_permitted_always_rechecks(app_index, conn, tmp_path):
    """A missing source dir makes the recheck drop everything, so any hit here would mean it was skipped."""
    for mode in MODES:
        assert search_permitted("u001", "Finance note", 8, mode=mode, conn=conn, source_dir=str(tmp_path / "x")) == []
        kept, dropped = retrieval.search_checked("u001", "Finance note", 8, mode=mode, conn=conn, source_dir=str(tmp_path / "x"))
        assert kept == [] and dropped


def test_retrieval_config_has_exactly_the_spec_keys():
    data = yaml.safe_load((config.ROOT / "config" / "deployment.yaml").read_text())
    assert set(data["retrieval"]) == {"embedding_model", "search", "top_k", "candidates", "rrf_k", "exclude_superseded"}


PERMISSION_PATH = ["app/retrieval.py", "app/recheck.py", "app/principals.py", "app/answer.py", "app/config.py"]
ALLOWED_ENV = {"DATABASE_URL", "RAAS_SOURCE_DIR", "RAAS_TOKEN_SECRET", "RAAS_EMBEDDING_MODEL", "ANTHROPIC_API_KEY"}


def env_reads(tree: ast.AST) -> list[str]:
    """Names read from the environment; a non-literal name or any other use of os.environ is returned as '?'."""
    parents = {child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}
    found = []
    for node in ast.walk(tree):
        is_environ = isinstance(node, ast.Attribute) and node.attr == "environ"
        is_getenv = isinstance(node, ast.Attribute) and node.attr == "getenv"
        is_getenv |= isinstance(node, ast.Name) and node.id in ("getenv", "environ")
        if not (is_environ or is_getenv):
            continue
        parent = parents.get(node)
        if is_getenv and isinstance(parent, ast.Call) and parent.func is node:
            arg = parent.args[0] if parent.args else None
        elif isinstance(parent, ast.Subscript) and parent.value is node:
            arg = parent.slice
        elif isinstance(parent, ast.Attribute) and parent.value is node and parent.attr in ("get", "setdefault"):
            call = parents.get(parent)
            if parent.attr == "setdefault":
                continue  # _load_env_file() writes .env values; it reads nothing back
            arg = call.args[0] if isinstance(call, ast.Call) and call.args else None
        else:
            found.append("?")
            continue
        found.append(arg.value if isinstance(arg, ast.Constant) and isinstance(arg.value, str) else "?")
    return found


def test_permission_path_reads_only_allowed_env_vars():
    checked = 0
    for rel in PERMISSION_PATH:
        path = config.ROOT / rel
        if not path.exists():
            continue
        checked += 1
        names = env_reads(ast.parse(path.read_text()))
        assert set(names) <= ALLOWED_ENV, (rel, names)
    assert checked >= 4
    assert env_reads(ast.parse("import os\nos.environ.get('RAAS_SKIP_RECHECK')")) == ["RAAS_SKIP_RECHECK"]
    assert env_reads(ast.parse("import os\nx = dict(os.environ)")) == ["?"]
    assert env_reads(ast.parse("from os import getenv\ngetenv(name)")) == ["?"]


def repo_python_files():
    skip = {".venv", ".git", "__pycache__", "node_modules", "source", ".tollpoint"}
    for path in config.ROOT.rglob("*.py"):
        rel = path.relative_to(config.ROOT)
        if not skip & set(rel.parts):
            yield rel, path.read_text()


def test_layer_off_switches_appear_only_where_allowed():
    for rel, text in repo_python_files():
        if rel.parts[0] == "tests" or rel.as_posix() == "scripts/permission_timing.py":
            continue
        assert "recheck=False" not in text, rel
        assert "acl_filter=False" not in text, rel
        if rel.parts[0] != "eval" or rel.name != "leak_sweep.py":
            assert not re.search(r"\b_view\s*=", text), rel


def test_pgvector_supports_iterative_scans(conn):
    version = conn.execute("SELECT extversion FROM pg_extension WHERE extname = 'vector'").fetchone()[0]
    assert tuple(int(p) for p in version.split(".")[:2]) >= (0, 8), version
