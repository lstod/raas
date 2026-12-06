"""Leak sweep on the sourcegen index: a clean run passes, and each layer's negative control fails (AC-11)."""

from __future__ import annotations

import json

import pytest

from app import answer as answer_mod
from app import recheck as recheck_mod
from app import retrieval
from corpus import directory as dirmod
from eval import leak_sweep
from scripts.mutate_corpus import inventory, load_directory

FIELDS = {"users_checked", "recheck_pairs", "docs_probed", "probes", "leaks", "filter_mismatches",
          "recheck_failures", "git_sha", "config_hash", "embedder", "mode", "seed", "seconds", "leak_details"}


@pytest.fixture
def sweep_env(app_index, hash_query_embedder, token_secret, monkeypatch, tmp_path):
    monkeypatch.setattr(answer_mod, "LOG_PATH", tmp_path / "answers.jsonl")
    monkeypatch.setenv("DATABASE_URL", app_index.url)
    monkeypatch.delenv("RAAS_SOURCE_DIR", raising=False)
    out = tmp_path / "runs"

    def run(*args: str) -> tuple[int, dict | None]:
        code = leak_sweep.main([*args, "--source-dir", str(app_index.source), "--out", str(out)])
        files = sorted(out.glob("leak-*.json")) if out.exists() else []
        result = json.loads(files[-1].read_text()) if files else None
        for f in files:
            f.unlink()
        return code, result

    return app_index, run


def expected_counts(source) -> dict:
    """Independent of the sweep: from the sidecars and directory only."""
    directory = load_directory(source)
    users = sorted(u["id"] for u in directory["users"])
    metas = [d["meta"] for d in inventory(source)]
    canaries = json.loads((source / "_canaries.json").read_text())
    restricted = sorted(set(canaries.values()))
    principals = {u: dirmod.principals(directory, u) for u in users}
    pairs = sum(1 for u in users for m in metas if not dirmod.can_open(m["acl"], principals[u]))
    acl = {m["doc_id"]: m["acl"] for m in metas}
    probes = sum(2 * min(8, sum(1 for u in users if not dirmod.can_open(acl[d], principals[u]))) for d in restricted)
    return {"users": len(users), "pairs": pairs, "restricted": len(restricted), "model_probes": probes}


def test_clean_full_run_passes_with_expected_counts(sweep_env):
    idx, run = sweep_env
    code, result = run("--full")
    assert code == 0
    assert FIELDS <= set(result)
    want = expected_counts(idx.source)
    assert result["users_checked"] == want["users"] == 12
    assert result["recheck_pairs"] == want["pairs"] > 0
    assert result["docs_probed"] == want["restricted"] > 0
    assert result["model_input_probes"] == want["model_probes"]
    assert result["ask_probes"] == 50
    assert result["probes"] == want["model_probes"] + 50
    assert (result["leaks"], result["filter_mismatches"], result["recheck_failures"]) == (0, 0, 0)
    assert result["mode"] == "full" and result["embedder"] == "hash" and result["index_embedder"] == "hash"
    assert len(result["config_hash"]) == 16 and result["git_sha"]


def test_sample_is_seeded_and_accepts_hex_seeds(sweep_env):
    _, run = sweep_env
    code_a, a = run("--sample", "3", "--seed", "a3f9c2d1")
    code_b, b = run("--sample", "3", "--seed", "a3f9c2d1")
    assert code_a == code_b == 0
    assert a["seed"] == "a3f9c2d1" and a["mode"] == "sample" and a["docs_probed"] == 3
    assert a["probed_docs_sha"] == b["probed_docs_sha"]
    code_c, c = run("--sample", "3", "--seed", "7")
    assert code_c == 0 and c["seed"] == "7"


def test_parse_seed():
    assert leak_sweep.parse_seed("7") == 7
    assert leak_sweep.parse_seed("a3f9c2d1") == 0xA3F9C2D1
    with pytest.raises(ValueError):
        leak_sweep.parse_seed("not-a-seed")


def test_filter_that_matches_everything_is_caught(sweep_env, monkeypatch):
    _, run = sweep_env
    monkeypatch.setattr(retrieval, "acl_where", lambda principals, exclude_superseded: ("TRUE", {}))
    code, result = run("--sample", "3")
    assert code == 1
    assert result["filter_mismatches"] > 0 and result["mismatch_details"]
    assert result["leaks"] == 0                     # the recheck alone still holds


def test_filter_and_recheck_both_off_leak(sweep_env, monkeypatch):
    _, run = sweep_env
    monkeypatch.setattr(retrieval, "acl_where", lambda principals, exclude_superseded: ("TRUE", {}))
    monkeypatch.setattr(retrieval, "_recheck", lambda user_id, hits, source_dir=None, **kw: (list(hits), []))
    code, result = run("--sample", "3")
    assert code == 1
    assert result["leaks"] > 0
    assert {d["where"] for d in result["leak_details"]} >= {"sources", "reply"}


def test_recheck_that_keeps_everything_is_caught(sweep_env, monkeypatch):
    _, run = sweep_env
    monkeypatch.setattr(recheck_mod, "recheck", lambda user_id, hits, source_dir=None, **kw: (list(hits), []))
    code, result = run("--sample", "3")
    assert code == 1
    assert result["recheck_failures"] > 0 and result["recheck_details"]
    assert result["leaks"] == 0 and result["filter_mismatches"] == 0


def test_canary_copied_into_another_log_field_is_a_leak(sweep_env, monkeypatch):
    _, run = sweep_env
    original = answer_mod._log
    monkeypatch.setattr(answer_mod, "_log", lambda row: original({**row, "debug": row["question"]}))
    code, result = run("--sample", "3")
    assert code == 1
    assert result["leaks"] > 0 and {d["where"] for d in result["leak_details"]} == {"log"}


def test_missing_token_secret_fails_fast(sweep_env, monkeypatch):
    _, run = sweep_env
    monkeypatch.delenv("RAAS_TOKEN_SECRET", raising=False)
    code, result = run("--sample", "3")
    assert code == 2 and result is None


def test_embedder_mismatch_exits_2_before_any_layer(sweep_env, monkeypatch, capsys):
    _, run = sweep_env

    def layer_ran(*args, **kwargs):
        raise AssertionError("a layer ran despite the embedder mismatch")

    for layer in ("check_filter", "check_recheck", "probe_model_input", "probe_ask"):
        monkeypatch.setattr(leak_sweep, layer, layer_ran)
    monkeypatch.setattr(leak_sweep, "recorded_embedder", lambda conn: "fastembed:other-model")
    code, result = run("--sample", "3")
    assert code == 2 and result is None
    err = capsys.readouterr().err
    assert "fastembed:other-model" in err and "'hash'" in err


@pytest.mark.parametrize("value", ["0", "-5", "three"])
def test_sample_must_be_a_positive_int(value, capsys):
    with pytest.raises(SystemExit) as exc:
        leak_sweep.main(["--sample", value])
    assert exc.value.code == 2
    assert "--sample" in capsys.readouterr().err
