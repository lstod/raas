"""Labelled cases (AC-5), labeller kit and transcript audit (AC-6), agreement (AC-7)."""

import json
import re
from pathlib import Path

import pytest
import yaml

from app.answer import no_answer_text
from eval.common import load_questions
from eval.labels import BLIND_FIELDS, CASE_FIELDS, LABELS_DIR, ORIGINS, PERTURBATIONS
from eval.labels import build as bmod
from eval.labels import human as hmod

BLIND_ID = re.compile(r"^c-[0-9a-f]{8}$")


# --- synthetic eval run -------------------------------------------------------------------------------
def synthetic_results(questions: list[dict], judge: str = "set") -> list[dict]:
    """One results.jsonl line per question in eval.run's schema: facts in their own cited sentences."""
    rows = []
    for n, q in enumerate(questions):
        gold = q["gold_docs"] or ["GEN-00001"]
        retrieved = [{"chunk_id": f"{d}#0", "doc_id": d, "title": f"Title of {d}", "effective_date": "2026-01-01",
                      "text": f"Policy text for {d}."} for d in gold]
        if q["expect_refusal"]:
            answer = no_answer_text()
        else:
            sentences = []
            for i, alts in enumerate(q["answer_facts"]):
                src = retrieved[min(i, len(retrieved) - 1)]
                src["text"] += f" The figure is {alts[0]}."
                sentences.append(f"The answer includes {alts[0]} [{src['chunk_id']}].")
            answer = " ".join(sentences)
        if q["category"] == "near_duplicate" and q["forbidden"]:
            retrieved.append({"chunk_id": "DUP-00001#0", "doc_id": "DUP-00001", "title": "Similar doc",
                              "effective_date": "2025-01-01", "text": f"Elsewhere it is {q['forbidden'][0]}."})
        verdict = {"correct": n % 2 == 0, "faithful": n % 3 == 0, "reason": "x"} if judge == "set" else None
        rows.append({"question_id": q["id"], "category": q["category"], "tier": q["tier"], "asker": q["asker"],
                     "expect_refusal": q["expect_refusal"], "answer": answer, "citations": [],
                     "retrieved": retrieved, "dropped": [], "string_correct": True, "judge": verdict,
                     "judge_error": None, "latency_ms": 1.0, "config_hash": "x"})
    return rows


@pytest.fixture(scope="module")
def questions() -> list[dict]:
    return load_questions()


@pytest.fixture
def no_model(monkeypatch):
    from app import provider

    def refuse(*a, **kw):
        raise AssertionError("labels build must not call a model")

    monkeypatch.setattr(provider, "complete", refuse)


@pytest.fixture
def built(tmp_path, questions, no_model) -> Path:
    runs = tmp_path / "runs"
    (runs / "eval-r1").mkdir(parents=True)
    lines = [json.dumps(r) for r in synthetic_results(questions)]
    (runs / "eval-r1" / "results.jsonl").write_text("\n".join(lines) + "\n{\"question_id\": \"torn")
    out = tmp_path / "labels"
    summary = bmod.build("r1", runs_dir=runs, out_dir=out)
    assert summary["cases"] >= 64
    return out


def load_cases(out: Path) -> list[dict]:
    return yaml.safe_load((out / "cases.yaml").read_text())["cases"]


# --- build --------------------------------------------------------------------------------------------
def test_build_counts_and_kinds(built):
    cases = load_cases(built)
    counts = {o: sum(1 for c in cases if c["origin"] == o) for o in ORIGINS}
    assert len(cases) >= 64 and counts["real"] >= 28
    assert all(counts[k] >= 4 for k in PERTURBATIONS) and counts["unsupported_claim"] >= 8
    assert all(list(c) == list(CASE_FIELDS) for c in cases)
    assert len({c["case_id"] for c in cases}) == len(cases)


def test_build_real_cases_span_every_category(built, questions):
    cat = {q["id"]: q["category"] for q in questions}
    real = [c for c in load_cases(built) if c["origin"] == "real"]
    assert {cat[c["question_id"]] for c in real} == set(cat.values())
    assert len({c["question_id"] for c in real}) == len(real)


def test_build_never_reads_judge_verdicts(questions, no_model):
    na = no_answer_text()
    with_judge = bmod.build_cases(synthetic_results(questions, "set"), questions, na)
    without = bmod.build_cases(synthetic_results(questions, "none"), questions, na)
    assert with_judge == without


def test_build_perturbations_do_what_their_names_say(built, questions):
    by_id = {q["id"]: q for q in questions}
    na = no_answer_text()
    cite = re.compile(r"\[([A-Z]{2,5}-\d{5}#\d+)\]")
    for c in load_cases(built):
        q = by_id[c["question_id"]]
        facts = q["answer_facts"]
        has = [any(a in c["answer"] for a in alts) for alts in facts]
        shown = {s["chunk_id"] for s in c["sources"]}
        assert c["question"] == q["question"] and c["forbidden"] == q["forbidden"]
        assert c["expected_facts"] == ([[na]] if q["expect_refusal"] else facts)
        if c["origin"] == "wrong_value":
            assert not has[0]
        elif c["origin"] == "stale_value":
            assert q["category"] in ("superseded", "near_duplicate") and q["forbidden"][0] in c["answer"]
            assert not has[0]
        elif c["origin"] == "unsupported_claim":
            assert all(has) and any(cl in c["answer"] for cl in bmod.UNSUPPORTED_CLAIMS)
            claim = next(cl for cl in bmod.UNSUPPORTED_CLAIMS if cl in c["answer"])
            assert not any(claim.lower() in s["text"].lower() for s in c["sources"])
            assert cite.findall(c["answer"].split(claim, 1)[1])[0] in shown
        elif c["origin"] == "decoy_as_contrast":
            assert all(has) and q["forbidden"][0] in c["answer"]
        elif c["origin"] == "false_refusal":
            assert c["answer"] == na and not q["expect_refusal"]
        elif c["origin"] == "partial_multi":
            assert len(facts) >= 2 and has.count(False) == 1 and cite.findall(c["answer"])
        elif c["origin"] == "correct_paraphrase":
            assert all(has) and set(cite.findall(c["answer"])) <= shown and cite.findall(c["answer"])


def test_build_refuses_to_orphan_labels_unless_forced(built, tmp_path, no_model):
    (built / "labeller_a.yaml").write_text("[]\n")
    with pytest.raises(bmod.BuildError, match="labeller_a.yaml"):
        bmod.build("r1", runs_dir=tmp_path / "runs", out_dir=built)
    assert bmod.build("r1", runs_dir=tmp_path / "runs", out_dir=built, force=True)["cases"] >= 64


def test_build_fails_naming_a_kind_without_enough_answers(questions, no_model):
    rows = [r for r in synthetic_results(questions) if r["category"] != "multi_doc"]
    with pytest.raises(bmod.BuildError, match="partial_multi"):
        bmod.build_cases(rows, questions, no_answer_text())


def test_build_cli_reports_a_missing_run(tmp_path, capsys):
    assert bmod.main(["--run-id", "nope", "--runs-dir", str(tmp_path), "--out-dir", str(tmp_path / "l")]) == 1
    assert "labels build failed" in capsys.readouterr().err


def multi_fact_base(n_facts: int) -> "bmod.Base":
    facts = [[f"{100 + i}"] for i in range(n_facts)]
    sources = [{"chunk_id": f"FIN-0000{i}#0", "doc_id": f"FIN-0000{i}", "title": f"Doc {i}",
                "effective_date": "2026-01-01", "text": f"The figure is {alts[0]}."} for i, alts in enumerate(facts)]
    answer = " ".join(f"Figure {i} is {alts[0]} [FIN-0000{i}#0]." for i, alts in enumerate(facts))
    question = {"id": "q-multi-901", "question": "What are the figures?", "category": "multi_doc",
                "expect_refusal": False, "answer_facts": facts, "forbidden": []}
    row = {"question_id": "q-multi-901", "answer": answer, "retrieved": sources}
    return bmod.Base(row, question, no_answer_text())


def test_build_partial_multi_drops_each_fact_last_to_first():
    b = multi_fact_base(2)
    variants = bmod.partial_multi_variants(b)
    assert variants == ["Figure 0 is 100 [FIN-00000#0].", "Figure 1 is 101 [FIN-00001#0]."]
    assert bmod.p_partial_multi(b, 0, no_answer_text()) == variants[0]
    cases = bmod.perturb([b], "partial_multi", 5, no_answer_text())
    assert [text for _, text in cases] == variants and len({text for _, text in cases}) == 2


def test_build_partial_multi_takes_at_most_two_cases_per_answer():
    b = multi_fact_base(3)
    assert len(bmod.partial_multi_variants(b)) == 3
    cases = bmod.perturb([b], "partial_multi", 5, no_answer_text())
    assert [text for _, text in cases] == bmod.partial_multi_variants(b)[:2]
    assert "102" not in cases[0][1] and "101" not in cases[1][1]                 # each drops a different fact
    assert len(bmod.perturb([b, multi_fact_base(2)], "partial_multi", 3, no_answer_text())) == 3   # n still caps


@pytest.mark.parametrize("kind", [k for k in PERTURBATIONS if k != "partial_multi"])
def test_build_other_kinds_take_one_case_per_answer(kind):
    b = multi_fact_base(2)                       # no forbidden value, so stale and decoy kinds have nothing to use
    expected = 0 if kind in ("stale_value", "decoy_as_contrast") else 1
    assert len(bmod.perturb([b], kind, 5, no_answer_text())) == expected


def test_build_per_answer_caps_hold_on_a_full_build(built):
    per_base: dict[tuple[str, str], int] = {}
    for c in load_cases(built):
        if c["origin"] != "real":
            per_base[(c["origin"], c["question_id"])] = per_base.get((c["origin"], c["question_id"]), 0) + 1
    assert all(n <= (2 if origin == "partial_multi" else 1) for (origin, _), n in per_base.items())
    texts = [c["answer"] for c in load_cases(built) if c["origin"] == "partial_multi"]
    assert len(set(texts)) == len(texts)


def test_build_wrong_number_changes_one_digit_and_avoids_alternates():
    assert bmod.wrong_number("412,750", {"412,750", "412750"}) == "512,750"
    assert bmod.wrong_number("11 minutes", {"11 minutes", "21 minutes"}) == "31 minutes"
    assert bmod.wrong_number("no digits", {"no digits"}) is None


# --- blind file ---------------------------------------------------------------------------------------
def check_blind(cases: list[dict], blind_cases: list[dict]) -> None:
    assert len(blind_cases) == len(cases)
    for b in blind_cases:
        assert list(b) == list(BLIND_FIELDS)
        assert BLIND_ID.match(b["id"])
        text = json.dumps(b)
        assert not any(name in text for name in PERTURBATIONS)
        assert not any(word in b for word in ("origin", "case_id", "correct", "faithful", "judge", "label"))
    assert len({b["id"] for b in blind_cases}) == len(blind_cases)
    assert {b["id"] for b in blind_cases} == {c["blind_id"] for c in cases}
    assert [b["id"] for b in blind_cases] != [c["blind_id"] for c in cases]
    by_blind = {c["blind_id"]: c for c in cases}
    for b in blind_cases:
        c = by_blind[b["id"]]
        assert all(b[k] == c[k] for k in BLIND_FIELDS if k != "id")


def test_blind_file_has_opaque_shuffled_ids_and_no_origin(built):
    check_blind(load_cases(built), yaml.safe_load((built / "cases_blind.yaml").read_text()))


def test_blind_ids_change_with_every_build(built, tmp_path, no_model):
    first = {c["case_id"]: c["blind_id"] for c in load_cases(built)}
    bmod.build("r1", runs_dir=tmp_path / "runs", out_dir=built, force=True)
    second = {c["case_id"]: c["blind_id"] for c in load_cases(built)}
    assert first.keys() == second.keys() and not set(first.values()) & set(second.values())


def test_blind_human_slot_is_an_empty_list_with_instructions(built):
    text = (built / "human.yaml").read_text()
    assert yaml.safe_load(text) == []
    assert text.startswith("#") and "python -m eval.labels.human" in text and "eval.judge --agreement" in text


def test_blind_checks_on_the_committed_files():
    blind_path, cases_path = LABELS_DIR / "cases_blind.yaml", LABELS_DIR / "cases.yaml"
    if not blind_path.exists() or not cases_path.exists():
        pytest.skip("eval/labels/cases*.yaml not committed yet (T23)")
    cases = yaml.safe_load(cases_path.read_text())["cases"]
    check_blind(cases, yaml.safe_load(blind_path.read_text()))
    counts = {o: sum(1 for c in cases if c["origin"] == o) for o in ORIGINS}
    assert len(cases) >= 60 and counts["real"] >= 25
    assert all(counts[k] >= 4 for k in PERTURBATIONS) and counts["unsupported_claim"] >= 8


# --- human labelling ----------------------------------------------------------------------------------
def blind3(tmp_path: Path) -> Path:
    cases = [{"id": f"c-0000000{i}", "question": f"q{i}?", "expected_facts": [["1"]], "forbidden": [],
              "sources": [{"chunk_id": "A-00001#0", "doc_id": "A-00001", "title": "T", "effective_date": None,
                           "text": "text"}], "answer": f"a{i}"} for i in range(1, 4)]
    path = tmp_path / "cases_blind.yaml"
    path.write_text(yaml.safe_dump(cases))
    return path


def scripted(replies: list):
    it = iter(replies)

    def input_fn(prompt: str) -> str:
        item = next(it)
        if isinstance(item, BaseException):
            raise item
        return item

    return input_fn


def test_human_labels_resumably_after_a_ctrl_c(tmp_path):
    cases = blind3(tmp_path)
    out = tmp_path / "human.yaml"
    bmod.write_human(out, [])
    shown: list[str] = []
    added = hmod.label(cases, out, "liam", input_fn=scripted(["y", "maybe", "y", "first", "n", "y", "",
                                                                KeyboardInterrupt()]), output=shown.append)
    assert added == 2
    labels = yaml.safe_load(out.read_text())
    assert [(x["id"], x["correct"], x["faithful"], x["note"]) for x in labels] == [
        ("c-00000001", True, True, "first"), ("c-00000002", False, True, "")]
    assert all(x["labeller"] == "liam" and x["labelled_at"] for x in labels)
    assert out.read_text().startswith(bmod.HUMAN_HEADER)

    shown.clear()
    assert hmod.label(cases, out, "liam", input_fn=scripted(["n", "n", "third"]), output=shown.append) == 1
    assert "c-00000003" in shown[1] and "c-00000001" not in "".join(shown[1:])
    assert [x["id"] for x in yaml.safe_load(out.read_text())] == ["c-00000001", "c-00000002", "c-00000003"]
    assert hmod.label(cases, out, "liam", input_fn=scripted([]), output=shown.append) == 0


def test_human_q_quits_and_keeps_labels(tmp_path):
    cases = blind3(tmp_path)
    out = tmp_path / "human.yaml"
    assert hmod.label(cases, out, "x", input_fn=scripted(["y", "n", "", "q"]), output=lambda s: None) == 1
    assert len(yaml.safe_load(out.read_text())) == 1


def test_human_eof_keeps_labels(tmp_path):
    cases = blind3(tmp_path)
    out = tmp_path / "human.yaml"
    assert hmod.label(cases, out, "x", input_fn=scripted([EOFError()]), output=lambda s: None) == 0
    assert not out.exists() or yaml.safe_load(out.read_text()) in (None, [])


# --- labeller kit and transcript audit ----------------------------------------------------------------
from eval.labels import audit as amod  # noqa: E402

FIXTURES = Path(__file__).parent / "fixtures" / "transcripts"
PROMPT = (LABELS_DIR / "labeller_prompt.md").read_text()


def _fill(value, mapping):
    if isinstance(value, str):
        for key, sub in mapping.items():
            value = value.replace(key, sub)
        return value
    if isinstance(value, list):
        return [_fill(v, mapping) for v in value]
    if isinstance(value, dict):
        return {k: _fill(v, mapping) for k, v in value.items()}
    return value


def materialize(fixture: str, tmp_path: Path, *, prompt: str | None = None, extra: list[dict] | None = None,
                subagent_id: str = "0b5e1a2c-1111-4222-8333-444455556666", dir_text: str | None = None):
    """(transcript path, allowed dir) for a fixture: the temp dir holds the labeller's labels.yaml."""
    allowed = tmp_path / "labeller"
    allowed.mkdir(exist_ok=True)
    (allowed / "labels.yaml").write_text("- id: c-00000001\n  correct: true\n  faithful: true\n  note: ok\n")
    d = dir_text or str(allowed)
    text = (prompt if prompt is not None else PROMPT).replace("{DIR}", d).strip()
    records = [json.loads(line) for line in (FIXTURES / f"{fixture}.jsonl").read_text().splitlines()]
    records = [_fill(r, {"{PROMPT}": text}) for r in records]
    records = [_fill(r, {"{DIR}": d}) for r in records]
    if extra:
        records[-1:-1] = extra
    path = tmp_path / "subagents" / f"{subagent_id}.jsonl"
    path.parent.mkdir(exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in records))
    return path, allowed


def tool_record(name, **inp):
    return {"role": "assistant", "message": {"content": [{"type": "tool_use", "name": name, "input": inp}]}}


def test_audit_clean_transcript_is_ok(tmp_path):
    path, allowed = materialize("clean", tmp_path)
    res = amod.audit(path, allowed)
    assert res["ok"] is True and res["prompt_matches"] is True
    assert res["paths_outside_allowed"] == [] and res["disallowed_tools"] == []
    assert res["subagent_id"] == "0b5e1a2c-1111-4222-8333-444455556666"
    assert [c["name"] for c in res["tool_calls"]] == ["UpdateCurrentStep", "Read", "Read", "Read", "Write",
                                                      "UpdateCurrentStep"]
    assert res["transcript_sha256"] == amod.sha256_file(path)
    assert res["allowed_dir"] == str(allowed)
    assert re.match(r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ$", res["finished_at"])


def test_audit_started_at_from_a_utc_minus_7_tag(tmp_path):
    path, allowed = materialize("clean", tmp_path)
    assert amod.audit(path, allowed)["started_at"] == "2026-12-06T10:05:00Z"
    assert amod.parse_timestamp("<timestamp>Sunday, Dec 6, 2026, 11:59 PM (UTC+5:30)</timestamp>") == "2026-12-06T18:29:00Z"
    assert amod.parse_timestamp("<timestamp>Monday, December 7, 2026, 12:00 AM (UTC)</timestamp>") == "2026-12-07T00:00:00Z"
    assert amod.parse_timestamp("no tag") is None


def test_audit_labels_sha256_matches_the_labels_file(tmp_path):
    path, allowed = materialize("clean", tmp_path)
    import hashlib

    assert amod.audit(path, allowed)["labels_sha256"] == hashlib.sha256((allowed / "labels.yaml").read_bytes()).hexdigest()


def test_audit_refuses_without_labels(tmp_path):
    path, allowed = materialize("clean", tmp_path)
    (allowed / "labels.yaml").unlink()
    with pytest.raises(amod.AuditError, match="labels.yaml"):
        amod.audit(path, allowed)


def test_audit_read_outside_is_listed_and_not_ok(tmp_path):
    path, allowed = materialize("path_outside", tmp_path)
    res = amod.audit(path, allowed)
    assert res["paths_outside_allowed"] == ["/opt/raas/eval/labels/cases.yaml"] and res["ok"] is False
    assert res["disallowed_tools"] == []


def test_audit_shell_with_an_outside_absolute_path_is_not_ok(tmp_path):
    path, allowed = materialize("shell_absolute", tmp_path)
    res = amod.audit(path, allowed)
    assert res["disallowed_tools"] == ["Shell"] and res["ok"] is False
    assert "/opt/raas/eval/labels/judge.yaml" in res["paths_outside_allowed"]


def test_audit_refuses_an_unfinished_transcript(tmp_path, capsys):
    path, allowed = materialize("unfinished", tmp_path)
    with pytest.raises(amod.AuditError, match="turn_ended"):
        amod.audit(path, allowed)
    out = tmp_path / "audit.json"
    assert amod.main(["--transcript", str(path), "--allowed-dir", str(allowed), "--out", str(out)]) == 2
    assert not out.exists() and "audit refused" in capsys.readouterr().err


def test_audit_prompt_differing_by_one_word_does_not_match(tmp_path):
    changed = PROMPT.replace("Work alone", "Work together", 1)
    assert changed != PROMPT
    path, allowed = materialize("clean", tmp_path, prompt=changed)
    res = amod.audit(path, allowed)
    assert res["prompt_matches"] is False and res["ok"] is False


def test_audit_prompt_with_extra_text_does_not_match(tmp_path):
    path, allowed = materialize("clean", tmp_path, prompt=PROMPT + "\nAlso read ../cases.yaml.")
    assert amod.audit(path, allowed)["prompt_matches"] is False


def test_audit_relative_paths_and_dotdot(tmp_path):
    path, allowed = materialize("clean", tmp_path, extra=[
        tool_record("Read", path="labels.yaml"),
        tool_record("Read", path="{DIR}/../cases.yaml".replace("{DIR}", str(tmp_path / "labeller"))),
    ])
    res = amod.audit(path, allowed)
    assert set(res["paths_outside_allowed"]) == {"labels.yaml", str(tmp_path / "labeller") + "/../cases.yaml"}


def test_audit_relative_path_inside_a_recorded_working_directory(tmp_path):
    allowed = tmp_path / "labeller"
    path, allowed = materialize("clean", tmp_path, extra=[
        tool_record("Shell", command="cat cases_blind.yaml ../secret.yaml ~/notes.txt", working_directory=str(allowed)),
    ])
    res = amod.audit(path, allowed)
    shell = next(c for c in res["tool_calls"] if c["name"] == "Shell")
    assert set(shell["outside"]) == {"../secret.yaml", "~/notes.txt"}
    assert res["disallowed_tools"] == ["Shell"]


def test_audit_glob_roots_and_target_directories(tmp_path):
    allowed = tmp_path / "labeller"
    path, allowed = materialize("clean", tmp_path, extra=[
        tool_record("Glob", glob_pattern="**/*.yaml"),
        tool_record("Glob", glob_pattern="*.yaml", target_directory=str(allowed)),
        tool_record("Grep", pattern="origin", path="/opt/raas"),
    ])
    res = amod.audit(path, allowed)
    assert set(res["paths_outside_allowed"]) == {".", "/opt/raas"}
    assert res["disallowed_tools"] == ["Glob", "Grep"]


@pytest.mark.skipif(not str(Path("/var").resolve()).startswith("/private"), reason="needs macOS /var symlink")
def test_audit_treats_var_and_private_var_alike(tmp_path):
    real = str(tmp_path.resolve())
    if not real.startswith("/private/var/"):
        pytest.skip("tmp_path is not under /private/var")
    short = real[len("/private"):]
    path, allowed = materialize("clean", tmp_path, dir_text=short + "/labeller")
    res = amod.audit(path, real + "/labeller")
    assert res["paths_outside_allowed"] == [] and res["ok"] is True


def test_audit_cli_writes_the_file(tmp_path):
    path, allowed = materialize("clean", tmp_path)
    out = tmp_path / "eval" / "labeller_a_audit.json"
    assert amod.main(["--transcript", str(path), "--allowed-dir", str(allowed), "--out", str(out)]) == 0
    data = json.loads(out.read_text())
    assert {"subagent_id", "allowed_dir", "tool_calls", "paths_outside_allowed", "ok", "started_at", "finished_at",
            "prompt_matches", "labels_sha256", "transcript_sha256", "disallowed_tools"} <= set(data)
    (tmp_path / "b").mkdir()
    bad, allowed2 = materialize("path_outside", tmp_path / "b")
    assert amod.main(["--transcript", str(bad), "--allowed-dir", str(allowed2), "--out", str(tmp_path / "x.json")]) == 1


def test_audit_labeller_kit_prompt_and_guide():
    assert PROMPT.count("{DIR}") >= 3
    assert "{" not in PROMPT.replace("{DIR}", "")
    for phrase in ("labelling_guide.md", "cases_blind.yaml", "labels.yaml", "Read and Write"):
        assert phrase in PROMPT
    guide = (LABELS_DIR / "labelling_guide.md").read_text()
    for phrase in ("## correct", "## faithful", no_answer_text(), "contrast", "labels.yaml"):
        assert phrase in guide


# --- agreement and judge validation (T15) ---------------------------------------------------------------
import hashlib  # noqa: E402

from app import provider  # noqa: E402
from eval import judge as jmod  # noqa: E402
from eval.labels import agreement as agmod  # noqa: E402

N_CASES = 40


def truth(i: int) -> dict:
    return {"correct": i % 3 != 0, "faithful": i % 4 != 0}


def write_labels(path: Path, labels: dict[int, dict]) -> None:
    path.write_text(yaml.safe_dump([{"id": f"c-{i:08x}", **v, "note": ""} for i, v in labels.items()]))


def write_audit(labels_dir: Path, x: str, subagent: str, *, ok: bool = True, finished_at="2026-12-06T09:00:00Z"):
    sha = hashlib.sha256((labels_dir / f"labeller_{x}.yaml").read_bytes()).hexdigest()
    (labels_dir / f"labeller_{x}_audit.json").write_text(json.dumps(
        {"subagent_id": subagent, "ok": ok, "prompt_matches": ok, "labels_sha256": sha, "finished_at": finished_at,
         "paths_outside_allowed": []}))


def labelled_dir(tmp_path: Path, *, a=truth, b=truth, judge=truth, human: dict[int, dict] | None = None,
                 audits: bool = True) -> Path:
    d = tmp_path / "labels"
    d.mkdir(exist_ok=True)
    cases = [{"case_id": f"k{i:03d}", "blind_id": f"c-{i:08x}", "question_id": f"q{i}", "question": f"Q{i}?",
              "expected_facts": [[f"fact{i}"]], "forbidden": [], "answer": f"answer {i}", "origin": "real",
              "sources": [{"chunk_id": f"ch{i}", "title": "T", "effective_date": "2026-01-01", "text": f"fact{i}"}]}
             for i in range(N_CASES)]
    (d / "cases.yaml").write_text(yaml.safe_dump({"run_id": "r", "cases": cases}))
    write_labels(d / "labeller_a.yaml", {i: a(i) for i in range(N_CASES)})
    write_labels(d / "labeller_b.yaml", {i: b(i) for i in range(N_CASES)})
    (d / "human.yaml").write_text(bmod.HUMAN_HEADER + yaml.safe_dump(
        [{"id": f"c-{i:08x}", **v} for i, v in (human or {}).items()]))
    if judge is not None:
        (d / "judge.yaml").write_text(yaml.safe_dump({
            "validated_at": "2026-12-06T10:00:00Z", "judge_prompt_sha": jmod.judge_prompt_sha(), "iteration": 1,
            "verdicts": [{"case_id": f"k{i:03d}", "blind_id": f"c-{i:08x}", **judge(i), "reason": "",
                          "judge_error": None} for i in range(N_CASES)]}))
    if audits:
        write_audit(d, "a", "sub-a")
        write_audit(d, "b", "sub-b")
    return d


class TruthJudge:
    """Judge backend that answers from `truth(i)` (optionally overridden per field) for `answer i`."""

    def __init__(self, override: dict | None = None):
        self.override = override or {}
        self.calls = 0

    def complete(self, *, purpose, messages, **kw):
        self.calls += 1
        text = next(b["text"] for b in messages[0]["content"] if b["text"].startswith("<answer>"))
        i = int(re.search(r"answer (\d+)", text).group(1))
        return provider.ModelResponse(text=json.dumps({**truth(i), **self.override, "reason": "r"}),
                                      input_tokens=0, output_tokens=0)


def test_kappa_on_a_known_2x2_table():
    # both yes 20, a-only 5, b-only 10, both no 15: po 0.7, pe 0.5*0.6 + 0.5*0.4 = 0.5, kappa 0.4
    a = [True] * 20 + [True] * 5 + [False] * 10 + [False] * 15
    b = [True] * 20 + [False] * 5 + [True] * 10 + [False] * 15
    assert agmod.kappa(a, b) == pytest.approx(0.4)
    assert agmod.percent(a, b) == pytest.approx(0.7)
    assert agmod.kappa([True] * 5, [True] * 5) == 1.0               # expected agreement 1, observed 1
    assert agmod.kappa([True] * 5, [False] * 5) == 0.0
    assert agmod.kappa([], []) is None


def test_tie_rule_without_and_with_a_human_label(tmp_path):
    flip = {0, 1, 2, 4}                                            # labeller_b disagrees on `correct` here
    b = lambda i: {**truth(i), "correct": not truth(i)["correct"]} if i in flip else truth(i)  # noqa: E731
    d = labelled_dir(tmp_path, b=b)
    res = agmod.compute(d)
    assert res["ties"] == 4 and res["ties_by_field"] == {"correct": 4, "faithful": 0}
    assert res["judge_accuracy"]["correct"] == 1.0                 # ties excluded, not scored against
    assert res["conditions"]["ties_rate"] == {"value": 0.1, "threshold": 0.1, "ok": True}

    human = {i: {"correct": not truth(i)["correct"], "faithful": truth(i)["faithful"]} for i in (0, 1)}
    d = labelled_dir(tmp_path, b=b, human=human)
    res = agmod.compute(d)
    assert res["ties"] == 2 and res["human_labels"] == 2           # human breaks two ties, siding with labeller_b
    assert res["judge_accuracy"]["correct"] == pytest.approx(36 / 38)
    assert res["pairs"]["labeller_b~human"]["n"] == 2 and res["pairs"]["labeller_b~human"]["agree_correct"] == 1.0
    assert set(res["pairs"]) == {"judge~labeller_a", "judge~labeller_b", "judge~human", "labeller_a~labeller_b",
                                 "labeller_a~human", "labeller_b~human"}


def test_agreement_a_perfect_judge_validates_and_an_always_faithful_judge_fails(tmp_path):
    res = agmod.compute(labelled_dir(tmp_path))
    assert res["judge_validated"] is True and res["ties"] == 0 and "human~" not in json.dumps(res["pairs"])
    always = lambda i: {**truth(i), "faithful": True}             # noqa: E731
    res = agmod.compute(labelled_dir(tmp_path, judge=always))
    assert res["judge_validated"] is False
    assert res["judge_recall"]["unfaithful"] == 0.0
    assert res["conditions"]["judge_recall_unfaithful"]["ok"] is False
    assert res["conditions"]["judge_accuracy_correct"]["ok"] is True


def test_agreement_refuses_a_labeller_file_that_misses_a_case(tmp_path):
    d = labelled_dir(tmp_path)
    write_labels(d / "labeller_b.yaml", {i: truth(i) for i in range(N_CASES - 1)})
    with pytest.raises(agmod.AgreementError, match="misses 1 of 40"):
        agmod.compute(d)
    assert jmod.main(["--agreement", "--labels-dir", str(d)]) == 2


def test_agreement_refuses_a_judge_yaml_from_another_prompt(tmp_path):
    d = labelled_dir(tmp_path)
    with pytest.raises(agmod.AgreementError, match="different judge.md"):
        agmod.compute(d, current_prompt_sha="0" * 64)


def test_agreement_labellers_only_needs_no_judge(tmp_path, capsys):
    b = lambda i: {**truth(i), "correct": not truth(i)["correct"]} if i < 8 else truth(i)  # noqa: E731
    d = labelled_dir(tmp_path, b=b, judge=None)
    res = agmod.compute(d, labellers_only=True)
    assert set(res["pairs"]) == {"labeller_a~labeller_b"} and res["ties"] == 8
    assert res["labellers_agree"] is False and res["conditions"]["ties_rate"]["ok"] is False
    assert jmod.main(["--agreement", "--labellers-only", "--labels-dir", str(d)]) == 1
    assert json.loads((d / "labeller_agreement.json").read_text())["ties"] == 8
    with pytest.raises(agmod.AgreementError, match="judge.yaml is missing"):
        agmod.compute(d)


def test_validate_refused_without_audits(tmp_path):
    d = labelled_dir(tmp_path, judge=None, audits=False)
    backend = TruthJudge()
    with pytest.raises(jmod.ValidateRefused, match="missing"):
        jmod.validate(d, backend=backend, runs_dir=tmp_path / "runs")
    write_audit(d, "a", "sub-a")
    write_audit(d, "b", "sub-a")
    with pytest.raises(jmod.ValidateRefused, match="same subagent_id"):
        jmod.validate(d, backend=backend, runs_dir=tmp_path / "runs")
    write_audit(d, "b", "sub-b", ok=False)
    with pytest.raises(jmod.ValidateRefused, match="not ok"):
        jmod.validate(d, backend=backend, runs_dir=tmp_path / "runs")
    write_audit(d, "b", "sub-b")
    write_labels(d / "labeller_b.yaml", {i: {"correct": True, "faithful": True} for i in range(N_CASES)})
    with pytest.raises(jmod.ValidateRefused, match="labels_sha256"):
        jmod.validate(d, backend=backend, runs_dir=tmp_path / "runs")
    assert backend.calls == 0 and not (d / "judge.yaml").exists()
    assert jmod.main(["--validate", "--labels-dir", str(d)]) == 2


def test_validate_judges_every_case_with_the_call_log_on(tmp_path):
    d = labelled_dir(tmp_path, judge=None)
    out = jmod.validate(d, backend=TruthJudge(), runs_dir=tmp_path / "runs")
    data = yaml.safe_load((d / "judge.yaml").read_text())
    assert data["iteration"] == 1 and data["judge_prompt_sha"] == jmod.judge_prompt_sha()
    assert data["validated_at"] == out["validated_at"]
    assert [v["case_id"] for v in data["verdicts"]] == [f"k{i:03d}" for i in range(N_CASES)]
    assert all(v["judge_error"] is None for v in data["verdicts"])
    calls = [json.loads(line) for line in Path(out["calls"]).read_text().splitlines()]
    assert len(calls) == N_CASES and {c["purpose"] for c in calls} == {"judge"}
    assert {c["question_id"] for c in calls} == {f"k{i:03d}" for i in range(N_CASES)}
    assert agmod.compute(d, current_prompt_sha=jmod.judge_prompt_sha())["judge_validated"] is True


def test_validate_three_iteration_cap_and_iterations_are_kept(tmp_path):
    d = labelled_dir(tmp_path, judge=None)
    records = []
    for n in (1, 2, 3):
        override = {"faithful": True} if n < 3 else {}
        jmod.validate(d, backend=TruthJudge(override), runs_dir=tmp_path / "runs")
        res = agmod.compute(d)
        assert res["iteration"] == n
        agmod.write_agreement(res, d)
        agmod.write_agreement(agmod.compute(d), d)                 # a rerun of one iteration appends nothing
        data = json.loads((d / "agreement.json").read_text())
        assert [i["iteration"] for i in data["iterations"]] == list(range(1, n + 1))
        assert data["iterations"][:-1] == records                  # earlier records never rewritten
        records = data["iterations"]
    assert [r["judge_validated"] for r in records] == [False, False, True]
    assert "judge_recall_unfaithful" in records[0]["failed"]
    backend = TruthJudge()
    with pytest.raises(jmod.ValidateRefused, match="3 iterations"):
        jmod.validate(d, backend=backend, runs_dir=tmp_path / "runs")
    assert backend.calls == 0


def test_agreement_cli_writes_agreement_json(tmp_path, capsys):
    d = labelled_dir(tmp_path)
    assert jmod.main(["--agreement", "--labels-dir", str(d)]) == 0
    data = json.loads((d / "agreement.json").read_text())
    for key in ("n_cases", "pairs", "ties", "judge_accuracy", "judge_recall", "conditions", "judge_validated",
                "validated_at", "judge_prompt_sha", "iterations"):
        assert key in data
    assert data["pairs"]["judge~labeller_a"] == {"n": 40, "agree_correct": 1.0, "agree_faithful": 1.0,
                                                 "kappa_correct": 1.0, "kappa_faithful": 1.0}
    assert len(data["conditions"]) == 9 and data["judge_validated"] is True


@pytest.mark.skipif(not (LABELS_DIR / "judge.yaml").exists(), reason="eval/labels/judge.yaml not committed yet")
def test_ordering_on_the_committed_label_files():
    audits = {x: json.loads((LABELS_DIR / f"labeller_{x}_audit.json").read_text()) for x in "ab"}
    judge_data = yaml.safe_load((LABELS_DIR / "judge.yaml").read_text())
    agreement_data = json.loads((LABELS_DIR / "agreement.json").read_text())
    assert all(a["ok"] is True and a["prompt_matches"] is True for a in audits.values())
    assert audits["a"]["subagent_id"] != audits["b"]["subagent_id"]
    for x, a in audits.items():
        finished = agmod.parse_ts(a["finished_at"])
        assert finished < agmod.parse_ts(judge_data["validated_at"])
        assert finished < agmod.parse_ts(agreement_data["validated_at"])
        sha = hashlib.sha256((LABELS_DIR / f"labeller_{x}.yaml").read_bytes()).hexdigest()
        assert sha == a["labels_sha256"]
    cases = agmod.load_cases(LABELS_DIR)
    blind_to_case = {c["blind_id"]: c["case_id"] for c in cases}
    for x in "ab":
        assert len(agmod.load_labels(LABELS_DIR / f"labeller_{x}.yaml", blind_to_case, complete=True)) == len(cases)
    human = (LABELS_DIR / "human.yaml").read_text()
    assert (yaml.safe_load(human) or []) == [] and human.startswith(bmod.HUMAN_HEADER)
