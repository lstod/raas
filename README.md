# raas

## Release gate

Every pull request and every push to `main` runs `.github/workflows/ci.yml`: it builds the index, runs the
tests, a sampled leak sweep and the retrieval eval, decides from the eval fingerprints whether the paid answer
eval has to run, and ends with `python -m eval.gate`.

- The gate reads its rules (`eval/gate.yaml`), the baseline (`eval/baseline.json`) and the judge agreement
  (`eval/labels/agreement.json`) from the base ref with `git show`: `HEAD^1` on a pull request,
  `github.event.before` on a push to `main`. A PR that edits any of those files is still scored against the
  base's copies. A PR that changes only `eval/baseline.json` pays like any other PR (see below), is scored
  against the base's baseline (or reported as `no_baseline` when the base has none) and reports
  `new_baseline_valid`.
- After a merge that changes the corpus fingerprint, the base's baseline no longer validates, so every PR,
  including the rebaseline PR that replaces it, fails with `baseline_invalid` until the new baseline is on
  `main`. That rebaseline PR is merged through the red gate after review.
- Pushes to `main` never pay. Every PR that runs CI pays for one
  `eval.run --model real --judge real --max-usd 1.5`, including a PR that changes only `eval/baseline.json`:
  the rule is to pay unless both fingerprints equal the baseline's (or, for a baseline PR, the new file's),
  and `prompt_fingerprint` differs on every fresh index build (see the limitation below).
- Rebaseline: dispatch `baseline.yml` (Actions -> baseline -> Run workflow) after any merge to `main` that
  changes `code_fingerprint`, `config_hash`, `judge_prompt_sha`, `eval/agent_cases.yaml` or the corpus
  fingerprint (`prompt_fingerprint` alone differs on every fresh index build). It builds `eval/baseline.json`
  from 3 paid runs on `main` (`eval.baseline --runs 3 --max-usd 4.5`) and uploads it as the `baseline`
  artifact; commit that file through a normal PR, whose gate must report `new_baseline_valid: true`.
- CI spend: `uv run python -m eval.ci_costs --all` sums the `costs` artifacts of every `ci.yml` and
  `baseline.yml` run into `docs/evidence/ci-costs.json`.
- Limitation: every PR that touches a non-doc path runs the paid eval (~USD 0.5, ~6 extra Actions minutes)
  because HNSW graphs differ between builds.
- Limitation: on the free plan for private repositories the gate can't be made a required check, so a red
  gate doesn't block the merge button. Edits to the workflows, `eval/gate.yaml` and the gate code are
  therefore enforced by review, not by CI.
