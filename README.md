# raas

## Release gate

Every pull request and every push to `main` runs `.github/workflows/ci.yml`: it builds the index, runs the
tests, a sampled leak sweep and the retrieval eval, decides from the eval fingerprints whether the paid answer
eval has to run, and ends with `python -m eval.gate`.

- The gate reads its rules (`eval/gate.yaml`), the baseline (`eval/baseline.json`) and the judge agreement
  (`eval/labels/agreement.json`) from the base ref with `git show`: `HEAD^1` on a pull request,
  `github.event.before` on a push to `main`. A PR that edits any of those files is still scored against the
  base's copies; a PR that changes only `eval/baseline.json` is scored from the new file once it validates.
- Pushes to `main` never pay; a PR pays for one `eval.run --model real --judge real --max-usd 1.5` only when
  its `prompt_fingerprint`, `code_fingerprint` or corpus fingerprint differs from the base's baseline.
- Rebaseline: after any merge to `main` that changes `prompt_fingerprint` or `code_fingerprint`, dispatch
  `baseline.yml` (Actions -> baseline -> Run workflow). It builds `eval/baseline.json` from 3 paid runs on
  `main` (`eval.baseline --runs 3 --max-usd 4.5`) and uploads it as the `baseline` artifact; commit that file
  through a normal PR, whose gate must report `new_baseline_valid: true`.
- CI spend: `uv run python -m eval.ci_costs --all` sums the `costs` artifacts of every `ci.yml` and
  `baseline.yml` run into `docs/evidence/ci-costs.json`.
- Limitation: on the free plan for private repositories the gate can't be made a required check, so a red
  gate doesn't block the merge button. Edits to the workflows, `eval/gate.yaml` and the gate code are
  therefore enforced by review, not by CI.
