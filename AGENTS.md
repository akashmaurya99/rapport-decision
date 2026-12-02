<!-- archgen:start (managed block - do not edit between markers) -->
<!-- archgen:block v0.1.7 -->
# ArchGen - Architecture Generation & Autonomous Task Execution

This project uses the **archgen** skill, installed at `.agents/skills/archgen/`.

**Before running any archgen workflow, read its instructions:**
read `.agents/skills/archgen/SKILL.md` first - it defines every mode, gate, and rule.

Quick triggers:
- "generate architecture for X" -> greenfield GENERATE mode
- "add feature X" -> BROWNFIELD survey-first mode (analyzes this codebase)
- "start work" -> execute pending tasks in `.archgen/*/tasks.yaml` wave-by-wave
- "roll back ..." / "install mcp ..." / "fetch design skill" -> auxiliary modes

Rules of the road:
- Generated artifacts live ONLY under `.archgen/<slug>/`
- Never hand-edit task statuses - call the `archgen_tasks` MCP tool (comment-safe)
- Two gates before any execution: verifier approval, then human approval

## Features registry

<!-- archgen:features:start -->
| Feature | Status | Updated |
| --- | --- | --- |
| rapport | done | 2026-11-20 |
<!-- archgen:features:end -->
<!-- archgen:end -->

## RAPPORT v2 (current codebase)

- Release: **v2.1.0**, 49,637,382 parameters, trained from scratch.
- Implementation: `src/v2/` (model, tokenizer, data, losses, metrics,
  calibration, predictor, policy, bundle integrity).
- Pipeline: `scripts/v2/` (corpus, tokenizer, MLM pretraining, SFT, evaluation,
  export, CLI, verifier).
- Tests: `tests/v2/` — **65 tests**. Run `make test`.
- Docs: `docs/V2_ARCHITECTURE.md`, `MODEL_CARD.md`, `DEPLOYMENT.md`,
  `V2_FINAL_REPORT.md`, `CHANGELOG.md`.
- No pretrained weights. The tokenizer and the MLM stage are trained from
  scratch on the project corpus.
- Supported heads: probability, abstention, preference (review-only).
  Experimental: choice, scoring, risk. `>90%` overall is not achieved.
- v1 is removed; it is preserved only as the `v1-final` git tag. Do not
  reintroduce it.
