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

- Implementation: `src/v2/` (model, tokenizer, data, losses, metrics, calibration).
- Pipeline: `scripts/v2/` (corpus, tokenizer, MLM pretraining, SFT, evaluation).
- Tests: `tests/v2/`. Run `make test`.
- Design and root-cause analysis: `docs/V2_ARCHITECTURE.md`.
- No pretrained weights. The tokenizer and the MLM stage are trained from
  scratch on the project corpus.
- The v1 marker/cosine implementation is removed; it is preserved only as the
  `v1-final` git tag. Do not reintroduce it.
