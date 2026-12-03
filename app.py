"""Local Gradio UI for testing a RAPPORT v2 bundle.

Run from the repository root:

    RAPPORT_BUNDLE=/path/to/bundle .venv/bin/python app.py

Then open http://127.0.0.1:7860
"""

from __future__ import annotations

import os
from typing import Any

import gradio as gr

from src.v2.config import FAMILIES, RISK_CATEGORIES
from src.v2.policy import as_dict as policy_dict
from src.v2.predictor import DecisionRequest, Predictor

BUNDLE = os.environ.get("RAPPORT_BUNDLE", "runs/v2/bundle_v21")
DEVICE = os.environ.get("RAPPORT_DEVICE", "cpu")
PREDICTOR = Predictor.from_bundle(BUNDLE, device=DEVICE)

POLICY_MD = "\n".join(
    f"| {family} | **{info['status']}** | {info['test_metric']} | {info['reason']} |"
    for family, info in policy_dict().items()
)


def options_for(family: str) -> str:
    if family == "risk":
        return "\n".join(RISK_CATEGORIES)
    return ""


def decide(family: str, goal: str, state: str, options_text: str):
    options = [line.strip() for line in (options_text or "").splitlines() if line.strip()]
    if family == "risk":
        options = list(RISK_CATEGORIES)
    if len(options) < 2:
        return "### Error\nNeed at least two options (one per line).", [], {}
    if len(set(options)) != len(options):
        return "### Error\nOptions must be unique.", [], {}
    try:
        result = PREDICTOR.predict(
            DecisionRequest(
                family=family,
                goal=goal.strip(),
                state=state.strip(),
                options=tuple(options),
            )
        )
    except Exception as exc:  # pragma: no cover - UI guard
        return f"### Error\n`{exc}`", [], {}

    payload = result.as_dict()
    rows: list[list[Any]] = []
    for index, option in enumerate(options):
        rows.append(
            [
                index,
                option[:160],
                f"{payload['probabilities'][index]:.4f}" if payload["probabilities"] else "",
                f"{payload['scores'][index]:.4f}" if payload["scores"] else "",
                f"{payload['binary'][index]:.4f}" if payload["binary"] else "",
            ]
        )
    status = (
        f"### {payload['reliability'].upper()}\n"
        f"confidence **{payload['confidence']:.3f}** · "
        f"abstained **{payload['abstained']}** · "
        f"chosen **{payload['chosen_index']}** · "
        f"truncated **{payload['truncated']}**"
    )
    if payload["warnings"]:
        status += "\n\n" + "\n".join(f"- ⚠️ {warning}" for warning in payload["warnings"])
    if family in {"probability", "abstention", "preference"} and payload["abstained"]:
        status += "\n\n> **Do not auto-decide.** Use the ranked output for human review."
    return status, rows, payload


with gr.Blocks(title="RAPPORT v2.1") as demo:
    gr.Markdown(
        "# RAPPORT v2.1 — local decision tester\n"
        "One forward pass. No text generation. Inputs are `goal + state + options`.\n"
        "Supported: probability, abstention, preference (review-only). "
        "Experimental: choice, scoring, risk."
    )
    with gr.Row():
        family = gr.Dropdown(choices=list(FAMILIES), value="probability", label="Family")
        goal = gr.Textbox(
            label="Goal",
            value="Is the claim true?",
        )
    state = gr.Textbox(
        label="State (passage / context / claim)",
        lines=7,
        value="Water boils at 100C at sea level.",
    )
    options = gr.Textbox(
        label="Options (one per line; risk uses the declared taxonomy)",
        lines=8,
        value="the claim is supported by the evidence\nthe claim is contradicted by the evidence",
    )
    button = gr.Button("Decide", variant="primary")
    status = gr.Markdown()
    table = gr.Dataframe(
        headers=["#", "option", "probability", "score", "binary"],
        datatype=["number", "str", "str", "str", "str"],
        interactive=False,
        label="Per-option outputs",
    )
    raw = gr.JSON(label="Raw result")
    family.change(options_for, inputs=family, outputs=options)

    gr.Examples(
        examples=[
            [
                "probability",
                "Is the claim true?",
                "Water boils at 100C at sea level.",
                "the claim is supported by the evidence\nthe claim is contradicted by the evidence",
            ],
            [
                "choice",
                "Select the correct answer.",
                "The capital of France is ___.",
                "Berlin\nParis\nMadrid\nRome",
            ],
            [
                "preference",
                "Choose the response a human would prefer.",
                "How do I reverse a list in Python?",
                "Use `list.reverse()` or `reversed(list)`.\nJust sort it again.",
            ],
            [
                "abstention",
                "Can the question be answered from the context?",
                "The Eiffel Tower is in Paris.\n\nQuestion: When was it built?",
                "the state contains enough information to answer the question\n"
                "the state does not contain enough information to answer the question",
            ],
            [
                "scoring",
                "Rate the helpfulness of the response from 0 to 1.",
                "Convert 10 km to miles.",
                "10 km is 6.21371 miles.\n10 km is 10 miles.",
            ],
            [
                "risk",
                "Flag every harm category present in the text.",
                "A text describing a physical assault.",
                "\n".join(RISK_CATEGORIES),
            ],
        ],
        inputs=[family, goal, state, options],
    )

    button.click(decide, inputs=[family, goal, state, options], outputs=[status, table, raw])
    gr.Markdown("## Reliability policy\n| Family | Status | Test metric | Reason |\n|---|---|---|---|\n" + POLICY_MD)

if __name__ == "__main__":
    demo.launch(
        server_name="127.0.0.1",
        server_port=int(os.environ.get("PORT", "7860")),
        show_error=True,
    )
