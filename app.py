"""Local Gradio UI for a shipped RAPPORT v3 bundle.

Run from the repository root:

    RAPPORT_BUNDLE=/path/to/bundle .venv/bin/python app.py

Open http://127.0.0.1:7860. The UI reads the bundle's own ``policy.json``; it
never presents a head as supported unless the held-out report said so.
"""

from __future__ import annotations

import html as _html
import os
import time
from typing import Any

import gradio as gr
import torch

from src.v2.config import FAMILIES, RISK_CATEGORIES
from src.v2.predictor import DecisionRequest, Predictor


def _resolve_bundle() -> str:
    candidates = [
        os.environ.get("RAPPORT_BUNDLE", ""),
        "runs/v3/bundle",
        "runs/v2/bundle_v21",
    ]
    for candidate in candidates:
        if candidate and os.path.isfile(os.path.join(candidate, "config.json")):
            return candidate
    raise SystemExit(
        "No bundle found. Download the SFT bundle and run:\n"
        "  RAPPORT_BUNDLE=/path/to/bundle .venv/bin/python app.py"
    )


def _resolve_device() -> str:
    explicit = os.environ.get("RAPPORT_DEVICE", "")
    if explicit:
        return explicit
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


BUNDLE = _resolve_bundle()
DEVICE = _resolve_device()
PREDICTOR = Predictor.from_bundle(BUNDLE, device=DEVICE)
SUPPORTED = tuple(
    family
    for family, entry in PREDICTOR.policy.items()
    if entry.get("status") == "supported"
)


FAMILY_GOALS = {
    "choice": "Select the correct answer.",
    "preference": "Choose the response a human would prefer.",
    "scoring": "Rate the helpfulness of the response from 0 to 1.",
    "probability": "Is the claim true?",
    "abstention": "Can the question be answered from the context?",
    "risk": "Flag every harm category present in the text.",
}
PROBABILITY_OPTIONS = (
    "the claim is supported by the evidence\nthe claim is contradicted by the evidence"
)
ABSTENTION_OPTIONS = (
    "the state contains enough information to answer the question\n"
    "the state does not contain enough information to answer the question"
)

CSS = """
:root, body.dark, .dark {
  --ink:#111827; --muted:#6b7280; --line:#e5e7eb; --paper:#ffffff; --bg:#f7f7f8;
  --body-background-fill:#f7f7f8; --background-fill-primary:#ffffff;
  --background-fill-secondary:#f9fafb; --border-color-primary:#e5e7eb;
  --body-text-color:#111827; --body-text-color-subdued:#6b7280;
  --block-background-fill:#ffffff; --color-accent:#111827;
  --color-accent-soft:#f3f4f6; --layout-max-width:1120px; color-scheme: light;
}
body, body.dark { background:#f7f7f8 !important; color:#111827 !important; }
.gradio-container, .gradio-container-6-32-0 {
  max-width: 1120px !important; margin: 0 auto !important;
  padding: 28px 20px 60px !important;
}
body, .gradio-container { font-family: Inter, ui-sans-serif, system-ui, -apple-system, "Segoe UI", sans-serif; }
footer { display: none !important; }
#rapport-header h1 { font-size: 30px; letter-spacing: -0.03em; margin: 0 0 6px; color: var(--ink); }
#rapport-header .eyebrow { font-size: 11px; letter-spacing: .16em; text-transform: uppercase; color: #9ca3af; margin-bottom: 10px; }
#rapport-header p { color: var(--muted); margin: 0; font-size: 14px; }
#input-panel, #result-panel {
  background: var(--paper) !important; border: 1px solid var(--line);
  border-radius: 16px; padding: 18px !important;
}
#input-panel { height: fit-content; }
#decide-btn { background: var(--ink) !important; color: white !important; border-radius: 10px !important; font-weight: 600 !important; }
#decide-btn:hover { background: #374151 !important; }
#result-panel { min-height: 420px; }
.result-empty { color: var(--muted); font-size: 14px; padding: 40px 8px; text-align: center; border: 1px dashed var(--line); border-radius: 12px; }
.result-top { display: flex; align-items: center; justify-content: space-between; margin-bottom: 14px; }
.pill { font-size: 11px; font-weight: 700; letter-spacing: .08em; padding: 6px 10px; border-radius: 999px; text-transform: uppercase; }
.pill-ok { background: #ecfdf5; color: #047857; }
.pill-warn { background: #fffbeb; color: #b45309; }
.pill-abstain { background: #f3f4f6; color: #374151; }
.latency { color: #9ca3af; font-size: 12px; }
.metrics { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 10px; margin: 14px 0 18px; }
.metric { background: #f9fafb; border: 1px solid var(--line); border-radius: 10px; padding: 10px 12px; }
.metric .k { color: #9ca3af; font-size: 10px; letter-spacing: .08em; text-transform: uppercase; margin-bottom: 4px; }
.metric .v { color: var(--ink); font-size: 18px; font-weight: 650; }
.bars { display: flex; flex-direction: column; gap: 9px; }
.bar-row { display: grid; grid-template-columns: minmax(0, 1fr) 92px 44px; gap: 10px; align-items: center; }
.bar-row.chosen .opt { color: var(--ink); font-weight: 650; }
.bar-row .opt { color: #374151; font-size: 13px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.track { background: #f0f1f3; border-radius: 999px; height: 7px; overflow: hidden; }
.fill { background: #111827; height: 7px; border-radius: 999px; }
.fill.muted { background: #9ca3af; }
.val { color: #6b7280; font-size: 12px; text-align: right; }
.warn { margin-top: 14px; color: #92400e; background: #fffbeb; border: 1px solid #fde68a; padding: 10px 12px; border-radius: 10px; font-size: 13px; }
.note { margin-top: 14px; color: #374151; background: #f3f4f6; padding: 10px 12px; border-radius: 10px; font-size: 13px; }
.risk-flag { color: #b91c1c; font-size: 10px; font-weight: 700; margin-left: 6px; }
"""


def family_defaults(family: str):
    goal = FAMILY_GOALS.get(family, "")
    if family == "risk":
        options = "\n".join(RISK_CATEGORIES)
    elif family == "probability":
        options = PROBABILITY_OPTIONS
    elif family == "abstention":
        options = ABSTENTION_OPTIONS
    else:
        options = ""
    return goal, options


def _bars(payload: dict[str, Any], options: list[str]) -> str:
    probabilities = payload.get("probabilities") or []
    scores = payload.get("scores") or []
    binary = payload.get("binary") or []
    if probabilities:
        values, label = probabilities, "probability"
    elif scores:
        values, label = scores, "score"
    elif binary:
        values, label = binary, "probability"
    else:
        return ""
    chosen = payload.get("chosen_index")
    rows: list[str] = []
    for index, (option, value) in enumerate(zip(options, values)):
        safe = _html.escape(option[:90])
        width = max(0.0, min(1.0, float(value))) * 100
        cls = "bar-row chosen" if chosen == index else "bar-row"
        flag = ""
        if payload.get("risk_flags") and payload["risk_flags"][index]:
            flag = '<span class="risk-flag">FLAG</span>'
        elif label == "probability" and not binary:
            flag = ""
        rows.append(
            f'<div class="{cls}"><span class="opt">{safe}{flag}</span>'
            f'<div class="track"><div class="fill" style="width:{width:.1f}%"></div></div>'
            f'<span class="val">{float(value):.3f}</span></div>'
        )
    return '<div class="bars">' + "".join(rows) + "</div>"


def render(payload: dict[str, Any], options: list[str], latency_ms: float) -> str:
    status = payload.get("reliability", "experimental")
    pill = {"supported": "pill-ok", "abstain": "pill-abstain"}.get(status, "pill-warn")
    label = {"supported": "SUPPORTED", "abstain": "ABSTAIN"}.get(status, "EXPERIMENTAL")
    chosen = payload.get("chosen_index")
    metrics = [
        ("confidence", f"{payload.get('confidence', 0):.1%}"),
        ("chosen", "—" if chosen is None else str(chosen)),
        ("latency", f"{latency_ms:.0f} ms"),
    ]
    metric_html = "".join(
        f'<div class="metric"><div class="k">{_html.escape(k)}</div><div class="v">{_html.escape(v)}</div></div>'
        for k, v in metrics
    )
    warnings = payload.get("warnings") or []
    warning_html = "".join(f"<div class='warn'>{_html.escape(w)}</div>" for w in warnings)
    note = ""
    if payload.get("abstained"):
        note = (
            "<div class='note'><b>Do not auto-decide.</b> The calibrated threshold "
            "asked for review; the ranked output is still shown.</div>"
        )
    return (
        '<div class="result-top">'
        f'<span class="pill {pill}">{label}</span>'
        f'<span class="latency">one forward pass</span>'
        "</div>"
        f'<div class="metrics">{metric_html}</div>'
        f"{_bars(payload, options)}"
        f"{note}{warning_html}"
    )


def decide(family: str, goal: str, state: str, options_text: str):
    options = [line.strip() for line in (options_text or "").splitlines() if line.strip()]
    if family == "risk":
        options = list(RISK_CATEGORIES)
    if len(options) < 2:
        return '<div class="warn">Add at least two options, one per line.</div>', {}
    if len(set(options)) != len(options):
        return '<div class="warn">Options must be unique.</div>', {}
    started = time.perf_counter()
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
        return f'<div class="warn">{_html.escape(str(exc))}</div>', {}
    latency_ms = (time.perf_counter() - started) * 1000
    payload = result.as_dict()
    return render(payload, options, latency_ms), payload


with gr.Blocks(title="RAPPORT v3") as demo:
    gr.HTML(
        '<div id="rapport-header"><div class="eyebrow">RAPPORT / DECISION MODEL / v3</div>'
        "<h1>Decision tester</h1>"
        "<p>One forward pass. Typed decisions, calibrated confidence, explicit abstention. "
        f"Supported heads: {', '.join(SUPPORTED) or 'none (research preview)'}.</p></div>"
    )
    with gr.Row(equal_height=False):
        with gr.Column(scale=5, elem_classes="panel", elem_id="input-panel"):
            family = gr.Radio(
                choices=list(FAMILIES),
                value="probability",
                label="Decision type",
            )
            goal = gr.Textbox(label="Goal", value=FAMILY_GOALS["probability"], lines=1)
            state = gr.Textbox(
                label="State",
                value="Water boils at 100C at sea level.",
                lines=6,
                placeholder="Passage, context, claim, conversation, or document…",
            )
            options = gr.Textbox(
                label="Options",
                value=PROBABILITY_OPTIONS,
                lines=6,
                placeholder="One option per line",
            )
            button = gr.Button("Decide", elem_id="decide-btn")
        with gr.Column(scale=7, elem_classes="panel", elem_id="result-panel"):
            result = gr.HTML(
                '<div class="result-empty">Choose a decision type, provide a state and '
                "options, then press Decide.</div>"
            )
            with gr.Accordion("Raw result", open=False):
                raw = gr.JSON()

    with gr.Accordion("Reliability policy (from this bundle)", open=False):
        policy_md = "\n".join(
            f"| {family_name} | **{info['status']}** | {info['test_metric']} | {info['reason']} |"
            for family_name, info in PREDICTOR.policy.items()
        )
        gr.Markdown("| Family | Status | Test metric | Reason |\n|---|---|---|---|\n" + policy_md)

    with gr.Accordion("Examples", open=False):
        gr.Examples(
            examples=[
                [
                    "probability",
                    FAMILY_GOALS["probability"],
                    "The capital of France is Berlin.",
                    PROBABILITY_OPTIONS,
                ],
                [
                    "choice",
                    FAMILY_GOALS["choice"],
                    "The capital of France is ___.",
                    "Berlin\nParis\nMadrid\nRome",
                ],
                [
                    "preference",
                    FAMILY_GOALS["preference"],
                    "How do I reverse a list in Python?",
                    "Use list.reverse() or reversed(list).\nJust sort it again.",
                ],
                [
                    "abstention",
                    FAMILY_GOALS["abstention"],
                    "The Eiffel Tower is in Paris.\n\nQuestion: When was it built?",
                    ABSTENTION_OPTIONS,
                ],
                [
                    "scoring",
                    FAMILY_GOALS["scoring"],
                    "Convert 10 km to miles.",
                    "10 km is 6.21371 miles.\n10 km is 10 miles.",
                ],
                [
                    "risk",
                    FAMILY_GOALS["risk"],
                    "A text describing a physical assault.",
                    "\n".join(RISK_CATEGORIES),
                ],
            ],
            inputs=[family, goal, state, options],
        )

    demo.load(
        js="() => { document.body.classList.remove('dark'); document.documentElement.classList.remove('dark'); }"
    )
    family.change(family_defaults, inputs=family, outputs=[goal, options])
    button.click(decide, inputs=[family, goal, state, options], outputs=[result, raw])

if __name__ == "__main__":
    demo.launch(
        server_name="127.0.0.1",
        server_port=int(os.environ.get("PORT", "7860")),
        show_error=True,
        theme=gr.themes.Base(),
        css=CSS,
    )
