"""Medical RAG demo: a question in, the answer and its sources out.

Gradio serves the page and runs ask() on the server, which calls pipeline.answer(question, config)
(contract C6). The page itself (HTML, CSS, JS) lives in ui/, next to src/. The pipeline module comes
from the APP_PIPELINE environment variable (default "pipeline"), so a local stub can stand in for
Ollama, the models and the index.
Run from 03_CODE/:  python src/app.py
"""

import importlib
import os
from pathlib import Path
from typing import Any

import gradio as gr

import config

pipeline = importlib.import_module(os.environ.get("APP_PIPELINE", "pipeline"))

UI = Path(__file__).resolve().parent.parent / "ui"  # ui/ sits next to src/, not inside it
UNAVAILABLE = "unavailable"
GATES = {"on": ("With refusal gate", True), "off": ("Without refusal gate", False)}
DEFAULT_GATE = "on"
# Retrieval mode -> (button label, Sources score column label). The column shows whatever score the
# retriever ranked by, as the pipeline returns it in sources[i]["score"] (see retrieve.py):
#   dense          -> Chroma cosine similarity (1 - distance)
#   hybrid         -> reciprocal-rank-fusion score, sum of 1 / (60 + rank) over the dense and BM25 lists
#   hybrid_rerank  -> cross-encoder (bge-reranker-v2-m3) score, which replaces the RRF score
RETRIEVAL = {
    "dense": ("Dense", "Dense similarity"),
    "hybrid": ("Hybrid (BM25 + dense)", "RRF score"),
    "hybrid_rerank": ("Hybrid + rerank", "Reranker score"),
}
DEFAULT_RETRIEVAL = "dense"  # stays dense unless the team picks C3 as the final configuration
SCORE_DECIMALS = 4  # raw scores, never a percentage; RRF scores differ only in the 4th decimal
# Model choice -> (button label, Ollama model name passed to pipeline.answer as config["model"]).
MODELS = {
    "llama3": ("Llama 3", "llama3"),
    "mistral": ("Mistral 7B", "mistral:7b"),
}
DEFAULT_MODEL = next((key for key, (_, name) in MODELS.items() if name == config.DEFAULT_LLM), "llama3")
FONTS = ('<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Geist:wght@400;500;700'
         '&family=Source+Serif+4:opsz,wght@8..60,400;8..60,600&display=swap">')


def number(value: Any) -> float | None:
    """Return the value as a float, or None when it is missing or not a number."""
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def status(result: dict[str, Any]) -> tuple[str, str]:
    """Return the status kind (ok, refused, error) and its one-line text."""
    refused = result.get("refused")
    if refused is None:
        return "error", f"Status {UNAVAILABLE}"
    if not refused:
        return "ok", "Answered"
    config = result.get("config") or {}
    top, tau = number(result.get("top_score")), number(config.get("tau"))
    if config.get("use_refusal_gate") and top is not None and tau is not None and top < tau:
        return "refused", "Refused by the gate: no passage is close enough to the question"
    if config.get("use_refusal_gate") and not result.get("sources"):
        return "refused", "Refused by the gate (no passages were retrieved)"
    return "refused", "Refused by the model (the documents do not contain the answer)"


def ask(question: str, gate: str = DEFAULT_GATE, retrieval: str = DEFAULT_RETRIEVAL,
        model: str = DEFAULT_MODEL) -> dict[str, Any]:
    """Run the pipeline once and return what the page shows; an error becomes a status, never a traceback."""
    if not isinstance(question, str) or not question.strip():
        return {"kind": "empty", "status": "Please type a question"}
    if gate not in GATES or retrieval not in RETRIEVAL or model not in MODELS:
        return {"kind": "error", "status": f"Error: unknown mode {gate!r} / {retrieval!r} / {model!r}"}
    use_gate = GATES[gate][1]
    retrieval = retrieval if use_gate else "dense"  # without the gate, retrieval is always dense
    try:
        result = pipeline.answer(question.strip(), {"retrieval": retrieval, "use_refusal_gate": use_gate,
                                                    "model": MODELS[model][1]})
    except Exception as error:  # any pipeline failure is shown in the status line
        return {"kind": "error", "status": f"Error: {error}"}
    kind, text = status(result)
    run = result.get("config") or {}
    ran = run.get("retrieval") if run.get("retrieval") in RETRIEVAL else retrieval  # the mode that produced the scores
    sources = []
    for s in result.get("sources") or []:
        score = number(s.get("score"))
        sources.append({
            "source": str(s.get("source", UNAVAILABLE)),
            "page": str(s.get("page", UNAVAILABLE)),
            "score": UNAVAILABLE if score is None else f"{score:.{SCORE_DECIMALS}f}",  # raw value, as returned
        })
    return {
        "kind": kind,
        "status": text,
        # The similarity line is always the pipeline's top_score (the dense top-1 cosine the refusal gate uses),
        # never a source score: with Hybrid or Hybrid + rerank the Sources column holds a different score.
        "gate": {"on": bool(run.get("use_refusal_gate")), "score": number(result.get("top_score")),
                 "tau": number(run.get("tau")), "k": run.get("k")},
        "answer": str(result.get("answer", UNAVAILABLE)),
        "sources": sources,
        "score_label": RETRIEVAL[ran][1],
        "seconds": number(result.get("latency_s")),
    }


def submit(args: list[str]) -> dict[str, Any]:
    """The page's server function: Gradio passes the JS call's arguments as one list."""
    return ask(*args)


with gr.Blocks(title="Medical RAG — WHO and PubMed documents") as demo:
    gr.HTML(
        html_template=(UI / "page.html").read_text(encoding="utf-8"),
        js_on_load=(UI / "page.js").read_text(encoding="utf-8"),
        server_functions=[submit],
        apply_default_css=False,
        gates=[[key, label] for key, (label, _) in GATES.items()],
        default_gate=DEFAULT_GATE,
        retrievals=[[mode, label] for mode, (label, _) in RETRIEVAL.items()],
        default_retrieval=DEFAULT_RETRIEVAL,
        models=[[key, label] for key, (label, _) in MODELS.items()],
        default_model=DEFAULT_MODEL,
    )


if __name__ == "__main__":
    demo.launch(share=False, css_paths=[UI / "page.css"], head=FONTS, footer_links=[])
