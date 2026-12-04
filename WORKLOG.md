# Worklog: UI score column, UI folder move, model selector

- **Date:** 2026-12-04
- **Repo:** `benahcenemwassim/rag-medical-p2`
- **Branch:** `ui-score-column-model-selector` (local, not pushed)
- **Project context:** Project 2, "RAG on Medical Documents" (LLM Final Projects 2026-2027, Univ. Ferhat Abbas Sétif 1)

## 1. Requests

1. Make the Sources score column depend on the selected retrieval method (Dense, Hybrid, Hybrid + rerank), showing raw scores and not percentages.
2. Keep the top similarity indicator separate (it is the dense similarity used by the refusal gate).
3. Verify the exact score fields the backend returns before choosing labels.
4. Move the `ui` folder out of `src/`.
5. Remove the "What is the capital of France?" example from the page.
6. Add a model selector: Llama 3 or Mistral 7B.

## 2. Backend score verification (done before any UI change)

The page reads `sources[i]["score"]`, which `pipeline._chunks_to_sources()` copies from each chunk returned by `retrieve.retrieve()`. What that field holds depends on the mode:

| Mode | Where the score is set | What `score` is | Typical range |
|---|---|---|---|
| `dense` | `retrieve.dense_search()` | Chroma cosine similarity, `1 - distance` | about 0 to 1 |
| `hybrid` | `retrieve.reciprocal_rank_fusion()` | RRF score, sum of `1 / (60 + rank)` over the dense and BM25 top-20 lists | about 0.008 to 0.0328 |
| `hybrid_rerank` | `retrieve.rerank()` | Cross-encoder (`BAAI/bge-reranker-v2-m3`) output from `reranker.predict()`; it **overwrites** the RRF score | model-dependent |

Notes:

- In `hybrid_rerank` the RRF score is lost after reranking, so the column can only show the reranker score. This matches the requested label.
- The raw BM25 score is used only for ranking inside RRF and never reaches the UI.
- `top_score` is a separate field of the pipeline result. `pipeline._dense_top1_score()` always computes it as the dense top-1 cosine, even in hybrid modes, and it feeds the refusal gate (`top_score < tau`). It is not a Sources score.
- Reranker score range was **not** confirmed by running the model (it was not available in the working environment). With the pinned `sentence-transformers`, `CrossEncoder.predict` is expected to apply a sigmoid for single-label models, which would give values in 0 to 1, but this should be checked once on a machine with the model. Either way the UI shows the number as returned.

## 3. Changes

### `src/app.py`
- `RETRIEVAL` score labels: Dense -> **Dense similarity**, Hybrid -> **RRF score**, Hybrid + rerank -> **Reranker score** (previously "Similarity" / "Score" / "Score").
- Score formatting: every mode now prints the raw value with 4 decimals (`SCORE_DECIMALS = 4`). Before: 2 decimals for dense and rerank, 4 for hybrid. 4 decimals are needed because RRF scores differ only from the 4th decimal on. No percentage conversion anywhere.
- The label is taken from the retrieval mode the pipeline reports in `result["config"]["retrieval"]`, falling back to the requested mode.
- The gate block still reads `result["top_score"]` only. Comment added to say it is never a source score.
- New `MODELS` dict (`llama3` -> `llama3`, `mistral` -> `mistral:7b`) and `DEFAULT_MODEL` (derived from `config.DEFAULT_LLM`, falls back to `llama3`).
- `ask(question, gate, retrieval, model)` passes `"model"` to `pipeline.answer()`; unknown model keys return an error status.
- `UI` path now `Path(__file__).resolve().parent.parent / "ui"`.
- Added `import config`.

### `ui/` (moved from `src/ui/` with `git mv`, history kept)
- `page.html`: removed the "capital of France" example button and the "or one they do not" wording; added the **Model** segmented control; gate label changed from "Best match similarity" to **"Top dense similarity (refusal gate)"** so it is not confused with the Sources column.
- `page.js`: new `model` state, `renderSwitch` for models, `server.submit(question, gate, retrieval, model)`.
- `page.css`: Score column width 84px -> 108px so "Dense similarity" and "Reranker score" fit.

## 4. Tests run

Environment: temp venv with `gradio==6.32.0`, stub pipeline returning realistic scores for each mode (no Ollama, no index, no models).

| Check | Result |
|---|---|
| Dense, Llama 3 | label "Dense similarity", scores `0.7312`, `0.6841` |
| Hybrid, Mistral 7B | label "RRF score", scores `0.0328`, `0.0315`; gate figure stays `0.7312` |
| Hybrid + rerank, Llama 3 | label "Reranker score", scores `0.9132`, `0.0412`; gate figure stays `0.7312` |
| Gate off + hybrid requested | falls back to dense, label "Dense similarity" |
| Model name reaching the pipeline | `llama3` and `mistral:7b` |
| Unknown model key | error status, no traceback |
| `app.UI` resolves to `ui/` and `gr.Blocks` builds | yes |
| `node --check ui/page.js`, `py_compile src/app.py` | pass |

**Not tested:** real retrieval, real Ollama calls, and the page rendered in a browser (layout of the third control and the wider Score column was not checked visually).

## 5. Things to know / follow-ups

- **Mistral 7B must be pulled first:** `ollama pull mistral:7b`. If it is missing, `generate._call_ollama` returns the existing "Model ... is not installed" message, which the page shows as a status.
- **Prompt tuning:** `PROMPT_TEMPLATE` in `generate.py` was written and evaluated with Llama 3. Mistral may follow the citation format `[DOC001.pdf p.12]` and the exact refusal sentence less reliably. Results from the report (B0/B1/C1/C2/C3) were produced with Llama 3 only.
- **Evaluation scripts unchanged:** `experiment_configs.py` still uses `config.DEFAULT_LLM`; the selector only affects the demo UI.
- `src/gen_test_tau.py` still contains "What is the capital of France?" as an out-of-scope test question for the refusal threshold. It was left alone on purpose, since it is test data and not part of the UI.
- README sections are headings only (no text), so there was no path to update. Run command is unchanged: `python src/app.py` from `03_CODE/`.
- The reranker score range should be confirmed once with the real model (see section 2).
- **Push:** GitHub access for `benahcenemwassim/rag-medical-p2` was read-only for this session, so nothing was pushed. Changes are in the working tree on a local branch and were also exported as a patch.
