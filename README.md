# ITERRET (IMR): Iterative Memory Reconstruction for Long-Horizon Conversational Agents

**Accepted at COLM 2026 — MOSS (Small-Scale Frontier Track) and CBW workshops.**

**Papers:**
[Iterative Memory Reconstruction for Long-Horizon Conversational Agents](https://openreview.net/forum?id=Vn2KAyYNCr) (CBW) ·
[ITERRET: Iterative Memory Reconstruction for Long-Horizon Conversational Agents (Small-Scale Frontier Track)](https://openreview.net/forum?id=ULmwMHXgBv) (MOSS)

This repo implements exactly the system described in these two papers — no unrelated code.

ITERRET (published under the name **IMR — Iterative Memory Reconstruction** at the
CBW workshop) is a training-free, closed-loop memory system for long-horizon
conversational QA. It answers questions over dialogues that are far too long
to fit in a single context window by treating retrieval as an *active,
multi-step reconstruction loop* instead of a single top-k lookup: it builds a
layered associative memory graph over the dialogue, iterates
retrieve → reflect → route until it has enough evidence (or runs out of
budget), and steers that loop with an offline-distilled bank of
planning/reflection "experience." Every component is a frozen-LLM prompt or a
non-parametric structure — nothing is ever fine-tuned, so swapping the
backbone model requires no retraining at all.

This repo is the reference implementation (`iterret/`) plus two runnable
entrypoints: a full LoCoMo benchmark reproduction (`run_locomo_eval.py`) and
a generic ad-hoc inference script for any dialogue (`run_inference.py`).

## How the papers' terms map to the code

The two workshop papers describe the memory graph as an **Anchor-Facet-Content
(AFC)** graph; the code calls the identical structure a **Cue-Tag-Content
(CTC)** graph (`iterret/ctc_graph.py`). The layers correspond 1:1:

| Paper term | Code term          |
|------------|---------------------|
| Anchor     | Cue                 |
| Facet      | Tag                 |
| Content    | Content             |

The three traversal operators (anchor→facet, facet→content, content→anchor+facet)
are `forward_cue_to_tag`, `forward_tag_to_content`, and
`reverse_content_to_cue_tag` in `CueTagContentGraph`. The closed-loop
Retrieve/Reflect/Route controller is `iterret/nodes.py` + `iterret/graph.py`
(a LangGraph state machine); the offline experience bank (Planning bank D^P +
Reflection bank D^R, rubric evaluator, self-reflection learner) is
`iterret/experience_bank.py`, `iterret/evaluator.py`, and `iterret/learner.py`.

## Results

Both papers evaluate on **LoCoMo** (Maharana et al., 2024): 10 long-horizon
conversations (avg. ~300 turns, ~9,000 tokens, 19-35 sessions), 1,388
questions across four categories (multi-hop, temporal, open-domain,
single-hop; the adversarial category is excluded, following standard
practice). A 10% bootstrap split builds the experience bank; the rest is held
out for evaluation. The iteration budget is `n_max = 5` for every run below.

### Scaling: identical pipeline, two frozen backbones (MOSS paper)

| Backbone            | Multi (N=250) | Temp (N=284) | Open (N=83) | Single (N=771) | **Avg F1** | Avg iters/question | Inference FLOPs |
|----------------------|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| Qwen3-1.7B           | 17.63 | 20.93 | 12.73 | 17.10 | **17.72%** | 3.87 | ~8.4×10^16 |
| Qwen3-4B-Instruct    | 28.18 | 36.80 | 18.94 | 37.90 | **34.79%** | 4.96 | ~2.5×10^17 |

Training FLOPs are exactly zero for both backbones (nothing is ever
fine-tuned); the identical, unmodified pipeline improves by +17.07 F1 points
across a ~2.4× backbone-size change, which the paper reads as evidence that
the *algorithm* — not backbone scale — is driving the gain. Both backbones'
inference cost lands ~3 orders of magnitude below the workshop track's soft
10^20-FLOP training reference (full derivation in the MOSS paper's Appendix A).

### Vs. SOTA parametric-memory baselines, on Qwen3-4B-Instruct (both papers)

Baseline numbers are sourced from Lei et al. (2026), which reports all
methods under identical experimental conditions.

| Method | Venue | Multi (N=250) | Temp (N=284) | Open (N=83) | Single (N=771) | **Avg F1** |
|---|---|:---:|:---:|:---:|:---:|:---:|
| MemGen | ICLR 2026 | **32.93** | 33.30 | 12.67 | **48.13** | 30.66 |
| MLP Memory | ICLR 2026 | 32.87 | 16.72 | 8.81 | 30.75 | 22.85 |
| **ITERRET / IMR (ours)** | — | 28.18 | **36.80** | **18.94** | 37.90 | **34.79** |
| Δ vs MemGen | | -4.75 | +3.50 | +6.27 | -10.23 | **+4.13** |
| Δ vs MLP Memory | | -4.69 | +20.08 | +10.13 | +7.15 | **+11.94** |

ITERRET/IMR wins overall and specifically on the temporal and open-domain
categories — the categories that most directly require chaining evidence
across non-adjacent turns rather than reading it off a single fragment. The
CBW paper additionally reports an LLM-as-a-Judge correctness score of
**54.47%** at 4B (a common secondary metric for this benchmark; frontier-scale
(100B+ parameter) systems on LoCoMo report Judge scores in the 75-85% range,
so this follows the expected scaling trend for an ~4B frozen backbone).

## Repo layout

```
iterret/                  the reference implementation (see mapping table above)
  ctc_graph.py             the CTC/AFC memory graph + its traversal operators
  memory_builder.py        offline: LLM distillation of raw dialogue into a CTC graph
  experience_bank.py       Planning/Reflection experience bank + embedding backends
  evaluator.py             offline: rubric-guided scoring of trajectory steps
  learner.py               offline: self-reflection distillation into experience entries
  offline_pipeline.py      offline: wires bootstrap trajectory collection + bank construction
  nodes.py, graph.py, state.py   online: the Retrieve/Reflect/Route LangGraph controller
  llm_client.py            pluggable LLM backend (mock, or any OpenAI-compatible server)
  llm_judge.py             optional LLM-as-a-Judge correctness scoring
  locomo_data.py, metrics.py      LoCoMo-specific dataset loading + the standard scoring protocol
  sample_dialogue.py, demo_data.py   small bundled example dialogue/graph (no LLM needed)
run_locomo_eval.py         full end-to-end LoCoMo benchmark reproduction (build memory, then evaluate)
run_inference.py           ad-hoc inference: answer your own questions over any dialogue
requirements.txt           the only two third-party dependencies (see below)
```

`data/` (LoCoMo dataset + saved graphs/experience banks) and the two paper
PDFs are present locally but excluded from git — see `.gitignore`.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate   # or: conda create -n iterret python=3.11
pip install -r requirements.txt
```

`requirements.txt` pins exactly two required third-party packages:
- `langgraph` — the online controller can't be constructed without it.
- `openai` — only needed for real-LLM mode (`--use-real-llm`); everything
  still imports and runs against the built-in mock without it.

`sentence-transformers` (real embedding similarity for the experience bank)
and `nltk` (Porter stemming in the LoCoMo scorer) are optional — both fall
back transparently to dependency-free equivalents if not installed.

### Serve a model

Both papers were run against a **frozen** (never fine-tuned) Qwen3 model
served locally behind an OpenAI-compatible endpoint, e.g. with
[vLLM](https://github.com/vllm-project/vllm):

```bash
# reproduces the CBW / Table-2 result:
vllm serve Qwen/Qwen3-4B-Instruct-2507 --port 8000

# reproduces the MOSS paper's small-scale result:
vllm serve Qwen/Qwen3-1.7B --port 8000
```

Any other OpenAI-compatible server (llama.cpp, Ollama, TGI, etc.) works too —
just point `--llm-base-url` / `--llm-model` (or the `ITERRET_LLM_BASE_URL` /
`ITERRET_LLM_MODEL` env vars) at it.

### Get the LoCoMo dataset

`run_locomo_eval.py` expects the raw LoCoMo JSON at `data/locomo10.json`
(get it from the [LoCoMo release](https://github.com/snap-research/locomo) or
the dataset's official distribution) — or pass `--locomo-path` to point
anywhere else. `run_inference.py` doesn't need this at all; it works on any
dialogue you give it.

## Running it

### Reproduce the LoCoMo benchmark numbers

```bash
python run_locomo_eval.py --use-real-llm \
    --llm-model "Qwen/Qwen3-4B-Instruct-2507" \
    --output results.json
```

Key flags: `--bootstrap-fraction` (default 0.1, i.e. the 10% split used in
both papers), `--max-iterations` (`n_max`, default 5), `--categories`
(defaults to multi-hop/temporal/open-domain/single-hop, excluding
adversarial), `--skip-llm-judge` (skip the LLM-as-a-Judge pass and report
token F1 only), `--save-graphs-dir` (persist the built CTC graphs +
experience bank for reuse), `--max-eval-conversations` /
`--max-questions-per-conversation` (useful for a quick smoke run before
committing to the full 1,388-question set).

Omit `--use-real-llm` to run the whole pipeline against a deterministic mock
LLM — useful for checking the wiring runs end-to-end in seconds, but the
resulting metrics don't reflect real answer quality.

### Ask your own questions over any dialogue

```bash
python run_inference.py --use-real-llm \
    --dialogue path/to/turns.json \
    --question "What did Nate buy with his tournament earnings?"
```

`--dialogue` takes a JSON list of `{"speaker": ..., "text": ..., "time": ...}`
turns (omit it to use the bundled sample dialogue); omit `--question` /
`--questions-file` to get an interactive prompt instead. `--graph-path` /
`--save-graph-path` let you reuse a previously-built CTC graph instead of
re-distilling it every run, and `--experience-bank-path` lets you point at an
experience bank saved by `run_locomo_eval.py --save-graphs-dir` so ad-hoc
questions benefit from the same distilled guidance.

## Citing

```
Nitin Vetcha, Pragnya Yadav, Hrishikesh Vinay, Banaj Mahajan, Ahan Phatak, and Tejas K.
Iterative Memory Reconstruction for Long-Horizon Conversational Agents.
Workshop paper, COLM 2026 (CBW).
https://openreview.net/forum?id=Vn2KAyYNCr

Nitin Vetcha, Pragnya Yadav, Hrishikesh Vinay, Banaj Mahajan, Ahan Phatak, and Tejas K.
ITERRET: Iterative Memory Reconstruction for Long-Horizon Conversational Agents
(Small-Scale Frontier Track).
To appear at COLM 2026 (MOSS workshop).
https://openreview.net/forum?id=ULmwMHXgBv
```
