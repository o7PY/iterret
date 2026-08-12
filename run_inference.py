"""Ad-hoc ITERRET inference: answer questions over an arbitrary dialogue
using a real model server (e.g. vLLM/llama.cpp/Ollama behind an
OpenAI-compatible endpoint), instead of running the full LoCoMo benchmark
(see run_locomo_eval.py for that).

Pipeline (same building blocks as run_locomo_eval.py, just not tied to the
LoCoMo dataset):
  1. Build a CTC graph from a dialogue (JSON list of {speaker, text, time}
     turns), or load a previously-saved one with --graph-path.
  2. Optionally load a Planning/Reflection experience bank previously built
     by run_locomo_eval.py's --save-graphs-dir (or start with an empty one --
     the controller still works without prior experience, just unguided).
  3. Answer each question through the online retrieve/reflect/answer loop.

Usage:
    # start a server first, e.g.:
    #   vllm serve Qwen/Qwen3-4B-Instruct-2507 --port 8000
    python run_inference.py --use-real-llm \\
        --dialogue path/to/turns.json --question "What did Nate buy?" \\
        [--graph-path data/ctc_graph.json] [--experience-bank-path data/experience_bank.json] \\
        [--save-graph-path data/ctc_graph.json] [--llm-base-url URL] [--llm-model NAME] \\
        [--max-iterations 5] [--max-chars-per-call 4000] [--output results.json]

If neither --question nor --questions-file is given, drops into an
interactive loop (one question per line, blank line or Ctrl-D to quit).
Without --use-real-llm it runs against MockLLMClient, useful only to sanity
check the wiring -- answers won't reflect real quality.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, List, Optional

from iterret.ctc_graph import CueTagContentGraph
from iterret.experience_bank import ExperienceBank, build_default_embedding_backend, empty_experience_bank
from iterret.graph import build_graph
from iterret.llm_client import LLMClient, MockLLMClient, OpenAICompatibleLLMClient
from iterret.memory_builder import DEFAULT_MAX_CHARS_PER_CALL, DialogueTurn, build_ctc_graph_from_dialogue
from iterret.metrics import canonicalize_iterret_prediction
from iterret.sample_dialogue import sample_dialogue_turns
from iterret.state import DEFAULT_MAX_ITERATIONS, new_state


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Answer questions over a dialogue via ITERRET.")
    parser.add_argument("--use-real-llm", action="store_true",
                         help="Use a local OpenAI-compatible LLM server instead of the mock.")
    parser.add_argument("--llm-base-url", default=None,
                         help="OpenAI-compatible base URL, e.g. http://localhost:8000/v1 "
                              "(default: $ITERRET_LLM_BASE_URL or http://localhost:8000/v1).")
    parser.add_argument("--llm-model", default=None,
                         help="Model name as reported by /v1/models, e.g. Qwen/Qwen3-4B-Instruct-2507 "
                              "(default: $ITERRET_LLM_MODEL or Qwen/Qwen3-4B-Instruct-2507).")
    parser.add_argument("--dialogue", default=None,
                         help="Path to a JSON file with [{speaker, text, time}, ...] turns. "
                              "Ignored if --graph-path is given. Defaults to the bundled sample dialogue.")
    parser.add_argument("--graph-path", default=None,
                         help="Load a previously-built CTC graph JSON instead of distilling --dialogue.")
    parser.add_argument("--save-graph-path", default=None,
                         help="If set (and --graph-path wasn't used), save the freshly-built CTC graph here.")
    parser.add_argument("--experience-bank-path", default=None,
                         help="Load a previously-built Planning/Reflection experience bank JSON "
                              "(e.g. one saved by run_locomo_eval.py's --save-graphs-dir). "
                              "Default: start with an empty (unguided) bank.")
    parser.add_argument("--question", action="append", default=None,
                         help="A question to answer. Repeatable. If omitted (with --questions-file "
                              "also omitted), reads questions interactively from stdin.")
    parser.add_argument("--questions-file", default=None,
                         help="Path to a JSON list of question strings.")
    parser.add_argument("--max-iterations", type=int, default=DEFAULT_MAX_ITERATIONS)
    parser.add_argument("--max-chars-per-call", type=int, default=DEFAULT_MAX_CHARS_PER_CALL,
                         help="Cap on episode-text characters packed into a single semantic/topic "
                              "extraction LLM call when building a graph from --dialogue.")
    parser.add_argument("--output", default=None, help="Path to dump the questions/answers as JSON.")
    return parser.parse_args()


def build_llm(args: argparse.Namespace) -> LLMClient:
    if not args.use_real_llm:
        return MockLLMClient()
    llm = OpenAICompatibleLLMClient(base_url=args.llm_base_url, model=args.llm_model)
    print(f"[setup] using real LLM at {llm.base_url} (model={llm.model})")
    return llm


def load_turns(path: str) -> List[DialogueTurn]:
    with open(path, "r", encoding="utf-8") as fh:
        raw_turns = json.load(fh)
    return [DialogueTurn(speaker=t.get("speaker", "Unknown"), text=t.get("text", ""), time=t.get("time"))
            for t in raw_turns]


def resolve_graph(args: argparse.Namespace, llm: LLMClient) -> CueTagContentGraph:
    if args.graph_path:
        print(f"[setup] loading CTC graph from {args.graph_path}")
        return CueTagContentGraph.load(args.graph_path)

    turns = load_turns(args.dialogue) if args.dialogue else sample_dialogue_turns()
    print(f"[setup] distilling {len(turns)} dialogue turn(s) into a CTC graph...")
    graph = build_ctc_graph_from_dialogue(turns, llm, max_chars_per_call=args.max_chars_per_call)
    if args.save_graph_path:
        os.makedirs(os.path.dirname(args.save_graph_path) or ".", exist_ok=True)
        graph.save(args.save_graph_path)
        print(f"[setup] saved CTC graph to {args.save_graph_path}")
    return graph


def resolve_experience_bank(args: argparse.Namespace) -> ExperienceBank:
    if args.experience_bank_path:
        print(f"[setup] loading experience bank from {args.experience_bank_path}")
        return ExperienceBank.load(args.experience_bank_path, build_default_embedding_backend())
    return empty_experience_bank()


def resolve_questions(args: argparse.Namespace) -> List[str]:
    if args.questions_file:
        with open(args.questions_file, "r", encoding="utf-8") as fh:
            return list(json.load(fh))
    if args.question:
        return list(args.question)

    print("[interactive] enter one question per line (blank line or Ctrl-D to quit):")
    questions: List[str] = []
    while True:
        try:
            line = input("> ").strip()
        except EOFError:
            break
        if not line:
            break
        questions.append(line)
    return questions


def answer_question(question: str, graph: CueTagContentGraph, llm: LLMClient, bank: ExperienceBank,
                     *, max_iterations: int) -> Dict[str, Any]:
    compiled = build_graph(llm, graph, bank)
    initial_state = new_state(question, max_iterations=max_iterations)
    final_state = compiled.invoke(initial_state, config={"recursion_limit": 8 * max_iterations + 5})
    raw_answer = final_state.get("final_answer") or ""
    return {
        "question": question,
        "raw_answer": raw_answer,
        "answer": canonicalize_iterret_prediction(raw_answer),
        "iterations": final_state.get("iteration_count", 0),
        "evidence": list(final_state.get("accumulated_evidence", [])),
    }


def main() -> None:
    args = parse_args()
    llm = build_llm(args)
    graph = resolve_graph(args, llm)
    bank = resolve_experience_bank(args)
    questions = resolve_questions(args)
    if not questions:
        print("[setup] no questions given, nothing to do.")
        return

    results: List[Dict[str, Any]] = []
    for question in questions:
        print(f"\n[ask] {question}")
        try:
            result = answer_question(question, graph, llm, bank, max_iterations=args.max_iterations)
        except Exception as exc:  # one bad question shouldn't abort the rest
            print(f"[ask] failed: {exc}", file=sys.stderr)
            continue
        print(f"[answer] {result['answer']}  ({result['iterations']} iteration(s))")
        results.append(result)

    if args.output:
        with open(args.output, "w", encoding="utf-8") as fh:
            json.dump(results, fh, indent=2)
        print(f"\n[output] wrote {len(results)} result(s) to {args.output}")


if __name__ == "__main__":
    main()
