"""LoCoMo answer-scoring metric, faithfully implementing the benchmark's
standard evaluation protocol so results are directly comparable to other
systems reporting on the same benchmark.

This implements the standard normalize_answer / stemming / single_answer_f1 /
multi_answer_f1 / score_locomo_prediction pipeline: token-level SQuAD-style
F1 over article-stripped, punctuation-stripped, NFD-normalized, optionally
Porter-stemmed tokens, with the same category-specific dispatch:
  category 5 (adversarial)  -- binary "did it correctly say no information" check
  category 3 (open-domain)  -- only the first ";"-separated gold answer is used
  category 1 (multi-hop)    -- comma-separated multi-answer F1 (best matching
                                prediction per gold answer, averaged)
  category 2/4 (temporal/single-hop) -- plain single-answer token F1

What is deliberately NOT implemented here: any generation/prompting
pipeline (e.g. full-history-replay against a single-shot model with a
fine-tuned adapter) -- that's a different system design from ours
(multi-step agentic retrieval over a CTC graph + experience bank), so only
the *scoring* protocol is replicated here -- which is what actually makes
our reported numbers comparable to other systems in the first place.
"""
from __future__ import annotations

import re
import string
import unicodedata
from collections import Counter
from typing import List

try:
    from nltk.stem import PorterStemmer
except ImportError:  # pragma: no cover -- nltk is optional
    PorterStemmer = None  # type: ignore[assignment]

_STEMMER = PorterStemmer() if PorterStemmer is not None else None


def normalize_answer(text: str) -> str:
    """Standard LoCoMo answer normalization (locomo_protocol.py)."""
    text = text.replace(",", "")

    def remove_articles(value: str) -> str:
        return re.sub(r"\b(a|an|the|and)\b", " ", value)

    def white_space_fix(value: str) -> str:
        return " ".join(value.split())

    def remove_punc(value: str) -> str:
        exclude = set(string.punctuation)
        return "".join(ch for ch in value if ch not in exclude)

    def lower(value: str) -> str:
        return value.lower()

    normalized = unicodedata.normalize("NFD", text)
    return white_space_fix(remove_articles(remove_punc(lower(normalized))))


def _stem_tokens(text: str) -> List[str]:
    tokens = normalize_answer(text).split()
    if _STEMMER is None:
        return tokens
    return [_STEMMER.stem(token) for token in tokens]


def single_answer_f1(prediction: str, ground_truth: str) -> float:
    """SQuAD-style Counter-intersection token F1, over stemmed tokens."""
    prediction_tokens = _stem_tokens(prediction)
    ground_truth_tokens = _stem_tokens(ground_truth)
    if not prediction_tokens or not ground_truth_tokens:
        return 0.0
    common = Counter(prediction_tokens) & Counter(ground_truth_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(prediction_tokens)
    recall = num_same / len(ground_truth_tokens)
    return (2 * precision * recall) / (precision + recall)


def multi_answer_f1(prediction: str, ground_truth: str) -> float:
    """For multi-hop (category 1) answers stored as comma-separated facts:
    split both sides on commas, take the best-matching predicted candidate
    for each individual gold fact, then average across gold facts."""
    predictions = [item.strip() for item in prediction.split(",") if item.strip()]
    answers = [item.strip() for item in ground_truth.split(",") if item.strip()]
    if not predictions or not answers:
        return 0.0
    return sum(
        max(single_answer_f1(candidate, answer) for candidate in predictions)
        for answer in answers
    ) / len(answers)


def score_locomo_prediction(question: dict, prediction: str) -> float:
    """Exact signature/dispatch of the standard score_locomo_prediction --
    ``question`` needs only "category" (int) and "answer" (str) keys, so a
    LoCoMoQuestion dict from iterret.locomo_data can be passed directly."""
    category = int(question["category"])
    prediction = prediction.strip()
    if category == 5:
        normalized = prediction.lower()
        return 1.0 if ("no information available" in normalized or "not mentioned" in normalized) else 0.0

    answer = str(question["answer"])
    if category == 3:
        answer = answer.split(";")[0].strip()
    if category == 1:
        return multi_answer_f1(prediction, answer)
    return single_answer_f1(prediction, answer)


_FINAL_ANSWER_RE = re.compile(r"final answer\s*:\s*(.+)", re.IGNORECASE)


def canonicalize_iterret_prediction(raw_prediction: str) -> str:
    """Extract the concise final answer from ITERRET's answer_node output.

    The standard canonicalize_locomo_prediction takes the FIRST line of the
    model's raw output, because the official prompt instructs the model to
    answer directly in a few words with nothing else. Our answer_node prompt
    instead asks the model to (optionally) reason briefly from evidence
    bullets and end with a "Final answer: ..." line (see
    iterret/nodes.py's _ANSWER_SYSTEM_PROMPT) -- so the equivalent concise
    answer for us is whatever follows that marker, not the first line.
    Falls back to the raw text unchanged if the marker isn't present (e.g.
    the mock LLM, or a real model that didn't follow the format)."""
    match = _FINAL_ANSWER_RE.search(raw_prediction)
    if match:
        return match.group(1).strip().splitlines()[0].strip()
    return raw_prediction.strip()
