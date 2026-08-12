"""A small example dialogue for exercising the offline memory builder.

Unlike demo_data.py (which hand-seeds a CTC graph directly so the online
loop is testable without any LLM call), this models the *input* the
memory builder actually expects: a raw dialogue stream T (Sec. 3.3) that
still needs cue/tag/semantic/topic extraction. It deliberately contains a
multi-hop-style fact chain (two pet-adoption dates), so a question like "how
many months passed between Maya adopting Mochi and adopting Tofu?" is
answerable only by combining two separate turns.
"""
from __future__ import annotations

from typing import List

from .memory_builder import DialogueTurn


def sample_dialogue_turns() -> List[DialogueTurn]:
    return [
        DialogueTurn(speaker="Maya", text="I finally adopted a cat last week! Her name is Mochi.",
                     time="2024-03-02"),
        DialogueTurn(speaker="Leo", text="That's awesome! What does Mochi look like?",
                     time="2024-03-02"),
        DialogueTurn(speaker="Maya", text="She's a gray tabby, super playful.",
                     time="2024-03-02"),
        DialogueTurn(speaker="Maya", text="Guess what, I started a new job at a design studio "
                                           "downtown this Monday.",
                     time="2024-05-15"),
        DialogueTurn(speaker="Leo", text="Nice! Is it far from your place?",
                     time="2024-05-15"),
        DialogueTurn(speaker="Maya", text="Not too far, maybe 20 minutes by bike.",
                     time="2024-05-15"),
        DialogueTurn(speaker="Maya", text="I adopted another cat yesterday, his name is Tofu, "
                                           "he's a black kitten.",
                     time="2024-07-09"),
        DialogueTurn(speaker="Leo", text="Two cats now! Are they getting along?",
                     time="2024-07-09"),
        DialogueTurn(speaker="Maya", text="Mochi was a bit jealous at first but they're warming up.",
                     time="2024-07-09"),
        DialogueTurn(speaker="Maya", text="I'm training for a half marathon now, started running "
                                           "every morning.",
                     time="2024-09-01"),
    ]


def sample_dialogue_bootstrap_questions() -> List[str]:
    """Questions used only to collect the *unguided* trajectories that seed
    the experience bank (R2-Mem's "10% bootstrap", paper Sec. 5.1). Kept
    disjoint from sample_dialogue_eval_questions() -- distilling experience
    from a question and then immediately reusing that exact experience to
    answer the *same* question is circular: it just reinforces whatever the
    unguided run happened to do (right or wrong) rather than testing
    generalization, which is the entire point of R2-Mem's experience bank."""
    return [
        "Where does Maya work?",
        "What color is Tofu?",
    ]


def sample_dialogue_eval_questions() -> List[str]:
    """Held-out questions for the online stage -- none of these were used
    to build the experience bank."""
    return [
        "How many months passed between Maya adopting Mochi and adopting Tofu?",
        "What is Maya training for?",
    ]
