"""Seed data so the system is testable without a real LLM or a real
memory-population pipeline. A real deployment would build the CTC graph
via LLM distillation (Eq. 6) over raw dialogue; here we hand-seed
a small graph about a fictional conversation, modeled on the paper's own
"Nate / video game tournament / Caroline" running example (Fig. 2).
"""
from __future__ import annotations

from typing import List

from .ctc_graph import CueTagContentGraph


def seed_ctc_graph() -> CueTagContentGraph:
    graph = CueTagContentGraph()

    graph.add_content(
        "e1", "Nate won his first video game tournament in May.",
        layer="episodic", time="2024-05-10",
    )
    graph.add_content(
        "e2", "Nate won another regional video game tournament in July.",
        layer="episodic", time="2024-07-02",
    )
    graph.add_content(
        "e3", "Caroline was traveling in July and missed Nate's tournament win.",
        layer="episodic", time="2024-07-03",
    )
    graph.add_content(
        "e4", "Nate used his tournament earnings to buy a new bike.",
        layer="episodic", time="2024-07-10",
    )
    graph.add_content(
        "s1", "Nate enjoys competitive video games and tournaments.",
        layer="semantic",
    )
    graph.add_content(
        "t1", "Topic: Nate's video game tournament wins.",
        layer="topic", topic_links=["e1", "e2", "e4"],
    )

    graph.link("Nate", "Tournament Victory", "e1")
    graph.link("Nate", "Tournament Victory", "e2")
    graph.link("Nate", "Tournament Earnings", "e4")
    graph.link("Nate", "Profession", "s1")
    graph.link("Caroline", "Travel", "e3")

    return graph


def seed_bootstrap_questions() -> List[str]:
    """Questions answerable from the seeded graph, used only by the
    offline trajectory-collection stage (R2-Mem's "10% bootstrap" idea,
    paper Sec. 5.1)."""
    return [
        "What did Nate do with his tournament earnings?",
        "How many video game tournaments has Nate won?",
        "What was Caroline doing when Nate won his tournament in July?",
    ]
