from __future__ import annotations

import unittest

from server.math_creator.agent_tools import dispatch_tool, openai_tool_schemas, tool_names
from server.math_creator.discover import (
    abstract_expr,
    agent_playbook,
    conjecture_identity,
    discover_dispatch,
    discovery_loop,
    invent_variants,
    search_catalog,
    session_start,
    unified_catalog,
)


class DiscoverTests(unittest.TestCase):
    def test_unified_catalog_size(self) -> None:
        rows = unified_catalog()
        self.assertGreaterEqual(len(rows), 560)
        sources = {r["source"] for r in rows}
        self.assertEqual(sources, {"sota", "rlhf", "expanded", "frontier"})

    def test_search_and_conjecture(self) -> None:
        hits = search_catalog("attention", limit=5)
        self.assertGreaterEqual(hits["count"], 1)
        self.assertTrue(hits["hits"])

        proven = conjecture_identity("x**2 - 1", "(x - 1)*(x + 1)")
        self.assertEqual(proven["status"], "proven")
        self.assertEqual(proven["value"], "proven")

        refuted = conjecture_identity("x**2", "x + 1", samples=4, seed=1)
        self.assertEqual(refuted["status"], "refuted")

    def test_invent_and_session(self) -> None:
        variants = invent_variants("sin(x)**2 + cos(x)**2", seed=7, count=4, abstraction="soft")
        self.assertEqual(len(variants["variants"]), 4)
        self.assertIn("next_actions", variants)

        session = session_start(title="unit", goal="prove trig identity")
        sid = session["value"]
        logged = discover_dispatch(
            "session_conjecture",
            {"session_id": sid, "left": "sin(x)**2 + cos(x)**2", "right": "1"},
        )
        self.assertEqual(logged["result"]["status"], "proven")

        notebook = discover_dispatch("session_get", {"session_id": sid})
        self.assertGreaterEqual(len(notebook["session"]["notes"]), 1)

    def test_abstraction_ladder(self) -> None:
        soft = invent_variants("x**2 + 2*x + 1", seed=1, count=4, abstraction="soft")
        hard = invent_variants("x**2 + 2*x + 1", seed=1, count=10, abstraction="hard")
        extreme = abstract_expr("(x+1)**2", abstraction="extreme", seed=3)
        self.assertEqual(soft["abstraction"], "soft")
        self.assertEqual(hard["abstraction"], "hard")
        self.assertGreaterEqual(hard["buckets"]["family_count"] + hard["buckets"]["conjecture_count"], 1)
        self.assertGreaterEqual(len(extreme["forms"]), 4)
        self.assertEqual(extreme["forms"][-1]["abstraction"], "extreme")
        self.assertTrue(extreme["next_actions"])

    def test_discovery_loop(self) -> None:
        loop = discovery_loop(expr="(x+1)**2", query="expand", abstraction="hard", seed=11, invent_count=6)
        self.assertTrue(loop["ok"])
        self.assertEqual(loop["abstraction"], "hard")
        self.assertIn("next_actions", loop)
        self.assertTrue(loop["session_id"])
        self.assertGreaterEqual(len(loop["steps"]), 4)
        via = discover_dispatch(
            "discovery_loop",
            {"expr": "sin(x)**2+cos(x)**2", "abstraction": "medium", "seed": 2, "invent_count": 4},
        )
        self.assertGreaterEqual(via["value"]["proven"], 1)

    def test_playbook_and_dispatch(self) -> None:
        book = agent_playbook()
        self.assertEqual(book["version"], "1.8.0")
        self.assertIn("atelier", book["workflows"])
        self.assertTrue(any("math_journey" in step for step in book["workflows"]["atelier"]))
        self.assertTrue(any("math_journeys" in step for step in book["workflows"]["atelier"]))
        self.assertIn("mcp", book)
        self.assertIn("agent_loop", book)
        self.assertIn("abstraction_levels", book)

        catalog = discover_dispatch("catalog", {})
        self.assertGreaterEqual(catalog["count"], 560)

    def test_agent_discovery_tools(self) -> None:
        names = set(tool_names())
        required = {
            "math_playbook",
            "math_search",
            "math_conjecture",
            "math_invent_variants",
            "math_abstract",
            "math_discover_loop",
            "math_session_start",
            "math_discover",
        }
        self.assertTrue(required <= names)
        schemas = {item["function"]["name"] for item in openai_tool_schemas()}
        self.assertEqual(schemas, names)

        playbook = dispatch_tool("math_playbook", {})
        self.assertTrue(playbook["ok"])
        self.assertEqual(playbook["result"]["version"], "1.8.0")

        search = dispatch_tool("math_search", {"query": "dpo", "source": "rlhf", "limit": 3})
        self.assertTrue(search["ok"])
        self.assertGreaterEqual(search["result"]["count"], 1)

        conj = dispatch_tool(
            "math_conjecture",
            {"left": "exp(x)*exp(-x)", "right": "1", "samples": 4, "seed": 2},
        )
        self.assertTrue(conj["ok"])
        self.assertEqual(conj["result"]["status"], "proven")

        loop = dispatch_tool(
            "math_discover_loop",
            {"expr": "x**2-1", "abstraction": "hard", "seed": 5, "invent_count": 5},
        )
        self.assertTrue(loop["ok"])
        self.assertIn("next_actions", loop["result"])


if __name__ == "__main__":
    unittest.main()
