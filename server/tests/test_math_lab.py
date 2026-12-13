from __future__ import annotations

import unittest

from server.math_creator.agent_tools import dispatch_tool, tool_names
from server.math_creator.discover import session_get, session_start
from server.math_creator.eval_harness import run_agent_evals
from server.math_creator.lab_store import certificate_get, session_load
from server.math_creator.lab_store import preference_export_jsonl, preference_list
from server.math_creator.lean_check import lint_lean_stub, run_lean_lite_verify, verify_certificate_external
from server.math_creator.preference_loop import discovery_preference_pair
from server.math_creator.proof_lab import issue_certificate, strong_counterexample_search, theorem_graph_view
from server.math_creator.semantic import latex_ish_to_ascii, semantic_search


class MathLabTests(unittest.TestCase):
    def test_session_persists(self) -> None:
        started = session_start(title="persist-test", goal="durability")
        sid = started["value"]
        loaded = session_load(sid)
        self.assertIsNotNone(loaded)
        self.assertEqual(loaded["title"], "persist-test")
        again = session_get(sid)
        self.assertEqual(again["session"]["id"], sid)

    def test_certificate_and_lean_stub(self) -> None:
        cert = issue_certificate("(x+1)**2", "x**2+2*x+1", persist=True, seed=1)
        self.assertEqual(cert["status"], "proven")
        self.assertIn("theorem voice_studio_claim", cert["lean_stub"])
        stored = certificate_get(cert["id"])
        self.assertIsNotNone(stored)
        self.assertEqual(stored["status"], "proven")

        bad = strong_counterexample_search("x**2", "x+1", samples=12, seed=2)
        self.assertEqual(bad["status"], "refuted")
        self.assertTrue(bad["counterexamples"])

    def test_semantic_search(self) -> None:
        hits = semantic_search("preference optimization dpo", source="rlhf", limit=8)
        self.assertGreaterEqual(hits["count"], 1)
        self.assertTrue(any("dpo" in i or "bradley" in i or "preference" in i for i in hits["value"]))

    def test_agent_tools_lab(self) -> None:
        names = set(tool_names())
        for required in (
            "math_semantic_search",
            "math_certificate",
            "math_certificate_export",
            "math_certificate_replay",
            "math_journey",
            "math_journeys",
            "math_theorem_graph",
            "math_sessions",
            "math_agent_evals",
            "math_studio",
        ):
            self.assertIn(required, names)
        sem = dispatch_tool("math_semantic_search", {"query": "Langlands", "source": "frontier", "limit": 5})
        self.assertTrue(sem["ok"])
        cert = dispatch_tool("math_certificate", {"left": "2*x", "right": "x+x"})
        self.assertTrue(cert["ok"])
        self.assertEqual(cert["result"]["status"], "proven")

    def test_agent_evals_suite(self) -> None:
        result = run_agent_evals({"holdout": True, "try_lake": False})
        self.assertTrue(result["ok"], result.get("failures"))
        self.assertGreaterEqual(result["holdout_count"], 4)

    def test_theorem_graph_view(self) -> None:
        view = theorem_graph_view(limit=20)
        self.assertIn("nodes", view)
        self.assertIn("edges", view)

    def test_lean_external_verify(self) -> None:
        out = verify_certificate_external(left="(x+1)**2", right="x**2+2*x+1", try_lake=False)
        self.assertTrue(out["status_agreement"])
        self.assertTrue(out["lean_lint"]["ok"])
        lint = lint_lean_stub(out["lean_stub"])
        self.assertTrue(lint["ok"])

    def test_preference_loop(self) -> None:
        pair = discovery_preference_pair(
            expr="(x-1)*(x+1)",
            query="difference of squares",
            abstraction="soft",
            seed=9,
            persist=True,
            export=True,
        )
        self.assertTrue(pair["ok"])
        self.assertIn("chosen", pair["pair"])
        self.assertIn("rejected", pair["pair"])
        self.assertIsNotNone(pair.get("persisted"))
        self.assertTrue((pair.get("export") or {}).get("count", 0) >= 1)
        rows = preference_list(limit=5)
        self.assertGreaterEqual(len(rows), 1)
        exported = preference_export_jsonl()
        self.assertGreaterEqual(exported["count"], 1)
        self.assertIn("underkeel_path", exported)
        self.assertTrue(str(exported["underkeel_path"]).endswith("underkeel_prefs.jsonl"))

    def test_lean_lite_samples(self) -> None:
        lite = run_lean_lite_verify("(x+1)**2", "x**2+2*x+1", try_lake=False)
        self.assertTrue(lite["ok"])
        self.assertTrue(lite["samples"]["ok"])
        self.assertFalse(lite["samples"].get("skipped"))

    def test_latex_normalize(self) -> None:
        cleaned = latex_ish_to_ascii(r"\frac{a}{b} + \sigma")
        self.assertIn("sigma", cleaned)
        self.assertNotIn("\\frac", cleaned)

    def test_parse_refuses_tupleish(self) -> None:
        from server.math_creator.cas import parse_math

        with self.assertRaises(ValueError):
            parse_math("(a, b) + c")

    def test_studio_status_shape(self) -> None:
        from server.math_creator.lab_store import (
            certificate_export_jsonl,
            certificate_list,
            preference_export_jsonl,
            preference_list,
            session_list,
        )
        from server.math_creator.lean_check import lean_toolchain_available

        export = preference_export_jsonl()
        self.assertIn("underkeel_path", export)
        certs = certificate_export_jsonl(limit=20)
        self.assertGreaterEqual(certs["count"], 0)
        self.assertTrue(str(certs["path"]).endswith("certificates.jsonl"))
        self.assertIsInstance(certificate_list(limit=5), list)
        filtered = certificate_list(limit=20, q="x", status="proven")
        self.assertIsInstance(filtered, list)
        listed = dispatch_tool("math_certificate_export", {"list_only": True, "limit": 10})
        self.assertTrue(listed["ok"])
        self.assertIn("count", listed["result"])
        self.assertIsInstance(preference_list(limit=5), list)
        self.assertIsInstance(session_list(limit=5), list)
        self.assertIn("available", lean_toolchain_available())

    def test_studio_journeys(self) -> None:
        from server.math_creator.studio import JOURNEYS, STUDIO_VERSION, run_journey, run_journeys

        self.assertEqual(STUDIO_VERSION, "1.8.0")
        self.assertGreaterEqual(len(JOURNEYS), 4)
        self.assertTrue(all(j.get("expr") and j.get("label") for j in JOURNEYS))
        trip = run_journey("square", certify=True, lean_lite=True, invent_count=4, seed=3)
        self.assertTrue(trip["ok"])
        self.assertEqual(trip["journey"]["id"], "square")
        self.assertIsNotNone(trip["certificate"])
        replay = dispatch_tool(
            "math_certificate_replay",
            {"cert_id": trip["certificate"]["id"]},
        )
        self.assertTrue(replay["ok"])
        self.assertEqual(replay["result"]["ritual"]["expr"], "(x+1)**2")
        batch = run_journeys(["square", "difference"], certify=True, lean_lite=False, invent_count=3, seed=5)
        self.assertEqual(batch["count"], 2)
        self.assertGreaterEqual(batch["proven"], 1)
        tool_batch = dispatch_tool("math_journeys", {"journey_ids": ["trig1"], "lean_lite": False, "invent_count": 3})
        self.assertTrue(tool_batch["ok"])
        self.assertEqual(tool_batch["result"]["count"], 1)


if __name__ == "__main__":
    unittest.main()
