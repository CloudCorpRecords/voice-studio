from __future__ import annotations

import unittest

from server.math_creator.agent_tools import dispatch_tool, tool_names
from server.math_creator.cas import compute
from server.math_creator.expanded import (
    expanded_harden,
    expanded_qa,
    feature_catalog,
    feature_ids,
    run_expanded,
)


class ExpandedMathTests(unittest.TestCase):
    def test_exactly_500(self) -> None:
        self.assertEqual(len(feature_ids()), 500)
        self.assertEqual(len(feature_catalog()), 500)
        self.assertEqual(len(set(feature_ids())), 500)

    def test_harden_all(self) -> None:
        result = expanded_harden({})
        self.assertTrue(result["ok"], result.get("failures"))
        self.assertEqual(result["passed"], 500)
        self.assertEqual(result["failed"], 0)

    def test_qa_all(self) -> None:
        result = expanded_qa({})
        self.assertTrue(result["ok"], result.get("failures"))
        self.assertEqual(result["pass"], 500)
        self.assertEqual(result["fail"], 0)

    def test_sample_compute_dispatch(self) -> None:
        out = compute("calculus__diff_x2_at_3", {})
        self.assertEqual(str(out["value"]), "6")
        out2 = run_expanded("linalg__det_I2", {})
        self.assertEqual(str(out2["value"]), "1")

    def test_agent_tools(self) -> None:
        self.assertIn("math_expanded", tool_names())
        self.assertIn("math_expanded_harden", tool_names())
        self.assertIn("math_expanded_qa", tool_names())
        called = dispatch_tool("math_expanded", {"op": "number_theory__fibonacci_10"})
        self.assertTrue(called["ok"])
        self.assertEqual(str(called["result"]["value"]), "55")
        hard = dispatch_tool("math_expanded_harden", {"limit": 20})
        self.assertTrue(hard["result"]["ok"])


if __name__ == "__main__":
    unittest.main()
