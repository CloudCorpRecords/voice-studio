from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from server.math_creator.agent_tools import dispatch_tool, openai_tool_schemas, tool_names
from server.math_creator.cas import compute
from server.math_creator.dataset import list_packs, write_dataset


class AgentToolsTests(unittest.TestCase):
    def test_openai_schemas_and_dispatch(self) -> None:
        schemas = openai_tool_schemas()
        names = {item["function"]["name"] for item in schemas}
        self.assertTrue({"math_compute", "math_extract", "math_generate"} <= names)
        self.assertEqual(set(tool_names()), names)

        result = dispatch_tool("math_compute", {"op": "factor", "payload": {"expr": "x**2 - 1"}})
        self.assertTrue(result["ok"])
        self.assertEqual(result["result"]["value"], "(x - 1)*(x + 1)")

        domains = dispatch_tool("math_domains", {})
        self.assertGreaterEqual(domains["result"]["count"], 10)

    def test_extended_cas(self) -> None:
        self.assertEqual(compute("gcd", {"a": "12", "b": "18"})["value"], "6")
        self.assertIn("x + 1", compute("apart", {"expr": "(x**2-1)/(x-1)", "symbol": "x"})["value"])
        solved = compute(
            "matrix",
            {"action": "solve", "matrix": [[1, 1], [0, 1]], "rhs": [[3], [2]]},
        )
        self.assertIn("1", solved["value"])

    def test_dataset_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            created = write_dataset(
                root=root,
                domains=["algebra", "series"],
                difficulty=2,
                seed=5,
                count=2,
                composition_depth=1,
                include_extract=True,
                name="unit",
            )
            self.assertEqual(created["count"], 2)
            self.assertTrue((root / "math" / "datasets" / created["id"] / "problems.ndjson").exists())
            index = list_packs(root, limit=10)
            self.assertGreaterEqual(index["pack_count"], 2)
            self.assertGreaterEqual(index["dataset_count"], 1)


if __name__ == "__main__":
    unittest.main()
