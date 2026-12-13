from __future__ import annotations

import unittest

from server.math_creator.cas import compute, tool_catalog
from server.math_creator.create_ops import create_object
from server.math_creator.extract import extract_expression, extract_problem
from server.math_creator.engine import generate_batch
from server.math_creator.verify_ops import verify_equivalence, verify_identity, verify_solution


class ResearchApiTests(unittest.TestCase):
    def test_compute_core(self) -> None:
        diff = compute("diff", {"expr": "x**3 + 2*x", "symbol": "x"})
        self.assertEqual(diff["value"], "3*x**2 + 2")
        integ = compute("integrate", {"expr": "2*x", "symbol": "x", "limits": ["0", "3"]})
        self.assertEqual(integ["value"], "9")
        matrix = compute(
            "matrix",
            {"action": "det", "matrix": [[1, 2], [3, 4]]},
        )
        self.assertEqual(matrix["value"], "-2")
        self.assertGreaterEqual(len(tool_catalog()), 10)

    def test_extract_and_verify(self) -> None:
        features = extract_expression("x**2 + 3*x + 2")
        self.assertEqual(features["polynomial"]["degree"], 2)
        self.assertTrue(verify_equivalence("(x+1)**2", "x**2 + 2*x + 1")["equivalent"])
        self.assertTrue(verify_identity("sin(x)**2 + cos(x)**2 - 1")["holds"])
        self.assertTrue(verify_solution("2*x - 4", "x", "2")["satisfies"])

    def test_create_and_generate_extract(self) -> None:
        poly = create_object("polynomial", seed=3, difficulty=2)
        self.assertIn("x", poly["value"])
        batch = generate_batch(
            domains=["algebra", "series"],
            difficulty=2,
            seed=11,
            count=2,
            composition_depth=1,
        )
        extracted = extract_problem(batch["problems"][0])
        self.assertEqual(extracted["id"], batch["problems"][0]["id"])
        self.assertIn("provenance", extracted)


if __name__ == "__main__":
    unittest.main()
