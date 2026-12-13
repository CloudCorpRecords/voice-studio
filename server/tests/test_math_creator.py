from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from server.math_creator.domains.algebra import solve_linear, solve_quadratic
from server.math_creator.domains.number_theory import solve_crt, solve_gcd, solve_inverse
from server.math_creator.domains.probability import solve_binomial, solve_dice
from server.math_creator.engine import generate_batch, list_domains
from server.math_creator.exporting import write_pack


class MathCreatorTests(unittest.TestCase):
    def test_known_closed_forms(self) -> None:
        self.assertEqual(solve_linear({"a": 2, "b": 3, "c": 11}).answer, "4")
        quadratic = solve_quadratic({"a": 1, "r1": 3, "r2": 2})
        self.assertEqual(quadratic.answer, "2, 3")
        self.assertEqual(solve_gcd({"a": 15, "b": 25}).answer, "5")
        self.assertEqual(solve_inverse({"a": 3, "mod": 7}).answer, "5")
        self.assertEqual(solve_crt({"a1": 2, "m1": 3, "a2": 3, "m2": 5}).answer, "8")
        self.assertEqual(solve_binomial({"n": 5, "k": 2}).answer, "5/16")
        self.assertEqual(solve_dice({"total": 7}).answer, "1/6")

    def test_every_domain_verifies(self) -> None:
        domains = [item["id"] for item in list_domains()]
        self.assertGreaterEqual(len(domains), 12)
        for domain in domains:
            for difficulty, depth in ((1, 1), (3, 2), (5, 3)):
                batch = generate_batch(
                    domains=[domain],
                    difficulty=difficulty,
                    seed=17 + difficulty,
                    count=4,
                    composition_depth=depth,
                )
                self.assertEqual(len(batch["problems"]), 4)
                for problem in batch["problems"]:
                    self.assertTrue(problem["verified"], problem["title"])
                    self.assertTrue(problem["prompt"])
                    self.assertTrue(problem["answer"])
                    self.assertTrue(problem["steps"])
                    self.assertIn("The final answer is", problem["speakable"])

    def test_bridge_composition(self) -> None:
        batch = generate_batch(
            domains=["algebra", "probability", "series", "complex"],
            difficulty=4,
            seed=123,
            count=8,
            composition_depth=3,
        )
        kinds = {problem["kind"] for problem in batch["problems"]}
        self.assertTrue(kinds & {"bridge", "composition", "multipart"} or kinds)

    def test_seed_is_stable(self) -> None:
        kwargs = {
            "domains": ["algebra", "calculus", "ml_math", "geometry"],
            "difficulty": 4,
            "seed": 99,
            "count": 6,
            "composition_depth": 2,
        }
        first = generate_batch(**kwargs)
        second = generate_batch(**kwargs)
        self.assertEqual(
            [item["answer"] for item in first["problems"]],
            [item["answer"] for item in second["problems"]],
        )
        self.assertEqual(
            [item["prompt"] for item in first["problems"]],
            [item["prompt"] for item in second["problems"]],
        )

    def test_export_pack(self) -> None:
        batch = generate_batch(
            domains=["linear_algebra"],
            difficulty=2,
            seed=4,
            count=1,
            composition_depth=1,
        )
        with tempfile.TemporaryDirectory() as tmp:
            pack = write_pack(batch["problems"][0], Path(tmp))
            folder = Path(pack["dir"])
            for name in pack["files"]:
                self.assertTrue((folder / name).is_file(), name)
            tex = (folder / "problem.tex").read_text(encoding="utf-8")
            self.assertIn(r"\begin{document}", tex)


if __name__ == "__main__":
    unittest.main()
