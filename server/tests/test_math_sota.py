from __future__ import annotations

import unittest

import sympy as sp

from server.math_creator.agent_tools import dispatch_tool, openai_tool_schemas, tool_names
from server.math_creator.cas import compute, tool_catalog
from server.math_creator.create_ops import create_object
from server.math_creator.engine import generate_batch, list_domains
from server.math_creator.sota import FEATURES, feature_ids, run_sota, sota_harden


class SotaFeatureTests(unittest.TestCase):
    def test_catalog_has_exactly_20(self) -> None:
        self.assertEqual(len(FEATURES), 20)
        self.assertEqual(len(feature_ids()), 20)
        self.assertEqual(len(set(feature_ids())), 20)

    def test_each_feature_runs(self) -> None:
        payloads = {
            "attention_scores": {"q": [1, 0], "K": [[1, 0], [0, 1]], "V": [[2, 0], [0, 3]], "d": 2},
            "online_softmax": {"x": [1, 2, 3]},
            "topk_sparse_attention": {"scores": [5, 1, 4, 0], "k": 2},
            "leverage_scores": {"A": [[1, 0], [0, 1], [1, 1]]},
            "rope_rotate": {"x": "3", "y": "4", "position": 2, "d": 2},
            "attention_entropy": {"p": [1, 1, 1, 1]},
            "attention_sink": {"K": [[0, 0], [3, 4], [1, 0]]},
            "niah_fixture": {"seed": 11, "n": 10, "d": 5},
            "mips": {"q": [1, 2], "X": [[1, 0], [0, 1], [1, 2]]},
            "bandit_mips": {"q": [1, 2], "X": [[1, 0], [0, 1], [1, 2]], "seed": 4, "samples": 2},
            "tensor_sketch": {"x": [1, 2], "y": [2, 1], "D": 8, "degree": 2, "seed": 5},
            "nystrom_approx": {"K": [[2, 1], [1, 2]], "landmarks": [0, 1]},
            "kl_discrete": {"p": [1, 2], "q": [1, 1]},
            "mi_discrete": {"joint": [[1, 0], [0, 1]]},
            "softmax_temperature": {"z": [0, 2, 4], "T": "2"},
            "cosine_rank": {"q": [1, 0], "X": [[1, 0], [0, 1], [1, 1]]},
            "flash_blocksize": {"M": 32768, "d": 64, "N": 1024},
            "support_basis_split": {"scores": [10, 0.1, 8, 0.2], "tau": "1"},
            "sota_catalog": {},
            "sota_harden": {"seeds": [1, 2]},
        }
        for feature_id in feature_ids():
            with self.subTest(feature=feature_id):
                result = run_sota(feature_id, payloads[feature_id])
                self.assertEqual(result["op"], feature_id)
                self.assertIn("value", result)

    def test_compute_dispatch_sota(self) -> None:
        result = compute("mips", {"q": [2, 0], "X": [[1, 0], [2, 0], [0, 1]]})
        self.assertEqual(result["best_index"], 1)
        catalog_ids = {item["id"] for item in tool_catalog()}
        for feature_id in feature_ids():
            self.assertIn(feature_id, catalog_ids)

    def test_harden_suite_passes(self) -> None:
        result = sota_harden({"seeds": [1, 2, 7, 99]})
        self.assertTrue(result["ok"], result.get("failures"))
        self.assertGreaterEqual(result["passed"], 20)

    def test_seed_stability_niah_and_sketch(self) -> None:
        for seed in (3, 17, 42, 1001):
            a = run_sota("niah_fixture", {"seed": seed, "n": 14, "d": 6})
            b = run_sota("niah_fixture", {"seed": seed, "n": 14, "d": 6})
            self.assertEqual(a["needle_index"], b["needle_index"])
            self.assertEqual(a["scores"], b["scores"])
            sa = run_sota("tensor_sketch", {"x": [1, -1, 2], "y": [2, 0, 1], "seed": seed, "D": 16})
            sb = run_sota("tensor_sketch", {"x": [1, -1, 2], "y": [2, 0, 1], "seed": seed, "D": 16})
            self.assertEqual(sa["value"], sb["value"])

    def test_create_kinds(self) -> None:
        kinds = [
            "niah_fixture",
            "attention_toy",
            "rope_pair",
            "leverage_matrix",
            "tensor_sketch",
            "nystrom_kernel",
            "flash_blocksize",
        ]
        for kind in kinds:
            with self.subTest(kind=kind):
                obj = create_object(kind, seed=21, difficulty=3)
                self.assertEqual(obj["seed"], 21)
                self.assertIn("value", obj)

    def test_sota_domain_generators(self) -> None:
        domains = {item["id"] for item in list_domains()}
        self.assertIn("sota_math", domains)
        for difficulty in (1, 3, 5):
            batch = generate_batch(
                domains=["sota_math"],
                difficulty=difficulty,
                seed=50 + difficulty,
                count=6,
                composition_depth=1,
            )
            self.assertEqual(len(batch["problems"]), 6)
            for problem in batch["problems"]:
                self.assertTrue(problem["verified"], problem)
                self.assertTrue(problem["prompt"])
                self.assertTrue(problem["answer"])

    def test_agent_tools_include_sota(self) -> None:
        names = tool_names()
        self.assertIn("math_sota", names)
        self.assertIn("math_sota_harden", names)
        schemas = openai_tool_schemas()
        schema_names = {item["function"]["name"] for item in schemas}
        self.assertIn("math_sota", schema_names)
        called = dispatch_tool("math_sota", {"op": "flash_blocksize", "payload": {"M": 8192, "d": 32}})
        self.assertTrue(called["ok"])
        hardened = dispatch_tool("math_sota_harden", {"seeds": [1, 2]})
        self.assertTrue(hardened["ok"])
        self.assertTrue(hardened["result"]["ok"], hardened["result"].get("failures"))

    def test_mixed_batch_isolation(self) -> None:
        """One bad op must not prevent others from succeeding (API batch semantics)."""
        results = []
        ops = [
            ("kl_discrete", {"p": [1, 1], "q": [1, 1]}),
            ("mips", {"q": [1], "X": []}),  # expected error
            ("rope_rotate", {"x": "1", "y": "0", "position": 1}),
            ("attention_entropy", {"p": [1, 3]}),
        ]
        for name, payload in ops:
            try:
                results.append(("ok", run_sota(name, payload)))
            except Exception as exc:  # noqa: BLE001
                results.append(("error", str(exc)))
        self.assertEqual(results[0][0], "ok")
        self.assertEqual(results[1][0], "error")
        self.assertEqual(results[2][0], "ok")
        self.assertEqual(results[3][0], "ok")

    def test_numeric_symbolic_agreement_softmax(self) -> None:
        logits = [0, 1, 2]
        exact = run_sota("online_softmax", {"x": logits})
        # Numeric softmax
        exps = [sp.exp(z) for z in logits]
        denom = sum(exps)
        numeric = [float((e / denom).evalf(25)) for e in exps]
        symbolic = [float(sp.sympify(p).evalf(25)) for p in exact["value"]]
        for a, b in zip(numeric, symbolic):
            self.assertAlmostEqual(a, b, places=10)

    def test_multiple_difficulties_create(self) -> None:
        for difficulty in (1, 2, 3, 4, 5):
            for kind in ("attention_toy", "niah_fixture", "rope_pair"):
                obj = create_object(kind, seed=difficulty * 10, difficulty=difficulty)
                self.assertEqual(obj["difficulty"], difficulty)


if __name__ == "__main__":
    unittest.main()
