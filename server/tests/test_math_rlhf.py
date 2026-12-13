from __future__ import annotations

import unittest

import sympy as sp

from server.math_creator.agent_tools import dispatch_tool, openai_tool_schemas, tool_names
from server.math_creator.cas import compute, tool_catalog
from server.math_creator.create_ops import create_object
from server.math_creator.engine import generate_batch, list_domains
from server.math_creator.rlhf import FEATURES, feature_ids, rlhf_harden, run_rlhf


class RlhfFeatureTests(unittest.TestCase):
    def test_catalog_has_exactly_20(self) -> None:
        self.assertEqual(len(FEATURES), 20)
        self.assertEqual(len(set(feature_ids())), 20)

    def test_each_feature_runs(self) -> None:
        payloads = {
            "bradley_terry": {"r_w": 2, "r_l": 0},
            "bt_loss": {"r_w": 1, "r_l": 0},
            "dpo_loss": {"log_pi_w": 1, "log_pi_l": 0, "log_ref_w": 0, "log_ref_l": 0, "beta": 1},
            "ipo_loss": {"log_pi_w": "1/2", "log_pi_l": 0, "log_ref_w": 0, "log_ref_l": 0, "beta": 1},
            "policy_ratio": {"log_pi": 1, "log_pi_old": 0},
            "ppo_clip": {"ratio": "1.1", "advantage": "2", "epsilon": "0.2"},
            "gae": {"rewards": [1, 0, 2], "values": [0, 0, 0, 0], "gamma": "0.99", "lam": "0.95"},
            "td_residual": {"r": 1, "gamma": 1, "v": 0, "v_next": 0},
            "advantage_baseline": {"rewards": [1, 3, 5]},
            "kl_penalty": {"reward": 5, "beta": "0.1", "p": [1, 1], "q": [1, 1]},
            "kl_controller": {"beta": "0.1", "kl": "0.05", "target": "0.01", "alpha": "0.1"},
            "entropy_bonus": {"p": [1, 1, 1], "c": "0.01"},
            "softmax_policy": {"z": [0, 1, 0]},
            "sequence_logprob": {"probs": ["1/2", "1/2"]},
            "reinforce_weight": {"advantage": 2, "log_pi": -1},
            "best_of_n": {"rewards": [1, 4, 2]},
            "rloo_baseline": {"rewards": [1, 2, 3]},
            "preference_accuracy": {"r_w": [3, 1], "r_l": [1, 2]},
            "rlhf_catalog": {},
            "rlhf_harden": {"seeds": [1, 2]},
        }
        for feature_id in feature_ids():
            with self.subTest(feature=feature_id):
                result = run_rlhf(feature_id, payloads[feature_id])
                self.assertEqual(result["op"], feature_id)
                self.assertIn("value", result)

    def test_compute_dispatch_rlhf(self) -> None:
        result = compute("bradley_terry", {"r_w": 0, "r_l": 0})
        self.assertEqual(sp.sympify(result["value"]), sp.Rational(1, 2))
        catalog_ids = {item["id"] for item in tool_catalog()}
        for feature_id in feature_ids():
            self.assertIn(feature_id, catalog_ids)

    def test_harden_suite_passes(self) -> None:
        result = rlhf_harden({"seeds": [1, 2, 7]})
        self.assertTrue(result["ok"], result.get("failures"))
        self.assertGreaterEqual(result["passed"], 20)

    def test_create_kinds(self) -> None:
        kinds = [
            "preference_pair",
            "dpo_pair",
            "ppo_step",
            "gae_trajectory",
            "best_of_n",
            "rloo_batch",
            "preference_eval",
        ]
        for kind in kinds:
            with self.subTest(kind=kind):
                obj = create_object(kind, seed=33, difficulty=3)
                self.assertEqual(obj["seed"], 33)
                self.assertIn("value", obj)

    def test_rlhf_domain_generators(self) -> None:
        domains = {item["id"] for item in list_domains()}
        self.assertIn("rlhf_math", domains)
        for difficulty in (1, 3, 5):
            batch = generate_batch(
                domains=["rlhf_math"],
                difficulty=difficulty,
                seed=60 + difficulty,
                count=6,
                composition_depth=1,
            )
            self.assertEqual(len(batch["problems"]), 6)
            for problem in batch["problems"]:
                self.assertTrue(problem["verified"], problem)
                self.assertTrue(problem["prompt"])
                self.assertTrue(problem["answer"])

    def test_agent_tools_include_rlhf(self) -> None:
        names = tool_names()
        self.assertIn("math_rlhf", names)
        self.assertIn("math_rlhf_harden", names)
        schemas = {item["function"]["name"] for item in openai_tool_schemas()}
        self.assertIn("math_rlhf", schemas)
        called = dispatch_tool("math_rlhf", {"op": "ppo_clip", "payload": {"ratio": "1", "advantage": "1", "epsilon": "0.2"}})
        self.assertTrue(called["ok"])
        hardened = dispatch_tool("math_rlhf_harden", {"seeds": [1, 2]})
        self.assertTrue(hardened["result"]["ok"], hardened["result"].get("failures"))

    def test_dpo_and_ppo_identities(self) -> None:
        dpo = run_rlhf(
            "dpo_loss",
            {"log_pi_w": 0, "log_pi_l": 0, "log_ref_w": 0, "log_ref_l": 0, "beta": 1},
        )
        self.assertEqual(sp.simplify(sp.sympify(dpo["value"]) - sp.log(2)), 0)
        clip = run_rlhf("ppo_clip", {"ratio": "2", "advantage": "1", "epsilon": "0.2"})
        self.assertEqual(sp.simplify(sp.sympify(clip["value"]) - sp.Rational(6, 5)), 0)

    def test_mixed_batch_isolation(self) -> None:
        results = []
        ops = [
            ("bradley_terry", {"r_w": 1, "r_l": 0}),
            ("rloo_baseline", {"rewards": [1]}),
            ("best_of_n", {"rewards": [0, 5, 1]}),
        ]
        for name, payload in ops:
            try:
                results.append(("ok", run_rlhf(name, payload)))
            except Exception as exc:  # noqa: BLE001
                results.append(("error", str(exc)))
        self.assertEqual(results[0][0], "ok")
        self.assertEqual(results[1][0], "error")
        self.assertEqual(results[2][0], "ok")


if __name__ == "__main__":
    unittest.main()
