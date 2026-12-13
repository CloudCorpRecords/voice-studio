from __future__ import annotations

import unittest

import sympy as sp

from server.math_creator.agent_tools import dispatch_tool, tool_names
from server.math_creator.cas import compute
from server.math_creator.discover import search_catalog, unified_catalog
from server.math_creator.frontier import FEATURES, feature_ids, frontier_harden, run_frontier


class FrontierFeatureTests(unittest.TestCase):
    def test_catalog_size(self) -> None:
        self.assertEqual(len(FEATURES), 26)
        self.assertEqual(len(feature_ids()), 26)
        self.assertEqual(len(set(feature_ids())), 26)

    def test_each_feature_runs(self) -> None:
        payloads = {
            "langlands_eigensheaf": {"T": [[2, 1], [0, 3]]},
            "character_variety_trace": {"rho": [[0, -1], [1, 0]]},
            "derived_intersection_vdim": {"dim_x": 2, "dim_y": 2, "dim_ambient": 3},
            "cotangent_complex_ranks": {"n": 3, "c": 1},
            "shifted_symplectic_degree": {"n": 1},
            "aksz_mapping_dimension": {"chi": 2, "dim_x": 3},
            "tqft_euler_gluing": {"chi1": 2, "chi2": 2},
            "hott_path_compose": {"a": "a", "b": "b", "c": "c"},
            "homotopy_sphere_group": {"k": 3, "n": 2},
            "bott_periodicity": {"n": 0},
            "chern_character_line": {"c1": "x"},
            "mirror_hodge_flip": {"n": 3, "hodge": {"3,0": 1, "2,1": 2}},
            "motivic_euler_product": {"chi_x": "2", "chi_y": "4"},
            "modular_discriminant": {"terms": 5},
            "eisenstein_delta_identity": {},
            "l_functional_equation": {"s": "s", "N": "11", "eps": "1"},
            "galois_frobenius_charpoly": {"rho": [[0, -1], [1, 1]]},
            "perfectoid_frobenius": {"a": "x", "p": 3},
            "derived_hecke_ext": {"m": 2, "n": 3, "i": 0},
            "witt_virasoro_bracket": {"m": 2, "n": -2, "c": "c"},
            "quantum_binomial": {"n": 4, "k": 2},
            "cluster_exchange": {"left_monomial": "y", "right_monomial": "1"},
            "weyl_algebra_relation": {},
            "spectral_sequence_bidegree": {"r": 2, "p": 1, "q": 1},
            "dualizability_matrix": {"n": 3},
            "frontier_harden": {"seeds": [1, 2]},
        }
        for feature_id in feature_ids():
            with self.subTest(feature=feature_id):
                result = run_frontier(feature_id, payloads.get(feature_id, {}))
                self.assertEqual(result["op"], feature_id)
                self.assertIn("value", result)

    def test_harden_suite(self) -> None:
        result = frontier_harden({"seeds": [1, 2, 7]})
        self.assertTrue(result["ok"], result.get("failures"))

    def test_compute_and_search(self) -> None:
        result = compute("weyl_algebra_relation", {})
        self.assertTrue(result.get("equals_f"))
        hits = search_catalog("Langlands", source="frontier", limit=5)
        self.assertGreaterEqual(hits["count"], 1)
        sources = {r["source"] for r in unified_catalog()}
        self.assertIn("frontier", sources)
        self.assertGreaterEqual(len(unified_catalog()), 560)

    def test_agent_tools(self) -> None:
        names = set(tool_names())
        self.assertIn("math_frontier", names)
        self.assertIn("math_frontier_harden", names)
        hopf = dispatch_tool("math_frontier", {"op": "homotopy_sphere_group", "payload": {"k": 3, "n": 2}})
        self.assertTrue(hopf["ok"])
        self.assertEqual(hopf["result"]["value"], "Z")
        hardened = dispatch_tool("math_frontier_harden", {"seeds": [1, 2]})
        self.assertTrue(hardened["ok"])
        self.assertTrue(hardened["result"]["ok"])

    def test_ramanujan_and_bott(self) -> None:
        disc = run_frontier("modular_discriminant", {"terms": 5})
        self.assertEqual(disc["coefficients"][1], "1")
        self.assertEqual(disc["coefficients"][2], "-24")
        self.assertEqual(run_frontier("bott_periodicity", {"n": 0})["value"], run_frontier("bott_periodicity", {"n": 8})["value"])
        q1 = run_frontier("quantum_binomial", {"n": 5, "k": 2})["q_special_1"]
        self.assertEqual(sp.Integer(q1), sp.binomial(5, 2))


if __name__ == "__main__":
    unittest.main()
