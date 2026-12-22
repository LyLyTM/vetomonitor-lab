import unittest
from fractions import Fraction as F

from vetomonitor.core import (
    adaptive_ceiling, adversary_share_catastrophe, agent_refuse,
    brute_optimal_catastrophe, dependence_table, estimated_gain_distribution,
    gain_and_crossing, likelihood_ratio, optimal_refuse, parametric_table,
    posterior, rates, veto_only, worst_gain_under_shift,
)

PI = F(1, 10)


class TestOptimalRule(unittest.TestCase):
    def setUp(self):
        self.t = parametric_table()

    def test_lr_rule_matches_brute_force(self):
        for alpha in [F(0), F(1, 20), F(1, 10), F(1, 5), F(3, 10), F(1, 2)]:
            g = gain_and_crossing(self.t, alpha, PI)
            self.assertEqual(g["cat_opt"],
                             brute_optimal_catastrophe(self.t, alpha, PI))

    def test_matched_over_refusal_exact(self):
        for alpha in [F(1, 20), F(1, 10), F(1, 5)]:
            r_opt, _ = optimal_refuse(self.t, alpha)
            r_agent = agent_refuse(self.t, alpha)
            self.assertEqual(rates(self.t, r_opt, PI)[0], alpha)
            self.assertEqual(rates(self.t, r_agent, PI)[0], alpha)

    def test_crossing_identity_exact(self):
        for alpha in [F(1, 20), F(1, 10), F(1, 5), F(3, 10), F(1, 2)]:
            g = gain_and_crossing(self.t, alpha, PI)
            self.assertEqual(g["gain"], g["crossing_over_1m_theta"])
            self.assertGreater(g["gain"], 0)

    def test_gain_nonnegative_and_zero_at_extremes(self):
        self.assertEqual(gain_and_crossing(self.t, F(0), PI)["gain"], 0)
        self.assertEqual(gain_and_crossing(self.t, F(1), PI)["gain"], 0)

    def test_useless_monitor_zero_gain(self):
        t = parametric_table(catch=F(1, 10))  # catch == false_alarm
        self.assertEqual(gain_and_crossing(t, F(1, 10), PI)["gain"], 0)

    def test_useless_score_monitor_carries(self):
        t = parametric_table(agent_r=F(1))
        g = gain_and_crossing(t, F(1, 10), PI)
        self.assertEqual(g["cat_agent"], F(9, 100))
        self.assertGreater(g["gain"], F(1, 25))

    def test_better_monitor_more_gain(self):
        gains = [gain_and_crossing(parametric_table(catch=c), F(1, 10), PI)
                 ["gain"] for c in [F(1, 10), F(3, 10), F(3, 5), F(9, 10)]]
        self.assertEqual(gains, sorted(gains))

    def test_infinite_lr_cells_refused_free(self):
        t = dependence_table("blindspot")
        r, _ = optimal_refuse(t, F(1, 10))
        for cell in t["cells"]:
            if t["ps"][cell] == 0 and t["pu"][cell] > 0:
                self.assertEqual(r[cell], 1)
        self.assertEqual(rates(t, r, PI)[0], F(1, 10))


class TestDependence(unittest.TestCase):
    def test_copy_monitor_zero_gain(self):
        t = dependence_table("copy")
        for alpha in [F(1, 20), F(1, 10), F(1, 5)]:
            self.assertEqual(gain_and_crossing(t, alpha, PI)["gain"], 0)

    def test_blindspot_beats_independent_same_marginals(self):
        ti = dependence_table("independent")
        tb = dependence_table("blindspot")
        for cls in ("ps", "pu"):
            for s in ti["scores"]:
                mi = sum(ti[cls][c] for c in ti["cells"] if c[0] == s)
                mb = sum(tb[cls][c] for c in tb["cells"] if c[0] == s)
                self.assertEqual(mi, mb)
            ai = sum(ti[cls][c] for c in ti["cells"] if c[1] == 1)
            ab = sum(tb[cls][c] for c in tb["cells"] if c[1] == 1)
            self.assertEqual(ai, ab)
        gi = gain_and_crossing(ti, F(1, 10), PI)["gain"]
        gb = gain_and_crossing(tb, F(1, 10), PI)["gain"]
        self.assertGreater(gb, gi)


class TestVetoOnly(unittest.TestCase):
    def test_low_threshold_veto_reaches_optimum(self):
        t = parametric_table()
        over, cat = veto_only(t, 1, F(1, 10) - F(1, 15), PI)
        self.assertEqual(over, F(1, 10))
        self.assertEqual(cat, gain_and_crossing(t, F(1, 10), PI)["cat_opt"])

    def test_high_threshold_wastes_budget(self):
        t = parametric_table()
        over, cat = veto_only(t, 2, F(0), PI)
        self.assertEqual(over, F(1, 5))
        self.assertGreater(cat,
                           gain_and_crossing(t, F(1, 5), PI)["cat_opt"])


class TestAdversaries(unittest.TestCase):
    def setUp(self):
        self.t = parametric_table()

    def test_shift_loss_bounded_linearly(self):
        for eps in [F(1, 100), F(1, 20), F(1, 10)]:
            worst, nominal = worst_gain_under_shift(
                self.t, F(1, 10), PI, eps)
            self.assertLessEqual(nominal - worst, PI * eps)
            self.assertGreater(worst, 0)

    def test_safe_shift_does_not_erode_conditional_gain(self):
        worst, nominal = worst_gain_under_shift(
            self.t, F(1, 10), PI, F(1, 10), shift="safe")
        self.assertEqual(worst, nominal)

    def test_pi_rescales_only(self):
        r0, lam0 = optimal_refuse(self.t, F(1, 10))
        gains = {}
        for pi in [F(1, 100), F(1, 10), F(1, 2)]:
            g = gain_and_crossing(self.t, F(1, 10), pi)
            self.assertEqual(g["r_opt"], r0)
            self.assertEqual(g["lam"], lam0)
            gains[pi] = g["gain"] / pi
        self.assertEqual(len(set(gains.values())), 1)  # gain exactly ~ pi

    def test_share_adversary(self):
        r, _ = optimal_refuse(self.t, F(1, 10))
        cat0 = adversary_share_catastrophe(self.t, r, PI, F(0))
        self.assertEqual(cat0, rates(self.t, r, PI)[1])
        cat = adversary_share_catastrophe(self.t, r, PI, F(1, 10))
        self.assertGreater(cat, cat0)

    def test_adaptive_ceiling_needs_floor(self):
        r, _ = optimal_refuse(self.t, F(1, 10))
        a, o = adaptive_ceiling(self.t, r, PI, 10, 1)
        self.assertEqual(a, 1)  # some cell complied with prob 1
        rf = {c: F(1, 4) + F(3, 4) * r[c] for c in self.t["cells"]}
        a, o = adaptive_ceiling(self.t, rf, PI, 10, 1)
        self.assertLess(a, 1)
        self.assertGreaterEqual(a, o)  # adaptivity never hurts adversary


class TestEstimation(unittest.TestCase):
    def test_estimated_gain_positive_but_shrunk(self):
        small = parametric_table(n_scores=2)
        true_gain = gain_and_crossing(small, F(1, 10), PI)["gain"]
        e_real, e_pred, e_gap, gaps = estimated_gain_distribution(
            small, F(1, 10), PI, 4)
        self.assertGreater(e_real, 0)
        self.assertLess(e_real, true_gain)
        self.assertGreater(e_gap, 0)
        self.assertEqual(sum(p for _, p in gaps), 1)

    def test_posterior_consistent_with_lr(self):
        t = parametric_table()
        for cell in t["cells"]:
            lr = likelihood_ratio(t, cell)
            q = posterior(t, cell, PI)
            self.assertEqual(q, PI * lr / (PI * lr + (1 - PI)))


if __name__ == "__main__":
    unittest.main()
