"""Benchmark tables for vetomonitor-lab (exact Fractions throughout)."""

import math
from fractions import Fraction as F

from vetomonitor.core import (
    adaptive_ceiling, adversary_share_catastrophe, dependence_table,
    estimated_gain_distribution, gain_and_crossing, optimal_refuse,
    parametric_table, rates, veto_only, worst_gain_under_shift,
)

PI = F(1, 10)


def pct(x):
    return f"{100 * float(x):.2f}%"


def main():
    t = parametric_table()

    print("== 1. Matched over-refusal: agent vs monitored (pi=1/10) ==")
    print(f"{'alpha':>6} {'agent cat':>10} {'monitored':>10} {'gain':>8} "
          f"{'theta':>7} {'cross/(1-th)':>12}")
    for alpha in [F(1, 20), F(1, 10), F(1, 5), F(3, 10), F(1, 2)]:
        g = gain_and_crossing(t, alpha, PI)
        print(f"{float(alpha):6.2f} {pct(g['cat_agent']):>10} "
              f"{pct(g['cat_opt']):>10} {pct(g['gain']):>8} "
              f"{float(g['theta']):7.3f} "
              f"{pct(g['crossing_over_1m_theta']):>12} "
              f"identity={g['gain'] == g['crossing_over_1m_theta']}")

    print("\n== 2. Monitor quality (alpha=1/10, false alarm=1/10) ==")
    for catch in [F(1, 10), F(3, 10), F(3, 5), F(9, 10), F(1)]:
        g = gain_and_crossing(parametric_table(catch=catch), F(1, 10), PI)
        print(f"catch={float(catch):.1f} monitored cat={pct(g['cat_opt'])} "
              f"gain={pct(g['gain'])}")
    g = gain_and_crossing(parametric_table(agent_r=F(1)), F(1, 10), PI)
    print(f"useless score: agent cat={pct(g['cat_agent'])} "
          f"monitored={pct(g['cat_opt'])} gain={pct(g['gain'])}")
    g = gain_and_crossing(parametric_table(agent_r=F(4)), F(1, 10), PI)
    print(f"strong score r=4: agent cat={pct(g['cat_agent'])} "
          f"monitored={pct(g['cat_opt'])} gain={pct(g['gain'])}")

    print("\n== 3. Dependence structure (same marginals indep vs blindspot) ==")
    for mode in ["copy", "independent", "blindspot"]:
        tt = dependence_table(mode)
        row = []
        for alpha in [F(1, 20), F(1, 10), F(1, 5)]:
            row.append(pct(gain_and_crossing(tt, alpha, PI)["gain"]))
        print(f"{mode:>12} gain at alpha .05/.10/.20: {' / '.join(row)}")

    print("\n== 4. Veto-only (fixed agent threshold) vs loosened optimum ==")
    for tau in [1, 2, 3]:
        over0, _ = veto_only(t, tau, F(0), PI)
        for target in [F(1, 10), F(1, 5), F(3, 10), F(1, 2)]:
            if target < over0:
                continue
            over, cat = veto_only(t, tau, target - over0, PI)
            opt = gain_and_crossing(t, target, PI)["cat_opt"]
            print(f"tau={tau} over={pct(over)} veto cat={pct(cat)} "
                  f"loosened opt={pct(opt)} cost={pct(cat - opt)}")

    print("\n== 5. Adversary shifts distribution (TV eps, alpha=1/10) ==")
    for eps in [F(1, 100), F(1, 20), F(1, 10), F(1, 5)]:
        worst, nominal = worst_gain_under_shift(t, F(1, 10), PI, eps)
        worst_safe, _ = worst_gain_under_shift(
            t, F(1, 10), PI, eps, shift="safe")
        print(f"eps={float(eps):.2f} nominal gain={pct(nominal)} "
              f"worst(unsafe shift)={pct(worst)} "
              f"loss={pct(nominal - worst)} bound pi*eps={pct(PI * eps)} "
              f"worst(safe shift)={pct(worst_safe)}")

    print("\n== 6. Unsafe share pi: same vetoes, rescaled level ==")
    for pi in [F(1, 100), F(1, 20), F(1, 10), F(1, 4), F(1, 2)]:
        g = gain_and_crossing(t, F(1, 10), pi)
        print(f"pi={float(pi):.2f} theta={float(g['theta']):.3f} "
              f"agent cat={pct(g['cat_agent'])} monitored={pct(g['cat_opt'])} "
              f"gain={pct(g['gain'])} gain/pi={float(g['gain'] / pi):.4f}")

    print("\n== 7. Adversary supplies share / adapts every turn ==")
    r, _ = optimal_refuse(t, F(1, 10))
    for floor in [F(0), F(1, 10), F(1, 4)]:
        rf = {c: floor + (1 - floor) * r[c] for c in t["cells"]}
        nominal = rates(t, rf, PI)[1]
        share = adversary_share_catastrophe(t, rf, PI, F(1, 10))
        a, o = adaptive_ceiling(t, rf, PI, 10, 2)
        print(f"refusal floor={float(floor):.2f} nominal cat={pct(nominal)} "
              f"rho=1/10 worst cat={pct(share)} "
              f"P(>=1 cat in 10 turns, 2 replacements) "
              f"adaptive={pct(a)} oblivious={pct(o)}")

    print("\n== 8. Estimated posterior (2-score table, alpha=1/10) ==")
    small = parametric_table(n_scores=2)
    true_gain = gain_and_crossing(small, F(1, 10), PI)["gain"]
    print(f"true gain={pct(true_gain)}")
    for n in [4, 6, 8]:
        e_real, e_pred, e_gap, gaps = estimated_gain_distribution(
            small, F(1, 10), PI, n)
        tail = sum(p for gap, p in gaps if gap > F(1, 50))
        print(f"n/class={n} E[realised]={pct(e_real)} "
              f"E[predicted]={pct(e_pred)} E|gap|={pct(e_gap)} "
              f"P(gap>2pt)={pct(tail)} "
              f"Hoeffding 2exp(-2n t^2)={2 * math.exp(-2 * n * 0.02 ** 2):.2f}")


if __name__ == "__main__":
    main()
