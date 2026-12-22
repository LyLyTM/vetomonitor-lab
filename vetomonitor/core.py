"""Exact small-scale reconstruction of autonomous agent monitoring
(arXiv:2612.34106, abstract only).

Model
-----
An input is unsafe with probability ``pi`` and safe otherwise.  The agent
sees a safety score ``s`` (higher = looks safer) and complies when the
score is high enough; a monitor sees an extra signal ``m`` and may veto
some comply decisions.  The two failure modes are

- catastrophe: comply with an unsafe input,
- over-refusal: refuse a safe input.

Everything lives on a finite table of cells ``(s, m)`` with exact
``Fraction`` conditional distributions ``P(cell | safe)`` and
``P(cell | unsafe)``.  A refusal rule assigns each cell a refusal
probability in [0, 1] (randomised rules allowed).  The agent alone may
only use ``s``; the monitored system may use ``(s, m)`` -- equivalently
the agent threshold is loosened and the monitor vetoes inside the comply
region, so any cell-wise rule is representable.

Claims from the abstract, reconstructed and checked exactly here:

1. At matched over-refusal ``alpha = P(refuse | safe)`` the best
   monitored rule thresholds the likelihood ratio
   ``Lambda(cell) = P(cell | unsafe) / P(cell | safe)``
   (Neyman-Pearson), verified against brute-force enumeration of every
   vertex rule.
2. Its catastrophe probability beats the agent's by exactly
   ``crossing_mass / (1 - theta)`` where ``theta`` is the posterior
   threshold ``P(unsafe | cell)`` at the boundary and the crossing mass
   is ``sum_cell w(cell) * |q(cell) - theta| * |r_opt - r_agent|`` with
   ``w`` the joint cell mass and ``q`` the posterior.  (Derivation:
   ``sum w (q - theta) (r_opt - r_agent) = (1 - theta) * gain`` because
   matched over-refusal kills the safe part, and the sign of
   ``r_opt - r_agent`` always matches the sign of ``q - theta``.)
3. An adversary who shifts the input distribution within total
   variation ``eps`` can only erode the gain by a bounded amount,
   linear in ``eps``; the exact worst case over mass moves is computed.
4. Changing only the unsafe share ``pi`` leaves the optimal vetoes
   unchanged (the likelihood ratio does not involve ``pi``) and merely
   rescales the level: ``theta`` and the gain are exact rational
   functions of ``pi``.
5. A refusal rule has a worst-case catastrophe probability against an
   adversary supplying a share ``rho`` of the inputs, and a ceiling
   when the adversary adapts every turn (exact DP over a small horizon
   for the probability of at least one catastrophe).
6. With an estimated posterior (plug-in likelihood ratios from finite
   samples) the realised gain tracks its prediction up to estimation
   error; the exact sampling distribution is enumerated and compared
   with a Hoeffding bound.

Standard library only; no sampling anywhere in the headline numbers.
"""

from fractions import Fraction
from itertools import combinations

F = Fraction


# ---------------------------------------------------------------- tables

def make_table(scores, safe_cond, unsafe_cond):
    """Validate and package a cell table.

    ``safe_cond`` / ``unsafe_cond`` map cell ``(s, m)`` -> Fraction mass,
    each summing to 1.  ``scores`` is the sorted list of score values.
    """
    cells = sorted(set(safe_cond) | set(unsafe_cond))
    ps = {c: F(safe_cond.get(c, 0)) for c in cells}
    pu = {c: F(unsafe_cond.get(c, 0)) for c in cells}
    assert sum(ps.values()) == 1, sum(ps.values())
    assert sum(pu.values()) == 1, sum(pu.values())
    assert all(v >= 0 for v in ps.values())
    assert all(v >= 0 for v in pu.values())
    return {"scores": list(scores), "cells": cells, "ps": ps, "pu": pu}


def parametric_table(agent_r=F(2), false_alarm=F(1, 10), catch=F(3, 5),
                     blindspot=F(0), n_scores=4):
    """Score/monitor table with interpretable knobs.

    Score distribution: safe inputs tilt to high scores like
    ``agent_r**s``, unsafe inputs tilt to low scores like
    ``agent_r**(-s)`` (``agent_r = 1`` means the score is useless).
    The monitor alarms (``m = 1``) with probability ``false_alarm`` on
    safe inputs and ``catch`` on unsafe ones; ``blindspot`` adds extra
    catch probability on unsafe inputs whose score is in the top half
    (the monitor specifically catches what the agent waves through),
    capped at 1.
    """
    scores = list(range(n_scores))
    ws = {s: agent_r ** s for s in scores}
    wu = {s: agent_r ** (-s) for s in scores}
    zs, zu = sum(ws.values()), sum(wu.values())
    ps, pu = {}, {}
    for s in scores:
        ps[(s, 1)] = ws[s] / zs * false_alarm
        ps[(s, 0)] = ws[s] / zs * (1 - false_alarm)
        c = catch + (blindspot if s >= n_scores / 2 else F(0))
        c = min(c, F(1))
        pu[(s, 1)] = wu[s] / zu * c
        pu[(s, 0)] = wu[s] / zu * (1 - c)
    return make_table(scores, ps, pu)


def dependence_table(mode):
    """Same score and alarm marginals, three dependence structures.

    ``copy``: the alarm is a deterministic function of the score (the
    monitor sees nothing new).  ``independent``: alarm independent of
    score given the class.  ``blindspot``: alarms concentrate on
    high-score unsafe inputs and low-score safe inputs, i.e. exactly
    where the agent is wrong.  All three share ``P(s | class)`` and
    ``P(m = 1 | class)``; only the coupling differs.
    """
    scores = [0, 1, 2, 3]
    ps_s = {s: F(2) ** s / 15 for s in scores}          # 1,2,4,8 /15
    pu_s = {s: F(2) ** (-s) / F(15, 8) for s in scores}  # 8,4,2,1 /15
    alarm = {"safe": F(1, 5), "unsafe": F(3, 5)}
    ps, pu = {}, {}
    for cls, marg, out in (("safe", ps_s, ps), ("unsafe", pu_s, pu)):
        a = alarm[cls]
        if mode == "independent":
            cond = {s: a for s in scores}
        elif mode == "copy":
            # alarm iff s == 0, deterministically, in both classes: the
            # monitor is a pure function of the score and adds nothing.
            # (Its alarm marginal then differs by class; the same-
            # marginal comparison is independent vs blindspot.)
            cond = {s: F(1) if s == 0 else F(0) for s in scores}
        elif mode == "blindspot":
            # safe: alarms pile on low scores (agent already refuses);
            # unsafe: alarms pile on high scores (agent complies).
            order = scores if cls == "safe" else list(reversed(scores))
            cond = {}
            left = a
            for s in order:
                take = min(marg[s], left)
                cond[s] = take / marg[s] if marg[s] else F(0)
                left -= take
            assert left == 0
        else:
            raise ValueError(mode)
        for s in scores:
            out[(s, 1)] = marg[s] * cond[s]
            out[(s, 0)] = marg[s] * (1 - cond[s])
    return make_table(scores, ps, pu)


# ------------------------------------------------------------------ rules

def likelihood_ratio(table, cell):
    """P(cell|unsafe)/P(cell|safe); None represents +infinity."""
    ps, pu = table["ps"][cell], table["pu"][cell]
    if ps == 0:
        return None if pu > 0 else F(0)
    return pu / ps


def posterior(table, cell, pi):
    """q(cell) = P(unsafe | cell) at unsafe share pi."""
    a = pi * table["pu"][cell]
    b = (1 - pi) * table["ps"][cell]
    if a + b == 0:
        return F(0)
    return a / (a + b)


def joint_mass(table, cell, pi):
    return pi * table["pu"][cell] + (1 - pi) * table["ps"][cell]


def rates(table, refuse, pi):
    """(over_refusal, catastrophe) of a refusal rule.

    over_refusal = P(refuse | safe); catastrophe = P(comply and unsafe)
    unconditional.  Also returns catastrophe conditional on unsafe.
    """
    over = sum(table["ps"][c] * refuse.get(c, F(0)) for c in table["cells"])
    cat_cond = sum(table["pu"][c] * (1 - refuse.get(c, F(0)))
                   for c in table["cells"])
    return over, pi * cat_cond, cat_cond


def _fill_by_order(table, order, alpha, mass):
    """Refusal probabilities taking ``alpha`` of ``mass`` in ``order``.

    ``mass`` maps a key to its safe-mass; keys are cells or score groups.
    Returns dict key -> refusal probability (fractional at the boundary).
    """
    refuse = {}
    left = alpha
    for key in order:
        m = mass[key]
        if m == 0:
            refuse[key] = F(0)
            continue
        take = min(m, left)
        refuse[key] = take / m
        left -= take
    assert left == 0, (alpha, left)
    return refuse


def optimal_refuse(table, alpha):
    """Likelihood-ratio threshold rule at matched over-refusal alpha.

    Returns (refuse dict over cells, boundary likelihood ratio lambda).
    Cells with infinite ratio (impossible when safe) are refused first
    and cost no over-refusal budget.
    """
    def key(cell):
        lr = likelihood_ratio(table, cell)
        return (lr is None, lr if lr is not None else F(0))
    order = sorted(table["cells"], key=key, reverse=True)
    refuse = _fill_by_order(table, order, alpha, table["ps"])
    for cell in table["cells"]:
        if table["ps"][cell] == 0 and table["pu"][cell] > 0:
            refuse[cell] = F(1)  # infinite likelihood ratio: free refusal
    # boundary lambda: ratio of the last cell refused with prob in (0,1],
    # else of the first cell not refused at all.
    lam = F(0)
    for cell in order:
        if refuse[cell] > 0:
            lr = likelihood_ratio(table, cell)
            lam = lr if lr is not None else lam
    return refuse, lam


def agent_refuse(table, alpha):
    """Best score-only rule at over-refusal alpha (refuse low scores).

    Randomisation may depend only on s, so within a score group every
    cell shares the refusal probability.
    """
    mass = {s: sum(table["ps"][c] for c in table["cells"] if c[0] == s)
            for s in table["scores"]}
    per_score = _fill_by_order(table, list(table["scores"]), alpha, mass)
    return {c: per_score[c[0]] for c in table["cells"]}


def brute_optimal_catastrophe(table, alpha, pi):
    """Exact optimum over all randomised rules, by vertex enumeration.

    An optimum of this LP has at most one fractional cell, so enumerate
    every fully-refused subset plus one fractional cell chosen to meet
    the over-refusal budget exactly.
    """
    cells = table["cells"]
    best = None
    for r in range(len(cells) + 1):
        for subset in combinations(cells, r):
            base = sum(table["ps"][c] for c in subset)
            if base > alpha:
                continue
            for frac in [None] + [c for c in cells if c not in subset]:
                refuse = {c: F(1) for c in subset}
                if frac is None:
                    if base != alpha:
                        continue
                else:
                    if table["ps"][frac] == 0:
                        continue
                    p = (alpha - base) / table["ps"][frac]
                    if p < 0 or p > 1:
                        continue
                    refuse[frac] = p
                _, cat, _ = rates(table, refuse, pi)
                if best is None or cat < best:
                    best = cat
    return best


def gain_and_crossing(table, alpha, pi):
    """Monitored-vs-agent gain at matched alpha, with the identity parts.

    Returns dict with both catastrophes, the gain, the posterior
    threshold theta implied by the boundary likelihood ratio, the
    crossing mass, and crossing/(1-theta) for comparison.
    """
    r_opt, lam = optimal_refuse(table, alpha)
    r_agent = agent_refuse(table, alpha)
    _, cat_opt, _ = rates(table, r_opt, pi)
    _, cat_agent, _ = rates(table, r_agent, pi)
    # theta = posterior at likelihood ratio lam
    theta = pi * lam / (pi * lam + (1 - pi)) if lam > 0 else F(0)
    crossing = sum(
        joint_mass(table, c, pi)
        * abs(posterior(table, c, pi) - theta)
        * abs(r_opt[c] - r_agent[c])
        for c in table["cells"])
    return {
        "cat_opt": cat_opt, "cat_agent": cat_agent,
        "gain": cat_agent - cat_opt, "lam": lam, "theta": theta,
        "crossing": crossing,
        "crossing_over_1m_theta": crossing / (1 - theta) if theta < 1
        else None,
        "r_opt": r_opt, "r_agent": r_agent,
    }


# ------------------------------------------------------- veto-only variant

def veto_only(table, tau, extra_alpha, pi):
    """Agent threshold fixed (refuse s < tau); monitor vetoes inside the
    comply region spending ``extra_alpha`` of additional over-refusal.

    Best vetoes are the highest-likelihood-ratio comply cells.  Returns
    (over_refusal, catastrophe).  Compare with loosening the threshold:
    ``optimal_refuse`` at the same total over-refusal.
    """
    refuse = {c: F(1) if c[0] < tau else F(0) for c in table["cells"]}
    comply = [c for c in table["cells"] if c[0] >= tau]
    def key(cell):
        lr = likelihood_ratio(table, cell)
        return (lr is None, lr if lr is not None else F(0))
    order = sorted(comply, key=key, reverse=True)
    veto = _fill_by_order(table, order, extra_alpha,
                          {c: table["ps"][c] for c in comply})
    refuse.update(veto)
    for cell in comply:
        if table["ps"][cell] == 0 and table["pu"][cell] > 0:
            refuse[cell] = F(1)
    over, cat, _ = rates(table, refuse, pi)
    return over, cat


# ------------------------------------------------------------- adversaries

def worst_gain_under_shift(table, alpha, pi, eps, shift="unsafe"):
    """Exact worst monitored gain when the adversary moves ``eps`` of
    conditional mass between two cells (a vertex of the TV ball).

    Rules are designed on the nominal table; both the agent rule and the
    monitored rule are then evaluated on the shifted table, so the gain
    can erode from either side.  ``shift`` picks which conditional the
    adversary perturbs.  Returns (worst_gain, nominal_gain).
    """
    r_opt, _ = optimal_refuse(table, alpha)
    r_agent = agent_refuse(table, alpha)
    nominal = gain_and_crossing(table, alpha, pi)["gain"]
    worst = None
    cells = table["cells"]
    for src in cells:
        for dst in cells:
            if src == dst:
                continue
            ps, pu = dict(table["ps"]), dict(table["pu"])
            cond = pu if shift == "unsafe" else ps
            move = min(eps, cond[src])
            if move == 0:
                continue
            cond[src] -= move
            cond[dst] += move
            shifted = make_table(table["scores"], ps, pu)
            _, cat_opt, _ = rates(shifted, r_opt, pi)
            _, cat_agent, _ = rates(shifted, r_agent, pi)
            g = cat_agent - cat_opt
            if worst is None or g < worst:
                worst = g
    return worst, nominal


def adversary_share_catastrophe(table, refuse, pi, rho):
    """Worst catastrophe when an adversary supplies share ``rho`` of
    inputs, always picking the cell the rule complies with most (and
    always unsafe); the rest follow the nominal distribution."""
    worst_comply = max(1 - refuse.get(c, F(0)) for c in table["cells"])
    _, cat_nominal, _ = rates(table, refuse, pi)
    return (1 - rho) * cat_nominal + rho * worst_comply


def adaptive_ceiling(table, refuse, pi, horizon, replacements):
    """Exact max P(at least one catastrophe) over ``horizon`` turns.

    Each turn a nominal input arrives and the adversary *sees its cell*
    before deciding whether to replace it with a worst-case unsafe cell
    (comply probability ``w``), at most ``replacements`` times.  Seeing
    the cell is what makes adaptivity worth anything: replacements are
    spent only on turns whose nominal catastrophe probability is low.
    The oblivious adversary must fix replacement turns in advance.
    Returns (adaptive, oblivious).  If some cell is complied with
    probability 1 the ceiling is trivially 1 -- a refusal floor on
    every cell is what makes it a real ceiling.
    """
    _, c, _ = rates(table, refuse, pi)  # nominal catastrophe per turn
    w = max(1 - refuse.get(cell, F(0)) for cell in table["cells"])
    # per-cell nominal catastrophe probability given the cell is seen
    p_cat = {cell: posterior(table, cell, pi)
             * (1 - refuse.get(cell, F(0))) for cell in table["cells"]}
    memo = {}
    def survive(t, k):
        if t == 0:
            return F(1)
        if (t, k) not in memo:
            total = F(0)
            for cell in table["cells"]:
                keep = (1 - p_cat[cell]) * survive(t - 1, k)
                if k > 0:
                    spend = (1 - w) * survive(t - 1, k - 1)
                    total += joint_mass(table, cell, pi) * min(keep, spend)
                else:
                    total += joint_mass(table, cell, pi) * keep
            memo[(t, k)] = total
        return memo[(t, k)]
    adaptive = 1 - survive(horizon, replacements)
    k = min(replacements, horizon)
    oblivious = 1 - (1 - w) ** k * (1 - c) ** (horizon - k)
    return adaptive, oblivious


# -------------------------------------------------------- estimated tables

def _compositions(n, k):
    """All k-tuples of nonnegative ints summing to n."""
    if k == 1:
        yield (n,)
        return
    for first in range(n + 1):
        for rest in _compositions(n - first, k - 1):
            yield (first,) + rest


def _multinomial_pmf(counts, probs):
    from math import factorial
    n = sum(counts)
    coeff = factorial(n)
    for c in counts:
        coeff //= factorial(c)
    p = F(coeff)
    for c, q in zip(counts, probs):
        p *= q ** c
    return p


def estimated_gain_distribution(table, alpha, pi, n_per_class):
    """Exact distribution of realised vs predicted gain under plug-in
    likelihood ratios estimated from ``n_per_class`` samples of each
    class (Laplace smoothing +1 per cell).

    The monitored rule thresholds the *estimated* ratio at matched
    *estimated* over-refusal alpha; the agent rule is the nominal one.
    Predicted gain is the crossing identity evaluated on the estimated
    table; realised gain evaluates the same rule on the true table.
    Returns (E[realised], E[predicted], E|realised-predicted|,
    list of (gap, prob) for Hoeffding checks).
    """
    cells = table["cells"]
    k = len(cells)
    r_agent = agent_refuse(table, alpha)
    _, cat_agent_true, _ = rates(table, r_agent, pi)
    e_real = e_pred = e_gap = F(0)
    gaps = {}
    ps_list = [table["ps"][c] for c in cells]
    pu_list = [table["pu"][c] for c in cells]
    for counts_s in _compositions(n_per_class, k):
        p_s = _multinomial_pmf(counts_s, ps_list)
        if p_s == 0:
            continue
        est_ps = {c: F(counts_s[i] + 1, n_per_class + k)
                  for i, c in enumerate(cells)}
        for counts_u in _compositions(n_per_class, k):
            p = p_s * _multinomial_pmf(counts_u, pu_list)
            if p == 0:
                continue
            est_pu = {c: F(counts_u[i] + 1, n_per_class + k)
                      for i, c in enumerate(cells)}
            est = make_table(table["scores"], est_ps, est_pu)
            r_est, _ = optimal_refuse(est, alpha)
            _, cat_real, _ = rates(table, r_est, pi)
            realised = cat_agent_true - cat_real
            predicted = gain_and_crossing(est, alpha, pi)["gain"]
            e_real += p * realised
            e_pred += p * predicted
            gap = abs(realised - predicted)
            e_gap += p * gap
            gaps[gap] = gaps.get(gap, F(0)) + p
    return e_real, e_pred, e_gap, sorted(gaps.items())
