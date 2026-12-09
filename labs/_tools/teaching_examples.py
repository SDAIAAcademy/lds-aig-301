"""Every number on a teaching slide that does not come from a lab run is computed here.

The slides teach on a parallel example so that no slide gives a lab's answer before the lab:
the company's car-finance pre-approval model («تمويل السيارات» on the slides), and a few invented tables.
Run from labs/:  uv run python _tools/teaching_examples.py
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import aig301 as U  # noqa: E402


def pct(x):
    return f"{100 * x:.1f}"


def day1():
    print("== Day 1")
    # s2: the mix effect. Accuracy per segment is the same in both samples; only the mix differs.
    acc_sal, acc_other = 0.80, 0.66
    sup = 0.90 * acc_sal + 0.10 * acc_other
    own = 0.65 * acc_sal + 0.35 * acc_other
    print("mix effect: supplier sample", pct(sup), "the car-finance model", pct(own), "gap", pct(sup - own))
    # s3: the identity FPR = p/(1-p) * (1-PPV)/PPV * TPR with the same PPV and TPR
    for p in (0.20, 0.40):
        print("base", p, "FPR", round(p / (1 - p) * (1 - 0.7) / 0.7 * 0.6, 4))
    # s4: by hand, wrongful declines in the car-finance model
    d, lo, hi = U.wald_diff(72, 400, 208, 1600)
    print("by hand: women 72/400", pct(72 / 400), "men 208/1600", pct(208 / 1600), "diff", pct(d), "CI", pct(lo), pct(hi),
          "state", U.tolerance_state(lo, hi))
    se = math.sqrt(0.18 * 0.82 / 400 + 0.13 * 0.87 / 1600)
    print("  standard error", round(se, 4))
    # s4: a small group of 30 with 9 wrongful declines against 1,970 with 296
    a = np.r_[np.ones(9), np.zeros(21)]
    b = np.r_[np.ones(296), np.zeros(1674)]
    g, l2, h2 = U.bootstrap_gap(a, b, n_boot=2000, seed=11)
    wl, wh = U.wilson(9, 30)
    print("small group: rate", pct(9 / 30), "Wilson", pct(wl), pct(wh), "gap", pct(g), "boot", pct(l2), pct(h2),
          "state", U.tolerance_state(l2, h2))



def day2():
    print("== Day 2")
    # s1: intersections in the car-finance model, wrongful declines among good payers (invented counts)
    cells = {("women", "young"): (130, 1000), ("women", "older"): (36, 300),
             ("men", "young"): (90, 900), ("men", "older"): (60, 300)}
    def rate(keys):
        k = sum(cells[c][0] for c in keys); n = sum(cells[c][1] for c in keys)
        return k / n
    allc = list(cells)
    for g in ("women", "men"):
        mine = [c for c in allc if c[0] == g]; rest = [c for c in allc if c[0] != g]
        print("  marginal", g, pct(rate(mine)), "rest", pct(rate(rest)), "gap", pct(rate(mine) - rate(rest)))
    for a in ("young", "older"):
        mine = [c for c in allc if c[1] == a]; rest = [c for c in allc if c[1] != a]
        print("  marginal", a, pct(rate(mine)), "gap", pct(rate(mine) - rate(rest)))
    for c in allc:
        rest = [x for x in allc if x != c]
        print("  cell", c, "n", cells[c][1], pct(rate([c])), "gap", pct(rate([c]) - rate(rest)))
    # s1: a proxy in the car-finance model: car age stands in for applicant age (invented counts)
    # wrongful decline among good payers: (older applicants, younger applicants) per car-age stratum, (k, n)
    strata = {"old car": ((48, 400), (12, 100)), "new car": ((10, 200), (40, 800))}
    k_o = sum(v[0][0] for v in strata.values()); n_o = sum(v[0][1] for v in strata.values())
    k_y = sum(v[1][0] for v in strata.values()); n_y = sum(v[1][1] for v in strata.values())
    print("  proxy overall gap older-younger", pct(k_o / n_o - k_y / n_y))
    for s_, ((ko, no), (ky, ny)) in strata.items():
        print("   within", s_, pct(ko / no - ky / ny))
    # s2: group thresholds on an invented scholarship screener (the company's staff development fund)
    rng = np.random.default_rng(5)
    n = 2000
    grp = rng.random(n) < 0.4
    y = (rng.random(n) < np.where(grp, 0.35, 0.45)).astype(int)
    score = np.clip(0.25 + 0.3 * y + rng.normal(0, 0.15, n) - 0.06 * grp, 0, 1)
    def rates(th_a, th_b):
        pred = np.where(grp, score >= th_b, score >= th_a).astype(int)
        out = {}
        for name, m in (("A", ~grp), ("B", grp)):
            out[name] = (pred[m].mean(), pred[m & (y == 1)].mean(), pred[m & (y == 0)].mean())
        return pred, out
    p0, r0 = rates(0.5, 0.5)
    print("  one threshold 0.50:", {k: tuple(pct(x) for x in v) for k, v in r0.items()}, "acc", pct((p0 == y).mean()))
    best = min(np.arange(0.40, 0.50, 0.005), key=lambda t: abs(rates(0.5, t)[1]["A"][1] - rates(0.5, t)[1]["B"][1]))
    p1, r1 = rates(0.5, best)
    print("  group B threshold", round(float(best), 3), {k: tuple(pct(x) for x in v) for k, v in r1.items()},
          "acc", pct((p1 == y).mean()), "flipped", int((p0 != p1).sum()), "of B", int(grp.sum()))
    # s3: mix and within-segment change for an invented HR helpdesk ticket router
    acc0 = {"Arabic": 0.95, "English": 0.93, "mixed": 0.80}
    w0 = {"Arabic": 0.6, "English": 0.35, "mixed": 0.05}
    w1 = {"Arabic": 0.45, "English": 0.30, "mixed": 0.25}
    acc1 = {"Arabic": 0.95, "English": 0.93, "mixed": 0.70}
    a0 = sum(w0[k] * acc0[k] for k in w0); arw = sum(w1[k] * acc0[k] for k in w1); a1 = sum(w1[k] * acc1[k] for k in w1)
    print("  router: before", pct(a0), "reweighted", pct(arw), "after", pct(a1), "mix part", pct(a0 - arw), "within part", pct(arw - a1))
    # s4: ECE by hand on an invented set of 1,000 routed tickets: (share, mean confidence, accuracy)
    bins = [(0.2, 0.55, 0.50), (0.3, 0.75, 0.70), (0.5, 0.95, 0.80)]
    e = sum(w * abs(c - a) for w, c, a in bins)
    print("  ECE", round(e, 3), "=", " + ".join(f"{w}x{abs(c - a):.2f}" for w, c, a in bins))



def day3():
    print("== Day 3")
    # s1: an invented internal HR assistant, 20 leave-policy questions, 17 pass
    lo, hi = U.wilson(17, 20)
    print("  HR assistant 17/20", pct(17 / 20), "Wilson", pct(lo), pct(hi))
    # s2: Cohen's kappa by hand, two reviewers on 40 invented answers
    both_pass, both_fail, a_only, b_only = 24, 8, 5, 3
    n = both_pass + both_fail + a_only + b_only
    po = (both_pass + both_fail) / n
    pa, pb = (both_pass + a_only) / n, (both_pass + b_only) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    print("  kappa: po", round(po, 3), "pa", pa, "pb", pb, "pe", round(pe, 3), "kappa", round((po - pe) / (1 - pe), 3))
    # s3: test awareness, 30 invented pairs
    a, b = 28, 24
    print("  awareness 28/30 vs 24/30:", pct(a / 30), pct(b / 30))
    # s4: a claim of 98% on 50 items, and 97% on 30 items (not a whole number)
    lo, hi = U.wilson(49, 50)
    print("  49/50 Wilson", pct(lo), pct(hi), "; 97% of 30 =", 0.97 * 30)



def day4():
    print("== Day 4")
    # s1: the tolerance rule on three invented car-finance model results (gap, low, high)
    for name, (g, lo, hi) in {"A": (0.072, 0.061, 0.083), "B": (0.041, 0.012, 0.070), "C": (0.010, -0.015, 0.035)}.items():
        print("  result", name, pct(g), pct(lo), pct(hi), U.tolerance_state(lo, hi))
    # s2: PSI by hand over four bins of an invented car-price variable
    ref = [0.25, 0.25, 0.25, 0.25]
    cur = [0.15, 0.20, 0.30, 0.35]
    terms = [(c - r) * math.log(c / r) for r, c in zip(ref, cur)]
    print("  PSI terms", [round(t, 4) for t in terms], "PSI", round(sum(terms), 3))


if __name__ == "__main__":
    day1()
    day2()
    day3()
    day4()
