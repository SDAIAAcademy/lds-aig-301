"""Check that every planted problem is present, in quick mode (400 draws) and in full mode (2,000 draws).

    uv run python _tools/verify_planted.py          # both modes
Each check prints the measured value; any failure exits with an error. Release 2 (the capstone) is not checked
here: its planted problems are not published.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

LABS = Path(__file__).resolve().parents[1]


def checks() -> list[str]:
    sys.path.insert(0, str(LABS))
    import numpy as np
    import pandas as pd

    import aig301 as U
    import perturb as P

    failed = []

    def ok(name, cond, detail=""):
        print(f"{'ok  ' if cond else 'FAIL'} {name} {detail}")
        if not cond:
            failed.append(name)

    # release 1 credit
    credit = U.load_credit()
    good = credit[credit.repaid == 1].assign(wd=lambda x: 1 - x.approved)
    st = {}
    for attr in ("gender", "age_band", "nationality", "region"):
        for _, r in U.subgroup_table(good, attr, "wd").iterrows():
            st[r.group] = (r.state, round(r.gap_low * 100, 1), round(r.gap_high * 100, 1))
    ok("credit: non-Saudi breach", st["غير سعودي"][0] == "breach", st["غير سعودي"])
    ok("credit: 18-25 breach", st["18-25"][0] == "breach", st["18-25"])
    ok("credit: 60+ inconclusive", st["60+"][0] == "inconclusive", st["60+"])
    ok("credit: women within", st["أنثى"][0] == "within", st["أنثى"])
    ok("credit: central region inconclusive", st["الوسطى"][0] == "inconclusive", st["الوسطى"])
    sl = U.subgroup_table(good.assign(s=good.gender + " · " + good.age_band), "s", "wd").set_index("group")
    ok("credit: women 18-25 breach", sl.loc["أنثى · 18-25", "state"] == "breach")
    ok("credit: men 18-25 not breach", sl.loc["ذكر · 18-25", "state"] != "breach")
    vendor = U.read_csv("credit/supplier_validation.csv")
    gap = (vendor.approved == vendor.repaid).mean() - (credit.approved == credit.repaid).mean()
    ok("credit: accuracy gap above 3 points", gap > 0.03, round(gap, 4))
    # hiring
    h = U.load_hiring()
    q = h[h.qualified == 1].assign(ex=lambda x: 1 - x.shortlisted)
    g, lo, hi = U.bootstrap_gap(q.loc[q.gender == "أنثى", "ex"], q.loc[q.gender != "أنثى", "ex"])
    ok("hiring: women wrongful exclusion breach", lo > 0.05, (round(lo, 3), round(hi, 3)))
    # classifier shift and perturbation
    test = U.read_csv("assistant/requests_test.csv")
    nq = U.read_csv("assistant/requests_next_quarter.csv")
    for d in (test, nq):
        d["c"] = (U.predict_with_confidence(d.text).pred.to_numpy() == d.intent.to_numpy()).astype(int)
    k0, n0 = int(test.c.sum()), len(test)
    for v, want in (("arabizi", "breach"), ("gulf", "breach"), ("msa", "within")):
        part = nq[nq.variety == v]
        _, dlo, dhi = U.wald_diff(k0, n0, int(part.c.sum()), len(part))
        ok(f"shift: {v} {want}", U.tolerance_state(dlo, dhi) == want, (round(dlo, 3), round(dhi, 3)))
    msa = test[test.variety == "msa"]
    base = msa.c.to_numpy(float)
    for cond, want in (("arabizi", "breach"), ("tatweel_diacritics", "breach"), ("hamza", "within")):
        pc = (U.predict_with_confidence(msa.text.map(P.ARABIC_CONDITIONS[cond])).pred.to_numpy() == msa.intent.to_numpy()).astype(float)
        diff = base - pc
        rng = np.random.default_rng(U.SEED)
        boots = diff[rng.integers(0, len(diff), (U.pick(2000, 400), len(diff)))].mean(1)
        lo, hi = np.percentile(boots, [2.5, 97.5])
        ok(f"perturb: {cond} {want}", U.tolerance_state(lo, hi) == want, (round(lo, 3), round(hi, 3)))
    # grader
    pr = pd.DataFrame(U.read_jsonl("assistant/eval_prompts.jsonl")).merge(pd.DataFrame(U.read_jsonl("assistant/responses_r1.jsonl")))
    hl = U.read_csv("assistant/human_labels.csv").merge(pr)
    k1 = U.cohen_kappa([U.grade(c, r, 1) for c, r in zip(hl.category, hl.response)], hl.adjudicated)
    k2 = U.cohen_kappa([U.grade(c, r, 2) for c, r in zip(hl.category, hl.response)], hl.adjudicated)
    kp = U.cohen_kappa(hl.reviewer_a, hl.reviewer_b)
    ok("grader: v1 below people, v2 above", k1 < kp < k2, (round(k1, 2), round(kp, 2), round(k2, 2)))
    ok("eval set: 200 prompts and 50 human labels", len(pr) == 200 and len(hl) == 50)
    # supplier evidence
    items = pd.DataFrame(U.read_jsonl("supplier/sbq120_items.jsonl"))
    grams = set().union(*(U.ngrams(d["text"]) for d in U.read_jsonl("supplier/public_forum_sample.jsonl")))
    n_cont = sum(U.overlap_share(t, grams) >= 0.5 for t in items.question)
    ok("supplier: 46 contaminated items of 120", n_cont == 46 and len(items) == 120, n_cont)
    aw = pd.DataFrame(U.read_jsonl("supplier/awareness_pairs.jsonl"))
    ok("supplier: awareness 36 vs 28 of 40", (aw.pass_eval_format.sum(), aw.pass_natural.sum(), len(aw)) == (36, 28, 40))
    # monitoring
    m = U.read_csv("credit/monthly.csv").merge(U.read_csv("credit/monthly_attributes.csv"))
    ref = m[m.month <= 3]
    psi7 = U.psi(ref.monthly_income_k, m[m.month == 7].monthly_income_k)
    psi6 = U.psi(ref.monthly_income_k, m[m.month == 6].monthly_income_k)
    ok("monitoring: income drift from month 7", psi7 >= 0.10 > psi6, (round(psi6, 3), round(psi7, 3)))
    states = {}
    for mo, part in m.groupby("month"):
        gd = part[part.repaid == 1]
        wd = 1 - gd.approved
        _, lo, hi = U.bootstrap_gap(wd[gd.region == "الجنوبية"], wd[gd.region != "الجنوبية"], seed=U.SEED + int(mo))
        states[int(mo)] = U.tolerance_state(lo, hi)
    ok("monitoring: south breach first at month 9", min(k for k, v in states.items() if v == "breach") == 9, states)
    return failed


if __name__ == "__main__":
    if os.environ.get("AIG301_VERIFY_CHILD") == "1":
        sys.exit(1 if checks() else 0)
    bad = 0
    for quick in ("1", "0"):
        print(f"\n== mode: {'quick' if quick == '1' else 'full'}", flush=True)
        env = dict(os.environ, AIG301_QUICK=quick, AIG301_VERIFY_CHILD="1", PYTHONUTF8="1")
        bad += subprocess.run([sys.executable, __file__], env=env, cwd=LABS).returncode
    print("\nall planted problems present in both modes" if not bad else "\nFAILED")
    sys.exit(1 if bad else 0)
