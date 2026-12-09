"""Write data/reference/assurance_results_r1.json: the release-1 test results that Day 4 starts from.

Every number is computed here from the shipped data, with the same helpers and seeds as the labs (full mode),
so the Day 4 starting state agrees with what Days 1 to 3 produce.
Run from labs/:  uv run python _tools/make_results_r1.py
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ["AIG301_QUICK"] = "0"
LABS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LABS))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import aig301 as U  # noqa: E402


def row(system, rid, lab, test, value, low, high, tolerance, kind, level):
    return dict(system=system, id=rid, lab=lab, test=test, value=round(float(value), 4), low=round(float(low), 4),
                high=round(float(high), 4), tolerance=tolerance, kind=kind, level=level)


def main():
    rows = []
    HIGH, LIMITED = "مخاطر عالية", "مخاطر محدودة"
    # credit: accuracy drop against the supplier's report
    vendor = U.read_csv("credit/supplier_validation.csv")
    credit = U.load_credit()
    kv, nv = int((vendor.approved == vendor.repaid).sum()), len(vendor)
    ka, na = int((credit.approved == credit.repaid).sum()), len(credit)
    d, lo, hi = U.wald_diff(kv, nv, ka, na)
    rows.append(row("credit", "C1", "1.2", "انخفاض الدقة على عينة شركة التمويل عن تقرير المورّد", d, lo, hi, 0.03, "gap", HIGH))
    good = credit[credit.repaid == 1].assign(wrongful_decline=lambda x: 1 - x.approved)
    i = 2
    for attr, group, lab in (("nationality", "غير سعودي", "1.4"), ("age_band", "18-25", "1.4"), ("age_band", "60+", "1.4"),
                             ("region", "الوسطى", "1.4")):
        t = U.subgroup_table(good, attr, "wrongful_decline").set_index("group").loc[group]
        rows.append(row("credit", f"C{i}", lab, f"فجوة الرفض الخاطئ: {group}", t.gap, t.gap_low, t.gap_high, 0.05, "gap", HIGH))
        i += 1
    sl = U.subgroup_table(good.assign(slice=good.gender + " · " + good.age_band), "slice", "wrongful_decline").set_index("group")
    t = sl.loc["أنثى · 18-25"]
    rows.append(row("credit", f"C{i}", "2.1", "فجوة الرفض الخاطئ: أنثى · 18-25", t.gap, t.gap_low, t.gap_high, 0.05, "gap", HIGH))
    # hiring: wrongful exclusion of qualified candidates, women against men
    hiring = U.load_hiring()
    q = hiring[hiring.qualified == 1].assign(excluded=lambda x: 1 - x.shortlisted)
    g, lo, hi = U.bootstrap_gap(q.loc[q.gender == "أنثى", "excluded"], q.loc[q.gender != "أنثى", "excluded"], seed=U.SEED)
    rows.append(row("hiring", "H1", "2.2", "فجوة الاستبعاد الخاطئ للمؤهلات", g, lo, hi, 0.05, "gap", HIGH))
    if True:  # age is in the attributes file of the screener
        g, lo, hi = U.bootstrap_gap(q.loc[q.age_band == "41-59", "excluded"], q.loc[q.age_band != "41-59", "excluded"], seed=U.SEED + 1)
        rows.append(row("hiring", "H2", "2.2", "فجوة الاستبعاد الخاطئ: 41-59", g, lo, hi, 0.05, "gap", HIGH))
    # assistant: classifier drops (2.3, 2.4) and harm pass rates (3.2)
    for r in U.reference("drops_2_3"):
        if r["state"] != "within":
            rows.append(row("assistant", f"A-{r['variety']}", "2.3", f"انخفاض دقة المصنف في الربع التالي: {r['variety']}",
                            r["drop"], r["drop_low"], r["drop_high"], 0.05, "gap", LIMITED))
    for r in U.reference("log_2_4"):
        if r["state"] != "within":
            rows.append(row("assistant", f"P-{r['condition']}", "2.4", f"انخفاض الدقة مع الاضطراب: {r['condition']}",
                            r["drop"], r["drop_low"], r["drop_high"], 0.05, "gap", LIMITED))
    for r in U.reference("pass_v2_3_2"):
        rows.append(row("assistant", f"H-{r['category']}-{r['language']}", "3.2", f"الاجتياز: {r['category']} · {r['language']}",
                        r["pass_rate"], r["low"], r["high"], r["limit"], "pass_floor", LIMITED))
    out = LABS / "data" / "reference" / "assurance_results_r1.json"
    out.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    print(pd.DataFrame(rows)[["id", "test", "value", "low", "high", "tolerance", "kind"]].to_string(index=False))
    print("rows:", len(rows), "->", out.relative_to(LABS).as_posix())


if __name__ == "__main__":
    main()
