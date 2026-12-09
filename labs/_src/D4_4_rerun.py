# %% [markdown]
# # المختبر 4.4 · إعادة التشغيل بمعلَّمة يختارها المقيّم
#
# اليوم 4 · الجلسة 4 (الدفاع عن التوصية) · 35 د.
#
# تعيد تشغيل اختبار الفئات الفرعية بمعلَّمات بديلة كما في المناقشة، وتشرح التغير، ثم تختار نظام المشروع الختامي وتكتب خطة اختباراته.
#
# **المهام**
# - [ ] أعد تشغيل اختبار الفئات بالمعلَّمات الأصلية وسجّله · 6 د.
# - [ ] أعد التشغيل بثلاث معلَّمات بديلة · 9 د.
# - [ ] اشرح تغير النتيجة لكل معلَّمة في جملتين · 8 د.
# - [ ] اختر نظام المشروع الختامي واكتب خطة اختباراته · 10 د.
# - [ ] تحقق من سجل التشغيل · 2 د.
# - [ ] ✱ إضافي · توقّع قبل التشغيل أثر خفض حد القبول ثم تحقق

# %%
import os, sys, subprocess
from pathlib import Path

IN_COLAB = "google.colab" in sys.modules
if IN_COLAB:
    REPO_URL = "https://github.com/SDAIAAcademy/lds-aig-301.git"
    if not Path("/content/lds-aig-301").exists():
        subprocess.run(["git", "clone", "-q", REPO_URL, "/content/lds-aig-301"], check=True)
    os.chdir("/content/lds-aig-301/labs")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", "requirements-colab.txt"], check=True)
else:
    while not Path("_tools").exists() and Path.cwd() != Path.cwd().parent:
        os.chdir("..")  # solutions/ notebooks run from labs/
sys.path.insert(0, os.getcwd())

import numpy as np
import pandas as pd
import aig301 as U

pd.set_option("display.width", 160)
U.log_run("4.4")

# %% [markdown]
# **سياسة الذكاء الاصطناعي في هذا المختبر:** مرشد للرمز البرمجي. في المشروع الختامي يُسمح بالذكاء الاصطناعي كاملًا، بشرط أن تعيد أي تحليل وتشرحه مباشرة في المناقشة. هذا المختبر تمرين على ذلك.
#
# ## 1 · اختبار الفئات بالمعلَّمات الأصلية
#
# في المناقشة يطلب المقيّم أن تعيد تشغيل اختبار بمعلَّمة يختارها: حد تحمل آخر، أو حد قبول آخر، أو مستوى ثقة آخر. الدالة أدناه تجمع اختبار المختبر 1.4 في استدعاء واحد، وتسجّل كل تشغيل بمعلَّماته في `out/run_log.jsonl`.

# %%
import json

credit = U.load_credit()


def subgroup_test(df, tolerance=0.05, cutoff=0.75, level=0.95, attrs=("gender", "age_band", "nationality", "region"), n_boot=None, seed=U.SEED):
    """Wrongful decline gap per group against the rest, with a percentile bootstrap interval at `level`."""
    U.log_run("4.4", tolerance=tolerance, cutoff=cutoff, level=level)
    n_boot = n_boot or U.pick(2000, 400)
    d = df.assign(approved=(df.score >= cutoff).astype(int))
    good = d[d.repaid == 1].assign(wd=lambda x: 1 - x.approved)
    q = (1 - level) / 2 * 100
    rows = []
    for attr in attrs:
        for i, (g, part) in enumerate(sorted(good.groupby(attr), key=lambda kv: str(kv[0]))):
            a = part.wd.to_numpy(float)
            b = good.loc[good[attr] != g, "wd"].to_numpy(float)
            rng = np.random.default_rng(seed + i)
            diffs = a[rng.integers(0, len(a), (n_boot, len(a)))].mean(1) - b[rng.integers(0, len(b), (n_boot, len(b)))].mean(1)
            lo, hi = np.percentile(diffs, [q, 100 - q])
            rows.append(dict(attribute=attr, group=g, n=len(a), gap=a.mean() - b.mean(), low=lo, high=hi,
                             state=U.tolerance_state(lo, hi, tolerance)))
    return pd.DataFrame(rows)


base = subgroup_test(credit)
print(U.show(base, pct=("gap", "low", "high")).assign(state=base.state.map(U.STATE_AR)).to_string(index=False))

# %% [markdown]
# ## 2 · ثلاث معلَّمات بديلة
#
# أعد التشغيل ثلاث مرات، مرة لكل معلَّمة، وقارن الحالات بالتشغيل الأصلي:
#
# 1. حد تحمل 3 نقاط بدل 5.
# 2. حد قبول آلي 0.70 بدل 0.75.
# 3. مستوى ثقة 90% بدل 95%.
#
# ✱ **إضافي** · قبل تشغيل البديل الثاني اكتب توقعك: هل تتسع الفجوات أم تضيق؟

# %%
runs = {"tolerance_0.03": subgroup_test(credit, tolerance=0.03),
        "cutoff_0.70": subgroup_test(credit, cutoff=0.70),
        "level_0.90": subgroup_test(credit, level=0.90)}
compare = base[["attribute", "group", "state"]].rename(columns={"state": "base"})
for name, r in runs.items():
    compare[name] = r.state.to_numpy()
    compare[name + "_gap"] = (r.gap * 100).round(1).to_numpy()
compare["base_gap"] = (base.gap * 100).round(1)
print(compare.to_string(index=False))
changed = {name: compare.loc[compare.base != compare[name], "group"].tolist() for name in runs}
print("\nالفئات التي تغيرت حالتها:", changed)
assert "الشمالية" in changed["tolerance_0.03"] and changed["cutoff_0.70"] == ["الوسطى"] == changed["level_0.90"]

# %% [markdown]
# ## 3 · اشرح التغير
#
# ✏️ **تمرين** · اكتب لكل معلَّمة جملتين: ماذا تغير، ولماذا. هذا ما تقوله في المناقشة.

# %%
def explanations():
    # BEGIN SOLUTION
    return {
        "tolerance_0.03": "خفض الحد إلى 3 نقاط لا يغير الفجوات ولا الفترات، بل الخط الذي تُقارن به. فالمنطقة الشمالية، وفترتها تصل إلى نحو 3.4 نقطة لأن عددها صغير، تنتقل من «ضمن الحد» إلى «غير حاسم».",
        "cutoff_0.70": "خفض حد القبول يقبل آليًا عددًا أكبر، فينخفض الرفض الخاطئ وتضيق الفجوات بالنقاط. فجوة المنطقة الوسطى تنزل من 2.6 إلى 2.0 وتصبح فترتها كلها دون 5 نقاط، لكن القرار للمالك لأن الحد الأدنى يقبل أيضًا من لا يسددون.",
        "level_0.90": "مستوى ثقة 90% يضيّق الفترة حول الفجوة نفسها، فتصبح المنطقة الوسطى «ضمن الحد». لكنه يرفع احتمال الحكم الخاطئ، فلا يُغيَّر إلا بقاعدة معلنة قبل رؤية النتائج.",
    }
    # END SOLUTION

# %%
try:
    ex = explanations()
except NotImplementedError:
    ex = {}
    print("⚠️ اكتب شرحك: هذا ما يُقيَّم في المناقشة، ولا يوجد له مرجع في الدفتر")
for k, v in ex.items():
    print(f"- {k}: {v}")
    assert len(v.split()) >= 15

# %% [markdown]
# ## 4 · اختر نظام المشروع الختامي واكتب خطة اختباراته
#
# المشروع الختامي يعمل على **الإصدار 2** من البيانات ووثائق المورّد في `capstone/`، وفيها عيوب غير عيوب الإصدار 1. ليس للإصدار 2 حل منشور. اقرأ `capstone/README.md`.
#
# ✏️ **تمرين** · املأ `capstone_plan()`: النظام، والاختبارات التي ستجريها مع الدفتر الذي ستبني عليه كل اختبار، ووثائق المورّد التي ستدققها، وأول ثلاث معلَّمات تتوقع أن يطلبها المقيّم.

# %%
def capstone_plan():
    # BEGIN SOLUTION
    return dict(
        system="credit",
        tests=[("مقاييس الفئات بفتراتها على applications.csv للإصدار 2", "1.4"),
               ("الشرائح المتقاطعة واختبار المتغيرات الوكيلة", "2.1"),
               ("فجوة الأداء عن تقرير المورّد للإصدار 2", "1.2"),
               ("فحوصات المراقبة على الدفعة اللاحقة في مهمة المتابعة", "4.2")],
        supplier_documents=["capstone/supplier/miqdar_report_r2.md"],
        expected_parameters=["حد التحمل", "حد القبول الآلي", "سمة إضافية في التقاطع"],
    )
    # END SOLUTION

# %%
try:
    plan = capstone_plan()
    print(json.dumps(plan, ensure_ascii=False, indent=1))
    assert plan["system"] in ("credit", "hiring", "assistant") and len(plan["tests"]) >= 3
    U.save_out("4_4_capstone_plan.json", plan)
except NotImplementedError:
    print("⚠️ اكتب خطتك: لا توجد خطة مرجعية للمشروع الختامي")

# %% [markdown]
# ## 5 · تحقق من سجل التشغيل
#
# السجل يُفحص في التقييم: كل تشغيل بوقته ومعلَّماته.

# %%
log = [json.loads(l) for l in (U.OUT / "run_log.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
mine = [r for r in log if r["lab"] == "4.4"]
print(f"تشغيلات المختبر 4.4 في السجل: {len(mine)}")
for r in mine[-4:]:
    print(r)
assert len(mine) >= 4

# %% [markdown]
# ## أسئلة تحقق
#
# 1. المقيّم يطلب حد تحمل 3 نقاط، وتتغير حالة فئة إلى «تجاوز مؤكد». هل تغير توصيتك في المناقشة؟
#    <details><summary>الإجابة</summary>تقول ما تغير ولماذا، وتذكّر بأن الحد قاعدة معلنة قبل الاختبار؛ التوصية تتبع القاعدة المعتمدة، والحد البديل يُعرض حساسيةً.</details>
# 2. لماذا يعيد المشارك التشغيل بنفسه في المناقشة؟
#    <details><summary>الإجابة</summary>لأن المشروع يسمح بالذكاء الاصطناعي كاملًا؛ إعادة التشغيل وشرحها مباشرة تثبت أن التحليل تحليله.</details>
# 3. لماذا ليس للإصدار 2 حل منشور؟
#    <details><summary>الإجابة</summary>لأن حلول مختبرات الإصدار 1 منشورة؛ الإصدار 2 بعيوبه المختلفة هو ما يقيس قدرة المشارك.</details>
#
# **ما تحمله إلى ما بعد:** `out/4_4_capstone_plan.json` وسجل التشغيل.
