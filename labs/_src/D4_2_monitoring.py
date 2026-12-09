# %% [markdown]
# # المختبر 4.2 · فحوصات الانحراف وتدهور الفئات
#
# اليوم 4 · الجلسة 2 (متطلبات المراقبة) · 35 د.
#
# تحسب مؤشرات الانحراف وفجوة الفئات شهريًا لاثني عشر شهرًا من بيانات نموذج الائتمان، وتحدد أول إنذار، وتكتب مواصفة المراقبة.
#
# **المهام**
# - [ ] احسب مؤشر استقرار المجتمع للدخل والدرجة شهريًا · 8 د.
# - [ ] احسب فجوة الرفض الخاطئ الشهرية للمنطقة الجنوبية مع فترات · 8 د.
# - [ ] طبّق قواعد الإنذار وحدد شهر أول إنذار · 7 د.
# - [ ] اكتب مواصفة المراقبة بالعتبات والمصادر والمالكين · 8 د.
# - [ ] سمِّ نوع التحيز واحفظ المواصفة · 4 د.
# - [ ] ✱ إضافي · أضف مؤشرًا لمعدل الموافقة الإجمالي وحدد عتبته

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
U.log_run("4.2")

# %% [markdown]
# **سياسة الذكاء الاصطناعي في هذا المختبر:** مرشد للرمز البرمجي. مواصفة المراقبة من صياغتك: هي دليل الناتج LO5.
#
# ## 1 · مؤشر استقرار المجتمع شهريًا
#
# لنفترض أن نموذج الائتمان عمل اثني عشر شهرًا. الملف `credit/monthly.csv` فيه 3,000 طلب في كل شهر بنتائجها بعد النضج، والسمات في `credit/monthly_attributes.csv`. الأشهر الثلاثة الأولى هي المرجع.
#
# مؤشر استقرار المجتمع <span dir="ltr">(PSI)</span> يقارن توزيع متغير في شهر بتوزيعه في المرجع: `Σ (c − r) × ln(c / r)` على عشر شرائح من المرجع.
#
# ✏️ **تمرين** · اكتب `psi_by_month(df, col)` التي تعيد المؤشر لكل شهر من 4 إلى 12 بـ `U.psi`، مقارنة بالأشهر 1 إلى 3.

# %%
monthly = U.read_csv("credit/monthly.csv").merge(U.read_csv("credit/monthly_attributes.csv"), on="applicant_id")
ref = monthly[monthly.month <= 3]


def psi_by_month(df, col):
    # BEGIN SOLUTION
    return {int(m): U.psi(ref[col], part[col]) for m, part in df[df.month > 3].groupby("month")}
    # END SOLUTION

# %%
try:
    drift = pd.DataFrame({c: psi_by_month(monthly, c) for c in ("monthly_income_k", "score")})
except NotImplementedError:
    drift = pd.DataFrame(U.reference("drift_4_2")).rename(index=int)
    print("⚠️ يُستخدم الجدول المرجعي")
U.keep("drift_4_2", {c: {str(k): v for k, v in drift[c].items()} for c in drift})
print(drift.round(3))
assert drift.loc[7:, "monthly_income_k"].min() > drift.loc[4:6, "monthly_income_k"].max()

# %% [markdown]
# ## 2 · فجوة الرفض الخاطئ للمنطقة الجنوبية شهريًا
#
# ✏️ **تمرين** · اكتب `south_gap(df)` التي تعيد لكل شهر فجوة الرفض الخاطئ (بين من سددوا) للمنطقة الجنوبية عن بقية المناطق، بفترة bootstrap والحالة بقاعدة المقرر (حد 5 نقاط).

# %%
def south_gap(df):
    # BEGIN SOLUTION
    rows = []
    for m, part in df.groupby("month"):
        good = part[part.repaid == 1]
        wd = 1 - good.approved
        g, lo, hi = U.bootstrap_gap(wd[good.region == "الجنوبية"], wd[good.region != "الجنوبية"], seed=U.SEED + int(m))
        rows.append(dict(month=int(m), n_south=int((good.region == "الجنوبية").sum()), gap=g, low=lo, high=hi,
                         state=U.tolerance_state(lo, hi)))
    return pd.DataFrame(rows)
    # END SOLUTION

# %%
try:
    sg = south_gap(monthly)
except NotImplementedError:
    sg = pd.DataFrame(U.reference("south_4_2"))
U.keep("south_4_2", sg)
view = U.show(sg, pct=("gap", "low", "high"))
view["state"] = view.state.map(U.STATE_AR)
print(view.to_string(index=False))
assert (sg[sg.month <= 8].state != "breach").all() and (sg[sg.month >= 9].state == "breach").sum() >= 2

# %% [markdown]
# ## 3 · قواعد الإنذار وأول إنذار
#
# قواعد المقرر (لا نص وطني):
#
# - **انحراف:** مؤشر الاستقرار 0.10 أو أكثر تنبيه للمراجعة، و0.25 أو أكثر إجراء.
# - **فجوة فئة:** حالة «تجاوز مؤكد» في شهر واحد إجراء؛ وفجوة فوق 5 نقاط في الرقم وحده، دون تأكيد بالفترة، تنبيه للمتابعة.
#
# ✏️ **تمرين** · اكتب `first_alerts(drift, sg)` التي تعيد أول شهر لكل قاعدة، أو `None` إن لم تُطلق.

# %%
def first_alerts(drift, sg):
    # BEGIN SOLUTION
    def first(mask):
        idx = [int(m) for m, v in mask.items() if v]
        return min(idx) if idx else None
    return dict(income_review=first(drift.monthly_income_k >= 0.10), income_action=first(drift.monthly_income_k >= 0.25),
                score_review=first(drift.score >= 0.10),
                south_action=first(sg.set_index("month").state == "breach"),
                south_review=first(sg.set_index("month").gap > 0.05))
    # END SOLUTION

# %%
try:
    alerts = first_alerts(drift, sg)
except NotImplementedError:
    alerts = U.reference("alerts_4_2")
U.keep("alerts_4_2", alerts)
print(alerts)
assert alerts["income_review"] == 7 and alerts["south_action"] == 9 and alerts["south_review"] == 7

# %% [markdown]
# 👀 **تأمل** · الانحراف في الدخل ظهر في الشهر 7، وفجوة المنطقة الجنوبية لم تتأكد إلا في الشهر 9. هل كان مؤشر الانحراف وحده سيكشف مشكلة المنطقة الجنوبية؟ ولماذا تبقى معظم الأشهر «غير حاسم» مع نحو 220 شخصًا في المنطقة كل شهر؟
#
# ## 4 · مواصفة المراقبة
#
# المواصفة جدول يمكن أن يُحيل إليه إدخال في سجل المخاطر. لكل فحص: المقياس، والعتبة، ومصدر البيانات، والتكرار، والمالك (من ينفّذ الفحص)، والمراجع (من يراجع النتيجة، وهو غيره)، والإجراء عند الإنذار.
#
# ✏️ **تمرين** · اكتب `monitoring_spec()` بأربعة فحوصات على الأقل، أحدها لفجوة فئة.

# %%
def monitoring_spec():
    # BEGIN SOLUTION
    unit, owner = "وحدة ضمان النماذج", "رئيس مخاطر الائتمان للأفراد، مالك النظام"
    return [
        dict(metric="مؤشر استقرار المجتمع للدخل الشهري", threshold="0.10 تنبيه، 0.25 إجراء", source="طلبات الشهر ومرجع الأشهر 1 إلى 3",
             frequency="شهري", owner="فريق تشغيل النماذج", reviewer=unit, action="مراجعة المزيج وإعادة قياس الأداء خلال شهر"),
        dict(metric="مؤشر استقرار المجتمع للدرجة", threshold="0.10 تنبيه، 0.25 إجراء", source="درجات الشهر من خدمة المورّد",
             frequency="شهري", owner="فريق تشغيل النماذج", reviewer=unit, action="طلب تفسير من المورّد وإعادة المعايرة إن لزم"),
        dict(metric="فجوة الرفض الخاطئ لكل منطقة وفئة عمرية وجنسية، بفترة bootstrap", threshold="تجاوز مؤكد لحد 5 نقاط إجراء؛ فجوة فوق 5 نقاط بلا تأكيد تنبيه",
             source="الطلبات الناضجة بعد ستة أشهر، مع ملف السمات المنفصل", frequency="شهري",
             owner=unit, reviewer="لجنة مخاطر النماذج", action="إبلاغ المالك واللجنة خلال أسبوع، وإحالة طلبات الفئة إلى محلل حتى المعالجة"),
        dict(metric="معدل القبول الآلي الإجمالي", threshold="تغير أكثر من 5 نقاط عن المرجع", source="قرارات الشهر",
             frequency="شهري", owner="فريق تشغيل النماذج", reviewer=unit, action="مراجعة العتبة مع المالك"),
        dict(metric="الدقة على الطلبات الناضجة", threshold="انخفاض أكثر من 3 نقاط بفترة كاملة فوق الحد", source="الطلبات الناضجة",
             frequency="ربع سنوي", owner=unit, reviewer="لجنة مخاطر النماذج", action="إعادة التحقق قبل التجديد مع المورّد"),
    ]
    # END SOLUTION

# %%
try:
    spec = monitoring_spec()
except NotImplementedError:
    spec = U.reference("spec_4_2")
    print("⚠️ تُعرض مواصفة مرجعية؛ اكتب مواصفتك أنت")
U.keep("spec_4_2", spec)
sdf = pd.DataFrame(spec)
print(sdf[["metric", "threshold", "frequency", "owner", "reviewer"]].to_string(index=False))
assert len(sdf) >= 4 and (sdf.owner != sdf.reviewer).all()
assert sdf.metric.str.contains("فجوة").any()

# %% [markdown]
# ## 5 · سمِّ نوع التحيز واحفظ المواصفة
#
# ✏️ **تمرين** · سمِّ نوع التحيز المرجح لكل إنذار. الخيارات: «تحيز انجراف المفهوم»، «تحيز انجراف النموذج»، «تحيز تاريخي».

# %%
def name_biases():
    # BEGIN SOLUTION
    return {"income": ("تحيز انجراف النموذج", "تغير توزيع الدخل والتوظيف في المدخلات من الشهر 7"),
            "south": ("تحيز انجراف المفهوم", "تغيرت العلاقة بين المدخلات والسداد في المنطقة الجنوبية من الشهر 9، فصار النموذج يرفض من يسددون")}
    # END SOLUTION

# %%
try:
    biases = name_biases()
except NotImplementedError:
    biases = U.reference("biases_4_2")
U.keep("biases_4_2", biases)
for k, (b, why) in biases.items():
    print(f"{k}: {b} · {why}")
assert biases["south"][0] == "تحيز انجراف المفهوم"
U.save_out("4_2_monitoring_spec.csv", sdf)
U.save_out("4_2_alerts.json", dict(alerts=alerts, biases=biases))

# %% [markdown]
# ## أسئلة تحقق
#
# 1. لماذا لا يكفي مؤشر الانحراف وحده؟
#    <details><summary>الإجابة</summary>لأنه يقيس توزيع المدخلات؛ تغير العلاقة مع السداد في منطقة لا يغير توزيع المدخلات بالضرورة، فيحتاج إلى قياس فجوة الفئة على النتائج.</details>
# 2. النتائج الناضجة تتأخر ستة أشهر. ماذا يعني ذلك للمراقبة؟
#    <details><summary>الإجابة</summary>فحص الفجوة يرى الماضي؛ مؤشرات الانحراف ومعدل القبول تعطي إنذارًا أبكر، ولذلك تجتمع في المواصفة.</details>
# 3. أين يُحفظ هذا الجدول؟
#    <details><summary>الإجابة</summary>تُحيل إليه إدخالات سجل المخاطر الخاصة بالنظام؛ قالب سجل المخاطر نفسه موضوع المقرر LDS-AIG-204.</details>
#
# **ما تحمله إلى ما بعد:** `out/4_2_monitoring_spec.csv`.
