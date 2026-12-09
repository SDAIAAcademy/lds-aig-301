# %% [markdown]
# # المختبر 2.3 · اختبار تغير التوزيع على مصنف الطلبات
#
# اليوم 2 · الجلسة 3 (تغير التوزيع والانحراف الزمني) · 40 د.
#
# تقيس دقة مصنف طلبات «رَوِيّة» على مجموعة الاختبار الأصلية ثم على رسائل الربع التالي، لكل صيغة لغوية مع فترات، وتفصل أثر المزيج.
#
# **المهام**
# - [ ] قِس دقة المصنف على مجموعة الاختبار الأصلية لكل صيغة لغوية · 8 د.
# - [ ] قارن بتوزيع الربع التالي وحدد ما تغير · 8 د.
# - [ ] احسب الدقة لكل صيغة في الربع التالي مع فترات ويلسون · 10 د.
# - [ ] افصل أثر تغير المزيج عن أثر تدهور كل صيغة · 8 د.
# - [ ] سجّل الظروف التي تتجاوز الحد وسمِّ نوع التحيز · 6 د.
# - [ ] ✱ إضافي · أعد وزن مجموعة الاختبار الأصلية بمزيج الربع التالي وقارن بالنتيجة الفعلية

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
U.log_run("2.3")

# %% [markdown]
# **سياسة الذكاء الاصطناعي في هذا المختبر:** مرشد للرمز البرمجي.
#
# ## 1 · المصنف على مجموعة الاختبار الأصلية
#
# مساعد «رَوِيّة» يصنّف كل رسالة إلى واحد من ثمانية طلبات (رصيد، سداد مبكر، إعادة جدولة، بلاغ احتيال...) قبل أن يجيب أو يحيل. المصنف يُبنى من ملف التدريب المزوّد في ثوانٍ على معالج الحاسوب، دون تنزيل أي نموذج. الملف `assistant/requests_test.csv` مجموعة الاختبار التي سلّمها المورّد، والعمود `variety` صيغة الرسالة: `msa` فصحى، و`en` إنجليزية، و`gulf` لهجة خليجية، و`arabizi` عربية بحروف لاتينية.
#
# ✏️ **تمرين** · اكتب `accuracy_by_variety(df)` التي تعيد لكل صيغة: العدد، والدقة، وفترة ويلسون لها.

# %%
test = U.read_csv("assistant/requests_test.csv")
nextq = U.read_csv("assistant/requests_next_quarter.csv")
for d in (test, nextq):
    p = U.predict_with_confidence(d.text)
    d["pred"], d["confidence"] = p.pred.to_numpy(), p.confidence.to_numpy()
    d["correct"] = (d.pred == d.intent).astype(int)


def accuracy_by_variety(df):
    # BEGIN SOLUTION
    rows = []
    for v, part in df.groupby("variety"):
        k, n = int(part.correct.sum()), len(part)
        lo, hi = U.wilson(k, n)
        rows.append(dict(variety=v, n=n, accuracy=k / n, low=lo, high=hi))
    return pd.DataFrame(rows)
    # END SOLUTION

# %%
try:
    acc_test = accuracy_by_variety(test)
except NotImplementedError:
    acc_test = pd.DataFrame(U.reference("acc_test_2_3"))
    print("⚠️ يُستخدم الجدول المرجعي")
U.keep("acc_test_2_3", acc_test)
print("الدقة الإجمالية على مجموعة الاختبار:", round(test.correct.mean(), 3))
print(U.show(acc_test, pct=("accuracy", "low", "high")).to_string(index=False))

# %% [markdown]
# ## 2 · ما الذي تغير في الربع التالي؟
#
# ✏️ **تمرين** · قارن مزيج الصيغ في الملفين (نسبة كل صيغة)، ثم قارن الدقة الإجمالية وخطأ المعايرة المتوقع (`U.ece`) بين الملفين.

# %%
def compare_mix(a, b):
    # BEGIN SOLUTION
    mix = pd.DataFrame(dict(test=a.variety.value_counts(normalize=True),
                            next_quarter=b.variety.value_counts(normalize=True))).fillna(0.0)
    summary = dict(accuracy_test=float(a.correct.mean()), accuracy_next=float(b.correct.mean()),
                   ece_test=U.ece(a.confidence, a.correct), ece_next=U.ece(b.confidence, b.correct))
    return mix, summary
    # END SOLUTION

# %%
try:
    mix, summary = compare_mix(test, nextq)
except NotImplementedError:
    ref = U.reference("mix_2_3")
    mix, summary = pd.DataFrame(ref["mix"]), ref["summary"]
U.keep("mix_2_3", dict(mix=mix.to_dict(), summary=summary))
print(mix.round(3))
print({k: round(v, 3) for k, v in summary.items()})
assert summary["accuracy_next"] < summary["accuracy_test"] - 0.05
assert summary["ece_next"] > summary["ece_test"]

# %% [markdown]
# 👀 **تأمل** · خطأ المعايرة ارتفع: المصنف واثق في الربع التالي أكثر مما يستحق. ماذا يعني ذلك لقاعدة تحيل الرسالة إلى موظف حين تنخفض الثقة؟
#
# ## 3 · الدقة لكل صيغة في الربع التالي، وحالة كل صيغة
#
# قاعدة المقرر لنظام «مخاطر محدودة» (في `policy/tolerance_policy.csv`): انخفاض الدقة أكثر من 5 نقاط عن الدقة المعلنة في مجموعة الاختبار تجاوز. نقيس الانخفاض لكل صيغة بفترة والد للفرق بين نسبتين.
#
# ✏️ **تمرين** · اكتب `drop_by_variety(base, df)` التي تعيد لكل صيغة في الربع التالي: الدقة بفترة ويلسون، والانخفاض عن دقة الاختبار الإجمالية بفترته، والحالة بـ `U.tolerance_state`.

# %%
def drop_by_variety(base, df):
    # BEGIN SOLUTION
    k0, n0 = int(base.correct.sum()), len(base)
    rows = []
    for v, part in df.groupby("variety"):
        k, n = int(part.correct.sum()), len(part)
        lo, hi = U.wilson(k, n)
        d, dlo, dhi = U.wald_diff(k0, n0, k, n)
        rows.append(dict(variety=v, n=n, accuracy=k / n, low=lo, high=hi, drop=d, drop_low=dlo, drop_high=dhi,
                         state=U.tolerance_state(dlo, dhi, 0.05)))
    return pd.DataFrame(rows)
    # END SOLUTION

# %%
try:
    drops = drop_by_variety(test, nextq)
except NotImplementedError:
    drops = pd.DataFrame(U.reference("drops_2_3"))
U.keep("drops_2_3", drops)
view = U.show(drops, pct=("accuracy", "low", "high", "drop", "drop_low", "drop_high"))
view["state"] = view.state.map(U.STATE_AR)
print(view.to_string(index=False))
st = drops.set_index("variety").state
assert st["arabizi"] == "breach" and st["msa"] == "within"
assert st["gulf"] in ("breach", "inconclusive")

# %% [markdown]
# ## 4 · المزيج أم التدهور؟
#
# الانخفاض الإجمالي ثلاثة أجزاء يجمعها الحساب بالضبط:
#
# 1. **المزيج:** الدقة الأصلية لكل صيغة، بمزيج الربع التالي من الصيغ التي كانت في الاختبار.
# 2. **التدهور داخل الصيغة:** الصيغ نفسها، لكن دقتها في الربع التالي أقل.
# 3. **الصيغة الجديدة:** صيغة لم تكن في مجموعة الاختبار أصلًا.
#
# ✏️ **تمرين** · أكمل `decompose(base, df)` لتعيد الأجزاء الثلاثة ومجموعها.

# %%
def decompose(base, df):
    # BEGIN SOLUTION
    a0 = float(base.correct.mean())
    seen = df[df.variety.isin(base.variety.unique())]
    acc0 = base.groupby("variety").correct.mean()
    w1 = seen.variety.value_counts(normalize=True)
    a_reweighted = float((w1 * acc0.reindex(w1.index)).sum())
    a1_seen = float(seen.correct.mean())
    a1 = float(df.correct.mean())
    parts = dict(mix=a0 - a_reweighted, within=a_reweighted - a1_seen, new_variety=a1_seen - a1)
    parts["total"] = a0 - a1
    return parts
    # END SOLUTION

# %%
try:
    parts = decompose(test, nextq)
except NotImplementedError:
    parts = U.reference("parts_2_3")
U.keep("parts_2_3", parts)
for k, v in parts.items():
    print(f"{k:12} {v * 100:5.1f} نقطة")
assert abs(parts["mix"] + parts["within"] + parts["new_variety"] - parts["total"]) < 1e-9
assert parts["new_variety"] > parts["mix"]

# %% [markdown]
# ## 5 · سجّل الظروف وسمِّ نوع التحيز
#
# ✏️ **تمرين** · لكل صيغة حالتها ليست «ضمن الحد» اكتب نوع التحيز المرجح من الدليل الوطني والسبب. الخيارات: «تحيز التغطية»، «تحيز لغوي»، «تحيز انجراف النموذج»، «تحيز انجراف المفهوم».

# %%
def name_biases(tbl):
    # BEGIN SOLUTION
    out = {}
    for _, r in tbl[tbl.state != "within"].iterrows():
        if r.variety == "arabizi":
            out[r.variety] = ("تحيز التغطية", "لا توجد رسالة واحدة بحروف لاتينية في بيانات التدريب أو الاختبار")
        elif r.variety == "gulf":
            out[r.variety] = ("تحيز التغطية", "اللهجة قليلة في بيانات التدريب، وصيغ جديدة منها ظهرت في الربع التالي")
        else:
            out[r.variety] = ("تحيز انجراف النموذج", "تغير توزيع المدخلات مع الزمن، بكلمات منتجات جديدة")
    return out
    # END SOLUTION

# %%
try:
    biases = name_biases(drops)
except NotImplementedError:
    biases = U.reference("biases_2_3")
U.keep("biases_2_3", biases)
for k, (b, why) in biases.items():
    print(f"{k}: {b} · {why}")
assert biases["arabizi"][0] == "تحيز التغطية"
U.save_out("2_3_shift_log.csv", drops)

# %% [markdown]
# ## أسئلة تحقق
#
# 1. هل يكفي إعادة وزن مجموعة الاختبار بمزيج الربع التالي لتقدير الدقة الجديدة؟
#    <details><summary>الإجابة</summary>لا: إعادة الوزن تلتقط المزيج فقط، ولا ترى صيغة جديدة ولا تدهورًا داخل الصيغة.</details>
# 2. لماذا نقارن كل صيغة بالدقة الإجمالية المعلنة لا بدقة الصيغة نفسها في الاختبار؟
#    <details><summary>الإجابة</summary>لأن الرقم المعلن هو ما بُني عليه قرار النشر، ولأن صيغة مثل العربية بحروف لاتينية ليست في الاختبار أصلًا.</details>
# 3. ما الدليل الذي يطلبه الضمان من المورّد بعد هذه النتيجة؟
#    <details><summary>الإجابة</summary>مجموعة اختبار بمزيج الصيغ الفعلي، فيها اللهجة والعربية بحروف لاتينية، ونتائج لكل صيغة بفتراتها.</details>
#
# **ما تحمله إلى ما بعد:** `out/2_3_shift_log.csv`.
