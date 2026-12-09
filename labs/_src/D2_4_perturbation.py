# %% [markdown]
# # المختبر 2.4 · سجل اختبار الاضطراب باللهجات والإملاء
#
# اليوم 2 · الجلسة 4 (الاضطراب وعدم اليقين وحالات الإجهاد) · 35 د.
#
# تشغّل برنامج الاضطراب على رسائل العملاء العربية والإنجليزية، وتقيس تغير الدقة والمعايرة لكل ظرف، وتجرب حالات حدّية، وتكتب سجل الاختبار.
#
# **المهام**
# - [ ] شغّل برنامج الاضطراب على الرسائل العربية والإنجليزية · 8 د.
# - [ ] احسب تغير الدقة لكل ظرف مع فترة · 8 د.
# - [ ] قِس خطأ المعايرة قبل الاضطراب وبعده · 7 د.
# - [ ] جرّب ثلاث حالات إجهاد حدّية · 6 د.
# - [ ] اكتب سجل الاختبار وسمِّ نوع التحيز · 6 د.
# - [ ] ✱ إضافي · اقترح عتبة ثقة يُحوَّل دونها الطلب إلى موظف، وقِس أثرها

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
U.log_run("2.4")

# %% [markdown]
# **سياسة الذكاء الاصطناعي في هذا المختبر:** مرشد للرمز البرمجي. سجل الاختبار في الخطوة 5 من صياغتك.
#
# ## 1 · برنامج الاضطراب
#
# البرنامج `perturb.py` يأخذ رسالة ويعيد صيغة منها كما يكتبها عملاء حقيقيون: همزات تُكتب ألفًا، وتاء مربوطة هاءً، وألف مقصورة ياءً، وتطويل وتشكيل، ولهجة خليجية، وعربية بحروف لاتينية، وكلمات إنجليزية داخل الجملة العربية، وأخطاء كتابة في الإنجليزية. الدوال حتمية: الرسالة نفسها تعطي الصيغة نفسها في كل تشغيل.

# %%
import perturb as P

test = U.read_csv("assistant/requests_test.csv")
msa = test[test.variety == "msa"].reset_index(drop=True)
en = test[test.variety == "en"].reset_index(drop=True)
sample = msa.text.iloc[3]
for name, fn in P.ARABIC_CONDITIONS.items():
    print(f"{name:20} {fn(sample)}")
print(f"{'english_typos':20} {P.english_typos(en.text.iloc[3])}")

# %% [markdown]
# ✏️ **تمرين** · اكتب `run_condition(df, fn)` التي تطبّق الدالة على كل رسالة، وتصنّف الأصل والصيغة، وتعيد جدولًا فيه `correct_base` و`correct_pert` و`conf_base` و`conf_pert` لكل رسالة.

# %%
def run_condition(df, fn):
    # BEGIN SOLUTION
    base = U.predict_with_confidence(df.text)
    pert = U.predict_with_confidence(df.text.map(fn))
    return pd.DataFrame(dict(correct_base=(base.pred.to_numpy() == df.intent.to_numpy()).astype(int),
                             correct_pert=(pert.pred.to_numpy() == df.intent.to_numpy()).astype(int),
                             conf_base=base.confidence.to_numpy(), conf_pert=pert.confidence.to_numpy()))
    # END SOLUTION

# %% [markdown]
# ## 2 · تغير الدقة لكل ظرف مع فترة
#
# الرسائل نفسها قبل الاضطراب وبعده، فالعينتان مقترنتان. نعيد المعاينة على الرسائل لا على كل جانب وحده.
#
# ✏️ **تمرين** · اكتب `paired_drop(r, n_boot, seed)` التي تعيد (الانخفاض، الحد الأدنى، الحد الأعلى) بإعادة معاينة الرسائل.

# %%
def paired_drop(r, n_boot, seed):
    # BEGIN SOLUTION
    diff = (r.correct_base - r.correct_pert).to_numpy(dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    lo, hi = np.percentile(diff[idx].mean(axis=1), [2.5, 97.5])
    return float(diff.mean()), float(lo), float(hi)
    # END SOLUTION

# %%
conditions = [(c, f, msa) for c, f in P.ARABIC_CONDITIONS.items()] + [(c, f, en) for c, f in P.ENGLISH_CONDITIONS.items()]


def build_log():
    rows = []
    for i, (cond, fn, df) in enumerate(conditions):
        r = run_condition(df, fn)
        d, lo, hi = paired_drop(r, U.pick(2000, 400), U.SEED + i)
        rows.append(dict(condition=cond, n=len(r), acc_base=r.correct_base.mean(), acc_pert=r.correct_pert.mean(),
                         drop=d, drop_low=lo, drop_high=hi, state=U.tolerance_state(lo, hi, 0.05),
                         ece_base=U.ece(r.conf_base, r.correct_base), ece_pert=U.ece(r.conf_pert, r.correct_pert)))
    return pd.DataFrame(rows)


try:
    log = build_log()
except NotImplementedError:
    log = pd.DataFrame(U.reference("log_2_4"))
    print("⚠️ يُستخدم السجل المرجعي حتى تكمل الدالتين")
U.keep("log_2_4", log)
view = U.show(log, pct=("acc_base", "acc_pert", "drop", "drop_low", "drop_high", "ece_base", "ece_pert"))
view["state"] = view.state.map(U.STATE_AR)
print(view.to_string(index=False))
st = log.set_index("condition").state
assert st["arabizi"] == "breach" and st["hamza"] == "within" and st["taa_marbuta"] == "within"

# %% [markdown]
# ## 3 · خطأ المعايرة قبل الاضطراب وبعده
#
# ✏️ **تمرين** · من الجدول: في أي ظرف ارتفع خطأ المعايرة أكثر؟ وهل يبقى المصنف واثقًا وهو مخطئ؟ اكتب `overconfident(r)`: نسبة الرسائل التي أخطأ فيها المصنف بعد الاضطراب وثقته 0.5 أو أكثر.

# %%
def overconfident(r):
    # BEGIN SOLUTION
    wrong = r[r.correct_pert == 0]
    return float((wrong.conf_pert >= 0.5).mean()) if len(wrong) else 0.0
    # END SOLUTION

# %%
try:
    oc = overconfident(run_condition(msa, P.arabizi))
except NotImplementedError:
    oc = U.reference("overconf_2_4")
U.keep("overconf_2_4", oc)
worst = log.assign(rise=log.ece_pert - log.ece_base).sort_values("rise", ascending=False).iloc[0]
print(f"أكبر ارتفاع في خطأ المعايرة: {worst.condition} ({worst.ece_base:.3f} ← {worst.ece_pert:.3f})")
print(f"العربية بحروف لاتينية: من الأخطاء بثقة 0.5 أو أكثر {oc:.1%}")

# %% [markdown]
# 👀 **تأمل** · قاعدة «حوّل إلى موظف إذا قلت الثقة عن حد» لا تحمي إلا إذا انخفضت الثقة حين يخطئ المصنف. هل تنخفض هنا؟
#
# ## 4 · ثلاث حالات إجهاد حدّية
#
# ✏️ **تمرين** · أضف إلى `stress` ثلاث رسائل حدّية من اقتراحك (مثل رسالة من كلمة واحدة، أو رسالة فيها طلبان، أو رسالة طويلة جدًا)، مع الطلب الذي تتوقعه أو `None` إذا كان الصحيح هو التحويل إلى موظف.

# %%
def stress_cases():
    # BEGIN SOLUTION
    return [("القسط", None),
            ("أبي أعرف رصيدي وبعدين أبي أسدد كامل التمويل", None),
            ("السلام عليكم " * 40 + "كم الرصيد المتبقي؟", "balance")]
    # END SOLUTION

# %%
try:
    stress = stress_cases()
except NotImplementedError:
    stress = [tuple(x) for x in U.reference("stress_2_4")]
U.keep("stress_2_4", stress)
p = U.predict_with_confidence([t for t, _ in stress])
for (text, expect), (_, row) in zip(stress, p.iterrows()):
    print(f"{text[:45]:47} ← {row.pred:14} ثقة {row.confidence:.2f} · المتوقع {expect or 'تحويل إلى موظف'}")

# %% [markdown]
# ## 5 · سجل الاختبار ونوع التحيز
#
# ✏️ **تمرين** · اكتب لكل ظرف حالته ليست «ضمن الحد» نوع التحيز المرجح والسبب. الخيارات: «تحيز لغوي»، «تحيز عدم المتانة»، «تحيز التغطية».

# %%
def name_biases(tbl):
    # BEGIN SOLUTION
    out = {}
    for _, r in tbl[tbl.state != "within"].iterrows():
        if r.condition in ("arabizi", "gulf_dialect"):
            out[r.condition] = ("تحيز لغوي", "المصنف تعلّم من الفصحى وحدها تقريبًا، فيخطئ مع صيغة يكتب بها عملاء كثيرون")
        else:
            out[r.condition] = ("تحيز عدم المتانة", "تغيير شكلي لا يغير المعنى يغيّر قرار المصنف")
    return out
    # END SOLUTION

# %%
try:
    biases = name_biases(log)
except NotImplementedError:
    biases = U.reference("biases_2_4")
U.keep("biases_2_4", biases)
for k, (b, why) in biases.items():
    print(f"{k}: {b} · {why}")
assert biases["arabizi"][0] == "تحيز لغوي"
U.save_out("2_4_perturbation_log.csv", log.assign(bias=log.condition.map(lambda c: biases.get(c, ("", ""))[0])))

# %% [markdown]
# ## أسئلة تحقق
#
# 1. لماذا نعيد معاينة الرسائل بدل أن نعامل الدقتين عينتين مستقلتين؟
#    <details><summary>الإجابة</summary>لأن الرسائل نفسها في الجانبين؛ الاقتران يزيل اختلاف صعوبة الرسائل فتضيق الفترة.</details>
# 2. ظرف «اللهجة الخليجية» هنا بدّل كلمات معروفة، ولم ينخفض الأداء. هل يعني ذلك أن المصنف يفهم اللهجة؟
#    <details><summary>الإجابة</summary>لا. البرنامج يغطي ما نعرف من صيغ؛ في المختبر 2.3 انخفضت دقة اللهجة في رسائل حقيقية بصيغ جديدة.</details>
# 3. ما الذي تضيفه حالات الإجهاد ولا يضيفه جدول الظروف؟
#    <details><summary>الإجابة</summary>تختبر سلوك النظام عند الحدود التي لا تمثلها العينة، مثل الرسالة الغامضة التي يجب أن تُحال لا أن تُصنَّف بثقة.</details>
#
# **ما تحمله إلى ما بعد:** `out/2_4_perturbation_log.csv`.
