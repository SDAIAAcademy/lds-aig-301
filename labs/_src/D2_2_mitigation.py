# %% [markdown]
# # المختبر 2.2 · معياران وتخفيف واحد في فرز المتقدمين
#
# اليوم 2 · الجلسة 2 (خيارات التخفيف وآثارها الجانبية) · 35 د.
#
# تقارن التكافؤ الديموغرافي وتساوي الاحتمالات في أداة فرز المتقدمين، ثم تختبر تخفيفًا بعتبات لكل فئة وتقيس آثاره الجانبية.
#
# **المهام**
# - [ ] احسب التكافؤ الديموغرافي وتساوي الاحتمالات لأداة الفرز · 8 د.
# - [ ] افحص المعايرة داخل كل فئة · 5 د.
# - [ ] طبّق عتبات لكل فئة بأداة ThresholdOptimizer · 8 د.
# - [ ] قِس الآثار الجانبية: الدقة والمعايرة والأفراد الذين تغير قرارهم · 9 د.
# - [ ] اكتب توصيتك بالتخفيف وسمِّ نوع التحيز · 5 د.
# - [ ] ✱ إضافي · جرّب إزالة أثر فجوة المسار المهني بدل العتبات وقارن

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
U.log_run("2.2")

# %% [markdown]
# **سياسة الذكاء الاصطناعي في هذا المختبر:** مرشد للرمز البرمجي. التوصية في الخطوة 5 من صياغتك.
#
# ## 1 · معياران على أداة فرز المتقدمين
#
# أداة <span dir="ltr">Minqat Screen</span> (مورّد افتراضي) تعطي كل متقدم درجة، ومن بلغت درجته 0.45 دخل القائمة المختصرة. الملف `hiring/screener_test.csv` فيه 4,000 متقدم سابق، والعمود `qualified` يساوي 1 لمن ثبتت أهليته بعد المقابلات، و`shortlisted` قرار الأداة. السمات في ملف منفصل.
#
# ✏️ **تمرين** · اكتب `two_criteria(df)` التي تعيد فرق معدل الاختيار بين الجنسين (التكافؤ الديموغرافي)، وفرق معدل الإيجابيات الصحيحة وفرق معدل الإيجابيات الكاذبة (تساوي الاحتمالات). تحقق بدوال <span dir="ltr">fairlearn.metrics</span>.

# %%
from fairlearn.metrics import demographic_parity_difference, equalized_odds_difference

hiring = U.load_hiring()


def two_criteria(df):
    # BEGIN SOLUTION
    r = U.group_rates(df.qualified, df.shortlisted, df.gender).set_index("group")
    return dict(selection_gap=float(r.selection_rate.max() - r.selection_rate.min()),
                tpr_gap=float(r.tpr.max() - r.tpr.min()),
                fpr_gap=float(r.fpr.max() - r.fpr.min()))
    # END SOLUTION

# %%
try:
    crit = two_criteria(hiring)
except NotImplementedError:
    crit = U.reference("crit_2_2")
    print("⚠️ تُستخدم النتائج المرجعية")
U.keep("crit_2_2", crit)
print(U.group_rates(hiring.qualified, hiring.shortlisted, hiring.gender).round(3).to_string(index=False))
dp = demographic_parity_difference(hiring.qualified, hiring.shortlisted, sensitive_features=hiring.gender)
eo = equalized_odds_difference(hiring.qualified, hiring.shortlisted, sensitive_features=hiring.gender)
print(f"\nفرق الاختيار {crit['selection_gap']:.3f} (fairlearn {dp:.3f}) · أكبر فرقي الخطأ {max(crit['tpr_gap'], crit['fpr_gap']):.3f} (fairlearn {eo:.3f})")
assert abs(dp - crit["selection_gap"]) < 1e-9 and abs(eo - max(crit["tpr_gap"], crit["fpr_gap"])) < 1e-9
assert crit["tpr_gap"] > 0.10

# %% [markdown]
# ## 2 · المعايرة داخل كل فئة
#
# ✏️ **تمرين** · احسب بـ `U.calibration_by_group` متوسط الدرجة ونسبة المؤهلين فعلًا في كل شريحة درجات لكل جنس، ثم احسب `calibration_gap` لكل جنس: متوسط (النسبة الفعلية − متوسط الدرجة) موزونًا بالعدد.

# %%
def calibration_gaps(df):
    # BEGIN SOLUTION
    cal = U.calibration_by_group(df.qualified, df.score, df.gender)
    cal["diff"] = cal.observed - cal.mean_score
    return {g: float(np.average(p["diff"], weights=p.n)) for g, p in cal.groupby("g")}, cal
    # END SOLUTION

# %%
try:
    cal_gap, cal = calibration_gaps(hiring)
except NotImplementedError:
    cal_gap = U.reference("calgap_2_2")
    cal = U.calibration_by_group(hiring.qualified, hiring.score, hiring.gender)
U.keep("calgap_2_2", cal_gap)
print(cal.round(3).to_string(index=False))
print("\nالنسبة الفعلية ناقص الدرجة، لكل جنس:", {k: round(v, 3) for k, v in cal_gap.items()})
assert cal_gap["أنثى"] > cal_gap["ذكر"] + 0.03

# %% [markdown]
# 👀 **تأمل** · المؤهلات من النساء أكثر مما تقول درجاتهن: الدرجة تقلل من شأنهن. من أين يأتي ذلك؟ انظر في عمود `career_gap_months`.
#
# ## 3 · تخفيف بعتبات لكل فئة
#
# `ThresholdOptimizer` من Fairlearn يختار عتبة لكل فئة تحقق قيدًا. القرار انتقائي لفرصة، فالضرر الأشد على المؤهل الذي لا يُختار، والقيد هنا تساوي معدل الإيجابيات الصحيحة.
#
# الأداة صندوق أسود: لا نملك النموذج، فنلفّ الدرجة المعطاة في مقدّر صغير.
#
# ✏️ **تمرين** · أكمل `mitigate(df)` لتعيد قرارات جديدة بعد التخفيف.

# %%
from fairlearn.postprocessing import ThresholdOptimizer
from sklearn.base import BaseEstimator


class GivenScore(BaseEstimator):
    """Wraps the supplier's score so Fairlearn can use it as a fitted estimator."""
    def __init__(self):
        self.fitted_ = True  # nothing to learn: the score comes from the supplier

    def fit(self, X, y):
        return self

    def predict(self, X):
        return np.asarray(X["score"], dtype=float)


def mitigate(df):
    # BEGIN SOLUTION
    opt = ThresholdOptimizer(estimator=GivenScore(), constraints="true_positive_rate_parity",
                             objective="balanced_accuracy_score", prefit=True, predict_method="predict")
    opt.fit(df[["score"]], df.qualified, sensitive_features=df.gender)
    return np.asarray(opt.predict(df[["score"]], sensitive_features=df.gender, random_state=U.SEED))
    # END SOLUTION

# %%
try:
    new_decision = mitigate(hiring)
except NotImplementedError:
    new_decision = np.asarray(U.reference("mitigated_2_2"))
    print("⚠️ تُستخدم القرارات المرجعية")
U.keep("mitigated_2_2", [int(x) for x in new_decision])
after = U.group_rates(hiring.qualified, new_decision, hiring.gender)
print(after.round(3).to_string(index=False))
assert float(after.tpr.max() - after.tpr.min()) < crit["tpr_gap"] / 2

# %% [markdown]
# ## 4 · الآثار الجانبية
#
# ✏️ **تمرين** · اكتب `side_effects(df, new)` التي تعيد: الدقة قبل التخفيف وبعده، وعدد من تغير قرارهم لكل جنس واتجاهه (دخل القائمة أو خرج منها)، وفرق معدل الإيجابيات الكاذبة بعد التخفيف.

# %%
def side_effects(df, new):
    # BEGIN SOLUTION
    old = df.shortlisted.to_numpy()
    flips = pd.DataFrame(dict(gender=df.gender, into=(old == 0) & (new == 1), out=(old == 1) & (new == 0)))
    flipped = flips.groupby("gender")[["into", "out"]].sum().astype(int).reset_index()
    r = U.group_rates(df.qualified, new, df.gender)
    return dict(accuracy_before=float((old == df.qualified).mean()), accuracy_after=float((new == df.qualified).mean()),
                fpr_gap_after=float(r.fpr.max() - r.fpr.min()), flipped=flipped.to_dict("records"))
    # END SOLUTION

# %%
try:
    effects = side_effects(hiring, new_decision)
except NotImplementedError:
    effects = U.reference("effects_2_2")
U.keep("effects_2_2", effects)
print(f"الدقة قبل {effects['accuracy_before']:.3f} وبعد {effects['accuracy_after']:.3f}")
print(f"فرق معدل الإيجابيات الكاذبة بعد التخفيف {effects['fpr_gap_after']:.3f}")
print(pd.DataFrame(effects["flipped"]).to_string(index=False))
assert sum(f["into"] + f["out"] for f in effects["flipped"]) > 100

# %% [markdown]
# 👀 **تأمل** · بعد التخفيف تعني الدرجة نفسها قرارًا مختلفًا حسب الجنس. هذا ثمن معروف لعتبات الفئات، ويحتاج إلى سند نظامي وقرار من اللجنة، لا من المحلل.
#
# ## 5 · توصيتك وتسمية التحيز
#
# ✏️ **تمرين** · اكتب توصية من ثلاث جمل: هل توصي بالعتبات لكل فئة، أم بعلاج السبب، أم بالاثنين مؤقتًا؟ ثم سمِّ نوع التحيز المرجح وسببه.

# %%
def recommendation():
    # BEGIN SOLUTION
    return dict(
        text=("لا أوصي بعتبات لكل فئة حلًا دائمًا، لأنها تجعل الدرجة نفسها تعني قرارين وتغيّر قرار مئات الأفراد. "
              "أوصي بأن يطلب المالك من المورّد مراجعة أثر فجوة المسار المهني على الدرجة، ثم يُقاس الأثر من جديد بفتراته. "
              "وإلى أن يحدث ذلك تُراجع ملفات المتقدمين ذوي الفجوة المهنية يدويًا قبل استبعادهم، وتعتمد اللجنة القرار."),
        bias=("تحيز تاريخي", "فجوة المسار المهني أكثر بين النساء لأسباب سابقة لا صلة لها بالأهلية، والأداة تعاقب عليها"))
    # END SOLUTION

# %%
try:
    rec = recommendation()
except NotImplementedError:
    rec = U.reference("rec_2_2")
    print("⚠️ تُعرض توصية مرجعية؛ اكتب توصيتك أنت")
U.keep("rec_2_2", rec)
print(rec["text"])
print("نوع التحيز:", rec["bias"][0], "·", rec["bias"][1])
assert len(rec["text"].split()) >= 30 and rec["bias"][0] == "تحيز تاريخي"
gap_effect = hiring.groupby(hiring.career_gap_months > 0).score.mean().round(3)
print("\nمتوسط الدرجة بلا فجوة مهنية ومعها:", gap_effect.to_dict())
U.save_out("2_2_results.json", dict(criteria=crit, calibration=cal_gap, effects=effects, recommendation=rec))

# %% [markdown]
# ## أسئلة تحقق
#
# 1. لماذا اخترنا قيد تساوي معدل الإيجابيات الصحيحة لا التكافؤ الديموغرافي؟
#    <details><summary>الإجابة</summary>القرار انتقائي لفرصة، والضرر الأشد على المؤهل الذي لا يُختار؛ ووسم «مؤهل» هنا من المقابلات، فلا سبب قويًا للشك فيه.</details>
# 2. الدقة تغيرت قليلًا بعد التخفيف. هل يكفي ذلك للقول إن التخفيف بلا ثمن؟
#    <details><summary>الإجابة</summary>لا. الثمن في من تغير قرارهم، وفي أن الدرجة لم تعد تعني الشيء نفسه للجنسين، وفي فرق الإيجابيات الكاذبة.</details>
# 3. من يقرر اعتماد عتبات لكل فئة؟
#    <details><summary>الإجابة</summary>لجنة مخاطر النماذج بعد رأي قانوني، بناء على دليل الضمان؛ لا المحلل ولا المالك وحده.</details>
#
# **ما تحمله إلى ما بعد:** `out/2_2_results.json`.
