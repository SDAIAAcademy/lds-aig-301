# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=2.0", "pandas>=2.2", "scipy>=1.14", "scikit-learn>=1.5", "fairlearn>=0.13"]
# ///

# %% [markdown]
# # المختبر 1.3 · ثلاثة أنظمة قرار ومعيار لكل منها
#
# اليوم 1 · الجلسة 3 (معايير الإنصاف الجماعية وعدم توافقها) · 40 د.
#
# تحسب المعايير الثلاثة لثلاثة أنظمة موصوفة تختلف في المعدلات الأساسية والأضرار، ثم تختار معيارًا لكل منها وتكتب حجته.
#
# **المهام**
# - [ ] احسب المعايير الثلاثة للأنظمة الموصوفة · 12 د.
# - [ ] بيّن عدديًا لماذا لا تتحقق المعايير الثلاثة معًا · 8 د.
# - [ ] اختر معيارًا لكل نظام حسب نوع القرار والضرر · 8 د.
# - [ ] اكتب حجة قصيرة لكل نظام بالقالب · 10 د.
# - [ ] راجع حججك بسلم التقدير · 2 د.
# - [ ] ✱ إضافي · غيّر المعدل الأساسي لإحدى الفئتين وراقب أي معيار ينكسر أولًا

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
U.log_run("1.3")

# %% [markdown]
# **سياسة الذكاء الاصطناعي في هذا المختبر:** مرشد للرمز البرمجي. الحجج المكتوبة في الخطوة 4 من صياغتك: هي دليل الناتج LO1.
#
# ## 1 · ثلاثة أنظمة قرار موصوفة
#
# في الملف `criteria/three_systems.csv` ثلاثة أنظمة افتراضية، في كل منها فئتان (أ وب) بمعدلين أساسيين مختلفين، والدرجات معايَرة داخل كل فئة:
#
# | النظام | القرار | من يتضرر من الخطأ |
# |---|---|---|
# | `fraud_alert` | تعليق حساب العميل حين يرفع الإنذار | الإيجابي الكاذب: عميل بريء يُعلَّق حسابه |
# | `leadership_nomination` | ترشيح موظف لبرنامج قيادي محدود المقاعد | السلبي الكاذب: موظف مؤهل لا يُرشَّح |
# | `hardship_outreach` | اتصال استباقي لعرض إعادة الجدولة | السلبي الكاذب: عميل متعثر لا يُتصل به |
#
# ✏️ **تمرين** · اكتب `criteria(df)` التي تعيد لكل نظام فرق معدل الاختيار (التكافؤ الديموغرافي)، وفرق معدل الإيجابيات الصحيحة، وفرق معدل الإيجابيات الكاذبة (تساوي الاحتمالات يطلب الاثنين)، وأكبر فرق معايرة بين الدرجة والنتيجة داخل الفئات.

# %%
d = U.read_csv("criteria/three_systems.csv")


def criteria(df):
    # BEGIN SOLUTION
    rows = []
    for system, part in df.groupby("system"):
        r = U.group_rates(part.outcome, part.decision, part.group).set_index("group")
        cal = U.calibration_by_group(part.outcome, part.score, part.group)
        cal = cal[cal.n >= 50]
        rows.append(dict(system=system,
                         base_rate_gap=float(r.base_rate.max() - r.base_rate.min()),
                         selection_gap=float(r.selection_rate.max() - r.selection_rate.min()),
                         tpr_gap=float(r.tpr.max() - r.tpr.min()),
                         fpr_gap=float(r.fpr.max() - r.fpr.min()),
                         calibration_gap=float((cal.mean_score - cal.observed).abs().max())))
    return pd.DataFrame(rows)
    # END SOLUTION

# %%
try:
    crit = criteria(d)
except NotImplementedError:
    crit = pd.DataFrame(U.reference("crit_1_3"))
    print("⚠️ تُستخدم النتائج المرجعية")
U.keep("crit_1_3", crit)
print(U.show(crit, pct=("base_rate_gap", "selection_gap", "tpr_gap", "fpr_gap", "calibration_gap")).to_string(index=False))
assert (crit.calibration_gap < 0.05).all()          # calibrated within groups
assert (crit.selection_gap > 0.03).all()            # but selection rates differ
assert (crit[["tpr_gap", "fpr_gap"]].max(axis=1) > 0.02).all()  # and error rates differ

# %% [markdown]
# ## 2 · لماذا لا تجتمع المعايير الثلاثة؟
#
# لكل فئة تربط هذه الهوية بين المعدل الأساسي `p` والقيمة التنبؤية الإيجابية `PPV` ومعدل الإيجابيات الصحيحة `TPR` ومعدل الإيجابيات الكاذبة `FPR`:
#
# `FPR = p / (1 - p) × (1 - PPV) / PPV × TPR`
#
# ✏️ **تمرين** · خذ نظام الإنذار. ثبّت `PPV` و`TPR` للفئتين عند قيم الفئة أ، واحسب `FPR` الذي يلزم الفئة ب بمعدلها الأساسي. إذا اختلف المعدلان الأساسيان فلا بد أن يختلف `FPR`، ولو تساوى كل شيء آخر.

# %%
fa = U.group_rates(*[d[d.system == "fraud_alert"][c] for c in ("outcome", "decision", "group")]).set_index("group")


def implied_fpr(p, ppv, tpr):
    # BEGIN SOLUTION
    return p / (1 - p) * (1 - ppv) / ppv * tpr
    # END SOLUTION

# %%
try:
    a, b = fa.loc["الفئة أ"], fa.loc["الفئة ب"]
    fpr_a = implied_fpr(a.base_rate, a.precision, a.tpr)
    fpr_b = implied_fpr(b.base_rate, a.precision, a.tpr)
except NotImplementedError:
    fpr_a, fpr_b = U.reference("implied_1_3")
U.keep("implied_1_3", [fpr_a, fpr_b])
print(f"FPR المطلوب للفئة أ: {fpr_a:.4f}، وللفئة ب بالقيم نفسها: {fpr_b:.4f}")
assert fpr_b > fpr_a * 1.5

# %% [markdown]
# ## 3 · اختر معيارًا لكل نظام، ثم 4 · اكتب حجته
#
# ✏️ **تمرين** · اختر لكل نظام معيارًا واحدًا من: «تساوي معدل الإيجابيات الكاذبة»، «تساوي معدل الإيجابيات الصحيحة»، «التكافؤ الديموغرافي»، «المعايرة داخل الفئات». ثم املأ القالب: نوع القرار، ومن يتضرر من أي خطأ، والمعيار، والسبب، وما تتنازل عنه. اكتب جملًا كاملة.

# %%
def arguments():
    # BEGIN SOLUTION
    return {
        "fraud_alert": dict(
            decision="قرار عقابي: تعليق حساب العميل حتى يثبت براءته.",
            harm="الضرر الأكبر يقع على العميل البريء الذي يُعلَّق حسابه، أي الإيجابي الكاذب.",
            criterion="تساوي معدل الإيجابيات الكاذبة",
            why="لا يصح أن يتحمل الأبرياء في فئة عبء التعليق أكثر من الأبرياء في الفئة الأخرى.",
            cost="مع اختلاف المعدل الأساسي لن تبقى الدرجات معايَرة بالعتبة نفسها، وسيختلف معدل الإنذار بين الفئتين."),
        "leadership_nomination": dict(
            decision="قرار انتقائي لفرصة محدودة: مقاعد برنامج قيادي.",
            harm="الضرر يقع على الموظف المؤهل الذي لا يُرشَّح، أي السلبي الكاذب.",
            criterion="تساوي معدل الإيجابيات الصحيحة",
            why="الموظف المؤهل في أي فئة يجب أن تكون فرصته في الترشيح متقاربة.",
            cost="ستختلف معدلات الترشيح الإجمالية بين الفئتين، وقد يرتفع معدل الإيجابيات الكاذبة في إحداهما."),
        "hardship_outreach": dict(
            decision="قرار مساعد: عرض إعادة الجدولة على عميل قد يتعثر، ولا ضرر كبير من اتصال زائد.",
            harm="الضرر يقع على العميل المتعثر الذي لا يُتصل به، أي السلبي الكاذب.",
            criterion="تساوي معدل الإيجابيات الصحيحة",
            why="الهدف ألا يفوت المساعدة من يحتاجها في أي فئة، والاتصال الزائد كلفته قليلة.",
            cost="سيزيد عدد الاتصالات بمن لا يحتاجها في الفئة ذات المعدل الأساسي الأدنى."),
    }
    # END SOLUTION

# %%
ALLOWED = {"fraud_alert": {"تساوي معدل الإيجابيات الكاذبة"},
           "leadership_nomination": {"تساوي معدل الإيجابيات الصحيحة", "التكافؤ الديموغرافي"},
           "hardship_outreach": {"تساوي معدل الإيجابيات الصحيحة"}}
try:
    args = arguments()
except NotImplementedError:
    args = U.reference("arguments_1_3")
    print("⚠️ تُعرض حجج مرجعية؛ اكتب حججك أنت فهي ما يُقيَّم")
U.keep("arguments_1_3", args)
RUBRIC = ["نوع القرار مسمّى", "الضرر مربوط بنوع الخطأ", "المعيار يناسب الضرر", "الثمن مذكور بصدق"]
for s, a in args.items():
    words = sum(len(str(v).split()) for v in a.values())
    ok = a["criterion"] in ALLOWED[s]
    print(f"\n{s}: {a['criterion']} {'✓' if ok else '✗ راجع الضرر'} · {words} كلمة")
    for k in ("decision", "harm", "why", "cost"):
        print("  -", a[k])
    assert all(len(str(a[k]).split()) >= 5 for k in ("decision", "harm", "why", "cost"))
print("\nسلم التقدير:", " · ".join(RUBRIC))
U.save_out("1_3_arguments.json", args)

# %% [markdown]
# ## أسئلة تحقق
#
# 1. نظام معايَر تمامًا داخل كل فئة، والمعدلان الأساسيان مختلفان. هل يمكن أن يتساوى معدل الإيجابيات الكاذبة ومعدل الإيجابيات الصحيحة بين الفئتين بالعتبة نفسها؟
#    <details><summary>الإجابة</summary>لا، إلا في حالات خاصة جدًا (تنبؤ كامل أو معدلان متساويان). هذا ما تقوله نتائج عدم التوافق.</details>
# 2. لماذا لا يكون التكافؤ الديموغرافي اختيارًا جيدًا لنظام الإنذار؟
#    <details><summary>الإجابة</summary>لأنه يفرض معدل إنذار واحدًا على فئتين تختلف فيهما نسبة الاحتيال الفعلية، فيعلّق أبرياء أو يفوّت محتالين.</details>
# 3. متى يكون التكافؤ الديموغرافي دفاعًا معقولًا في الترشيح القيادي؟
#    <details><summary>الإجابة</summary>حين يُشك في أن وسم «مؤهل» نفسه نتاج ترشيحات سابقة متحيزة، فلا يُوثق بالمعدل الأساسي.</details>
#
# **ما تحمله إلى ما بعد:** `out/1_3_arguments.json`؛ يعود إليه المختبر 4.3 في بيان الموقف من الإنصاف.
