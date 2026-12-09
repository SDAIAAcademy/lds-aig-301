# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=2.0", "pandas>=2.2", "scipy>=1.14", "scikit-learn>=1.5", "fairlearn>=0.13"]
# ///

# %% [markdown]
# # المختبر 1.2 · فجوة الاختبار والإنتاج وحدود التفسير
#
# اليوم 1 · الجلسة 2 (من نتيجة الاختبار إلى السلوك بعد النشر) · 35 د.
#
# تقارن نتيجة نموذج الائتمان على عينة المورّد بنتيجته على عينة شركة التمويل، ثم تختبر ما تكشفه أهمية المدخلات وما تخفيه.
#
# **المهام**
# - [ ] قارن أداء النموذج على عينة المورّد بأدائه على عينة شركة التمويل · 8 د.
# - [ ] قسّم النتيجة حسب نوع التوظيف وفسّر الفجوة · 8 د.
# - [ ] احسب أهمية المدخلات بالتبديل العشوائي · 8 د.
# - [ ] قارن الأهمية بمعدل الرفض الخاطئ حسب الجنسية · 7 د.
# - [ ] سمِّ نوع التحيز من الدليل الوطني واحفظ النتائج · 4 د.
# - [ ] ✱ إضافي · أعد حساب الأهمية بعد حذف تحويل الراتب وصف ما يتغير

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
U.log_run("1.2")

# %% [markdown]
# **سياسة الذكاء الاصطناعي في هذا المختبر:** مرشد للمساعدة في الرمز البرمجي فقط.
#
# ## 1 · عينة المورّد وعينة شركة التمويل
#
# قدّمت مِقدار للتحليلات (مورّد افتراضي) نتائج نموذج GS-3 على 3,000 طلب من شريك آخر. لدى وحدة الضمان عينة مستقلة من 6,000 طلب نضجت نتائجها في شركة التمويل. الملف `supplier_validation.csv` عينة المورّد، و`credit_test.csv` عينة شركة التمويل. العمود `repaid` يساوي 1 لمن سدد، و`approved` يساوي 1 لمن قُبل آليًا.
#
# ✏️ **تمرين** · اكتب `performance(df)` التي تعيد قاموسًا فيه: `n`، و`auc` (بالدالة `U.auc`)، و`accuracy` (نسبة تطابق `approved` مع `repaid`)، و`approval_rate`، و`self_employed_share` (نسبة «عمل حر» في عمود `employment`).

# %%
vendor = U.read_csv("credit/supplier_validation.csv")
company = U.load_credit(with_attributes=False)


def performance(df):
    # BEGIN SOLUTION
    return dict(n=len(df), auc=U.auc(df.repaid, df.score), accuracy=float((df.approved == df.repaid).mean()),
                approval_rate=float(df.approved.mean()),
                self_employed_share=float((df.employment == "عمل حر").mean()))
    # END SOLUTION

# %%
# تحقق مع شبكة أمان
try:
    perf = {"vendor": performance(vendor), "company": performance(company)}
except NotImplementedError:
    perf = U.reference("perf_1_2")
    print("⚠️ تُستخدم النتائج المرجعية")
U.keep("perf_1_2", perf)
print(pd.DataFrame(perf).round(3))
assert abs(perf["vendor"]["auc"] - U.reference("perf_1_2")["vendor"]["auc"]) < 0.005
assert perf["vendor"]["accuracy"] - perf["company"]["accuracy"] > 0.03  # above the course tolerance of 3 points (point estimate; its interval comes in lab 4.1)

# %% [markdown]
# ## 2 · من أين تأتي الفجوة؟
#
# ✏️ **تمرين** · احسب الأداء نفسه لكل نوع توظيف في عينة شركة التمويل، ثم قارن مزيج المتقدمين في العينتين.

# %%
def by_employment(df):
    # BEGIN SOLUTION
    rows = []
    for emp, part in df.groupby("employment"):
        rows.append(dict(employment=emp, n=len(part), share=len(part) / len(df), auc=U.auc(part.repaid, part.score),
                         accuracy=float((part.approved == part.repaid).mean())))
    return pd.DataFrame(rows)
    # END SOLUTION

# %%
try:
    emp_table = by_employment(company)
except NotImplementedError:
    emp_table = pd.DataFrame(U.reference("emp_1_2"))
U.keep("emp_1_2", emp_table)
print(emp_table.round(3).to_string(index=False))
se = emp_table.set_index("employment").loc["عمل حر"]
assert se.accuracy < emp_table.accuracy.max() - 0.05

# %% [markdown]
# 👀 **تأمل** · المورّد اختبر على عينة فيها نحو 6% من أصحاب العمل الحر، وعملاء شركة التمويل نحو 25%. ماذا يعني ذلك لرقم الدقة المعلن؟ وأي سؤال يجب أن يسبق أي رقم: على من اختُبر؟
#
# ## 3 · أهمية المدخلات بالتبديل العشوائي
#
# الدالة `U.permutation_importance_auc` تخلط عمودًا واحدًا وتقيس انخفاض مساحة تحت المنحنى عبر خدمة تسجيل المورّد. الجنسية ليست مدخلًا في النموذج.

# %%
features = ["monthly_income_k", "debt_to_income", "credit_history_months", "salary_transfer", "prior_defaults",
            "employment", "loan_amount_k"]
imp = U.permutation_importance_auc(company, features)
print(imp.round(4).to_string(index=False))

# %% [markdown]
# الخلية التالية جاهزة: تحسب معدل الرفض الخاطئ (المرفوضون آليًا بين من سددوا) لكل جنسية، ونسبة تحويل الراتب لكل جنسية. السمات في ملف منفصل تحفظه وحدة الضمان وحدها. شغّلها واقرأ نتيجتها بجانب الأهمية. أما حساب معدلات الخطأ للفئات المحمية بيدك فيبدأ في المختبر 1.4، يدويًا ودون ذكاء اصطناعي، كما تنص سياسة المقرر.

# %%
credit = U.load_credit()


def by_nationality(df):
    good = df[df.repaid == 1]
    return pd.DataFrame(dict(
        wrongful_decline=1 - good.groupby("nationality").approved.mean(),
        salary_transfer=df.groupby("nationality").salary_transfer.mean(),
        n_good=good.groupby("nationality").size())).reset_index()

# %%
try:
    nat = by_nationality(credit)
except NotImplementedError:
    nat = pd.DataFrame(U.reference("nat_1_2"))
U.keep("nat_1_2", nat)
print(nat.round(3).to_string(index=False))
gap_nat = float(nat.set_index("nationality").wrongful_decline.diff().abs().iloc[-1])
assert gap_nat > 0.05

# %% [markdown]
# 👀 **تأمل** · الأهمية تقول إن تحويل الراتب مدخل متوسط الأهمية، ولا تقول شيئًا عن الجنسية لأنها ليست مدخلًا. ومع ذلك فالفجوة بين الجنسيتين واضحة. أهمية المدخلات تشرح النموذج، ولا تثبت إنصافه.
#
# ## 4 · سمِّ نوع التحيز من الدليل الوطني
#
# ✏️ **تمرين** · اختر لكل نتيجة نوع التحيز المرجح من «تحيزات الذكاء الاصطناعي: دليل مرجعي» الصادر عن سدايا، واكتب السبب في جملة. الخيارات: «تحيز التقييم»، «تحيز التغطية»، «تحيز الارتباط»، «تحيز تاريخي»، «تحيز حجم العينة».

# %%
def name_biases():
    # BEGIN SOLUTION
    return {
        "test_to_production_gap": ("تحيز التقييم", "قُيّم النموذج على عينة لا تمثل مزيج عملاء شركة التمويل، فبالغ التقييم في تقدير الأداء"),
        "nationality_gap": ("تحيز الارتباط", "النموذج يضخّم وزن تحويل الراتب المرتبط بالجنسية، فيعود أثر السمة المحذوفة"),
    }
    # END SOLUTION

# %%
try:
    biases = name_biases()
except NotImplementedError:
    biases = U.reference("biases_1_2")
U.keep("biases_1_2", biases)
for k, (b, why) in biases.items():
    print(f"{k}: {b} · {why}")
assert biases["test_to_production_gap"][0] in ("تحيز التقييم", "تحيز التغطية")
assert biases["nationality_gap"][0] == "تحيز الارتباط"
U.save_out("1_2_results.json", dict(performance=perf, nationality=nat.to_dict("records"), biases=biases))

# %% [markdown]
# ## أسئلة تحقق
#
# 1. لو أعاد المورّد حساب دقته على 6,000 طلب من الشريك نفسه، هل يسد ذلك الفجوة؟
#    <details><summary>الإجابة</summary>لا. حجم العينة يضيّق الفترة، لكن مزيج المتقدمين يبقى مختلفًا عن عملاء شركة التمويل.</details>
# 2. ماذا لو حذفنا تحويل الراتب من المدخلات؟
#    <details><summary>الإجابة</summary>قد تضيق الفجوة، لكن الدليل على ذلك قياس جديد للفجوة بفترتها، لا افتراض.</details>
# 3. هل تكفي أهمية المدخلات دليلًا على أن النموذج لا يميّز حسب الجنسية؟
#    <details><summary>الإجابة</summary>لا. الأهمية تصف اعتماد النموذج على مدخلاته؛ الإنصاف يُقاس على النتائج لكل فئة.</details>
#
# **ما تحمله إلى ما بعد:** `out/1_2_results.json`.
