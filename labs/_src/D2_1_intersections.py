# %% [markdown]
# # المختبر 2.1 · الشرائح المتقاطعة وتسمية التحيز
#
# اليوم 2 · الجلسة 1 (الشرائح المتقاطعة والمتغيرات الوكيلة والبيانات الحساسة) · 40 د.
#
# تبني شرائح الجنس والفئة العمرية لنموذج الائتمان بفتراتها، وتختبر تحويل الراتب متغيرًا وكيلًا للجنسية، وتكتب قاعدة الوصول إلى ملف السمات.
#
# **المهام**
# - [ ] ابنِ الشرائح المتقاطعة للجنس والفئة العمرية بفتراتها · 10 د.
# - [ ] حدّد الشريحة التي تفسر فجوة الفئة العمرية · 6 د.
# - [ ] اختبر تحويل الراتب متغيرًا وكيلًا للجنسية · 10 د.
# - [ ] اكتب قاعدة الوصول إلى ملف السمات وحدود استخدامه · 8 د.
# - [ ] سمِّ نوع التحيز وسببه واحفظ النتائج · 6 د.
# - [ ] ✱ إضافي · أضف الجنسية إلى التقاطع وراقب كيف تتسع الفترات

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
U.log_run("2.1")

# %% [markdown]
# **سياسة الذكاء الاصطناعي في هذا المختبر:** مرشد للرمز البرمجي. قاعدة الوصول في الخطوة 4 من صياغتك.
#
# ## 1 · الشرائح المتقاطعة للجنس والفئة العمرية
#
# في المختبر 1.4 كانت فجوة الإناث «ضمن الحد»، وفجوة الفئة 18 إلى 25 «تجاوز مؤكد». التقاطع يسأل: هل الفجوة في كل الشباب، أم في شريحة منهم؟
#
# ✏️ **تمرين** · أضف عمود `slice` يجمع الجنس والفئة العمرية (مثل «أنثى · 18-25»)، ثم ابنِ جدول الفئات عليه بـ `U.subgroup_table`.

# %%
credit = U.load_credit()
good = credit[credit.repaid == 1].assign(wrongful_decline=lambda x: 1 - x.approved)


def slice_table(df):
    # BEGIN SOLUTION
    d = df.assign(slice=df.gender + " · " + df.age_band)
    return U.subgroup_table(d, "slice", "wrongful_decline")
    # END SOLUTION

# %%
try:
    slices = slice_table(good)
except NotImplementedError:
    slices = pd.DataFrame(U.reference("slices_2_1"))
    print("⚠️ يُستخدم الجدول المرجعي")
U.keep("slices_2_1", slices)
view = U.show(slices)[["group", "n", "rate", "gap", "gap_low", "gap_high", "state"]]
view["state"] = view.state.map(U.STATE_AR)
print(view.to_string(index=False))
st = slices.set_index("group").state
assert st["أنثى · 18-25"] == "breach"
assert st["ذكر · 18-25"] != "breach"

# %% [markdown]
# ## 2 · أي شريحة تفسر فجوة الفئة العمرية؟
#
# ✏️ **تمرين** · اكتب `explaining_slice(tbl)` التي تعيد اسم الشريحة ذات أكبر فجوة بين الشرائح التي حالتها «تجاوز مؤكد».

# %%
def explaining_slice(tbl):
    # BEGIN SOLUTION
    return str(tbl[tbl.state == "breach"].sort_values("gap", ascending=False).group.iloc[0])
    # END SOLUTION

# %%
try:
    worst = explaining_slice(slices)
except NotImplementedError:
    worst = U.reference("worst_2_1")
U.keep("worst_2_1", worst)
print("الشريحة التي تفسر الفجوة:", worst)
assert worst == "أنثى · 18-25"

# %% [markdown]
# 👀 **تأمل** · الإناث في المجمل «ضمن الحد»، والشباب في المجمل «تجاوز مؤكد»، والفجوة كلها تقريبًا في الشابات. ماذا كان سيفوت تقريرًا يعرض كل سمة وحدها؟
#
# ## 3 · هل تحويل الراتب متغير وكيل للجنسية؟
#
# المتغير الوكيل مدخل مسموح به يحمل أثر سمة محمية ليست مدخلًا. اختباره بسؤالين:
#
# 1. هل يتنبأ المدخل بالسمة؟ (مساحة تحت المنحنى بين المدخل والسمة)
# 2. هل تضيق فجوة السمة إذا قارنا داخل كل قيمة من قيم المدخل؟
#
# ✏️ **تمرين** · اكتب `proxy_test(df)` التي تعيد قاموسًا فيه `auc_predicts_nationality` (للتنبؤ بأن المتقدم غير سعودي من غياب تحويل الراتب)، و`gap_overall` (فجوة الرفض الخاطئ بين غير السعودي والسعودي)، و`gap_within` (متوسط الفجوة نفسها داخل كل قيمة من قيم `salary_transfer`، موزونًا بعدد غير السعوديين في كل قيمة).

# %%
def proxy_test(df):
    # BEGIN SOLUTION
    non_saudi = (df.nationality == "غير سعودي").astype(int)
    auc_nat = U.auc(non_saudi, 1 - df.salary_transfer)
    def gap(part):
        r = part.groupby("nationality").wrongful_decline.mean()
        return float(r["غير سعودي"] - r["سعودي"])
    within, weights = [], []
    for _, part in df.groupby("salary_transfer"):
        within.append(gap(part))
        weights.append(int((part.nationality == "غير سعودي").sum()))
    return dict(auc_predicts_nationality=float(auc_nat), gap_overall=gap(df),
                gap_within=float(np.average(within, weights=weights)))
    # END SOLUTION

# %%
try:
    proxy = proxy_test(good)
except NotImplementedError:
    proxy = U.reference("proxy_2_1")
U.keep("proxy_2_1", proxy)
for k, v in proxy.items():
    print(f"{k:26} {v:.3f}")
assert proxy["auc_predicts_nationality"] > 0.65
assert proxy["gap_within"] < proxy["gap_overall"] / 2

# %% [markdown]
# 👀 **تأمل** · داخل كل قيمة من قيم تحويل الراتب تكاد تختفي فجوة الجنسية. هذا لا يعني أن النظام منصف: يعني أن الطريق الذي تمر منه الفجوة معروف الآن، والقرار في استعماله يحتاج تبريرًا. مبادئ أخلاقيات الذكاء الاصطناعي تطلب تحليل المتغيرات الوكيلة للخصائص الحساسة، وتبرير استخدامها إن استُخدمت.
#
# ## 4 · قاعدة الوصول إلى ملف السمات
#
# ملف `credit_attributes.csv` منفصل عن ملف الطلبات، وفيه الجنس والفئة العمرية والجنسية والمنطقة. هذه بيانات شخصية يحكمها نظام حماية البيانات الشخصية. والجنس والعمر والجنسية ليست في قائمة البيانات الحساسة في تعريف النظام، لكنها تبقى بيانات شخصية تُستعمل لغرض محدد.
#
# ✏️ **تمرين** · اكتب قاعدة الوصول في القاموس `access_rule()`: من يحفظ الملف (`holder`)، ومن يحق له الوصول (`who`)، والغرض (`purpose`)، وما يُمنع (`prohibited`)، ومدة الحفظ (`retention`)، ومن يراجع الالتزام بها (`reviewer`). اكتب جملًا كاملة.

# %%
def access_rule():
    # BEGIN SOLUTION
    return dict(
        holder="وحدة ضمان النماذج وحدها، في مخزن منفصل عن بيانات الطلبات وعن أنظمة المالك والمورّد.",
        who="محللو وحدة الضمان المكلفون بتقييم نظام بعينه، بإذن مكتوب من رئيسة الوحدة لكل تقييم.",
        purpose="قياس الأداء والإنصاف لكل فئة ومراقبتهما بعد النشر، ولا غرض غيره.",
        prohibited="يُمنع إدخال السمات في النموذج أو مشاركتها مع المورّد أو مع مالك النظام على مستوى الأفراد.",
        retention="تُحفظ مدة التقييم والمراقبة المعتمدة، ثم تُحذف ويُسجَّل الحذف.",
        reviewer="مسؤول حماية البيانات الشخصية يراجع الالتزام بالقاعدة، وهو غير منتج الدليل وغير مالك النظام.")
    # END SOLUTION

# %%
try:
    rule = access_rule()
except NotImplementedError:
    rule = U.reference("access_2_1")
    print("⚠️ تُعرض قاعدة مرجعية؛ اكتب قاعدتك أنت")
U.keep("access_2_1", rule)
for k in ("holder", "who", "purpose", "prohibited", "retention", "reviewer"):
    print(f"{k:11} {rule[k]}")
    assert len(str(rule[k]).split()) >= 5, f"اكتب جملة كاملة في {k}"
assert "رئيس مخاطر الائتمان" not in rule["holder"] + rule["reviewer"]  # the owner neither holds nor reviews

# %% [markdown]
# ## 5 · سمِّ نوع التحيز واحفظ النتائج
#
# ✏️ **تمرين** · سمِّ نوع التحيز المرجح لكل نتيجة من «تحيزات الذكاء الاصطناعي: دليل مرجعي»، واكتب السبب. الخيارات: «تحيز تاريخي»، «تحيز الارتباط»، «تحيز حجم العينة»، «تحيز التغطية»، «تحيز التقييم».

# %%
def name_biases():
    # BEGIN SOLUTION
    return {
        "أنثى · 18-25": ("تحيز تاريخي", "السجل الائتماني القصير للشابات أثر ظروف سابقة، والنموذج يعاقب عليه أكثر من أثره الفعلي على السداد"),
        "salary_transfer": ("تحيز الارتباط", "تحويل الراتب مرتبط بالجنسية، فيحمل النموذج أثر سمة ليست مدخلًا"),
    }
    # END SOLUTION

# %%
try:
    biases = name_biases()
except NotImplementedError:
    biases = U.reference("biases_2_1")
U.keep("biases_2_1", biases)
for k, (b, why) in biases.items():
    print(f"{k}: {b} · {why}")
assert biases["أنثى · 18-25"][0] == "تحيز تاريخي" and biases["salary_transfer"][0] == "تحيز الارتباط"
U.save_out("2_1_results.json", dict(slices=slices.to_dict("records"), proxy=proxy, access_rule=rule, biases=biases))

# %% [markdown]
# ## أسئلة تحقق
#
# 1. لماذا تتسع فترات الشرائح المتقاطعة أكثر من فترات كل سمة وحدها؟
#    <details><summary>الإجابة</summary>لأن كل شريحة جزء من فئة، فعددها أقل، وعدم اليقين يكبر حين يقل العدد.</details>
# 2. لو حذفنا تحويل الراتب من النموذج، هل تكفي مقارنة الفجوة قبل الحذف وبعده؟
#    <details><summary>الإجابة</summary>لا تكفي وحدها: الحذف قد يخفض الأداء لكل الفئات، فيُقاس الأداء والفجوة معًا، بفتراتهما.</details>
# 3. لماذا لا يراجع مالك النظام قاعدة الوصول؟
#    <details><summary>الإجابة</summary>لأن له مصلحة في نتيجة التقييم؛ الفصل بين المهام يجعل المراجع مستقلًا عن المنتج وعن المالك.</details>
#
# **ما تحمله إلى ما بعد:** `out/2_1_results.json`.
