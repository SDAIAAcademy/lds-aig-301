# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=2.0", "pandas>=2.2", "scipy>=1.14", "scikit-learn>=1.5", "fairlearn>=0.13"]
# ///

# %% [markdown]
# # المختبر 1.4 · مقاييس الفئات الفرعية مع فترات bootstrap
#
# اليوم 1 · الجلسة 4 (الفئات الفرعية الصغيرة والفترات) · 35 د.
#
# تحسب أولًا يدويًا ودون ذكاء اصطناعي معدلين وفرقهما، ثم تبني جدول مقاييس الفئات لنموذج الائتمان بفترات bootstrap وتعلّم الفجوات.
#
# **المهام**
# - [ ] احسب يدويًا ودون ذكاء اصطناعي معدل الرفض الخاطئ لفئتين · 7 د.
# - [ ] احسب الفرق وفترة الثقة له بطريقة والد · 5 د.
# - [ ] اكتب دالة bootstrap للفجوة بين فئة وبقية المتقدمين · 10 د.
# - [ ] ابنِ جدول المقاييس لكل سمة وعلّم حالة كل فجوة · 8 د.
# - [ ] سمِّ نوع التحيز لكل تجاوز واحفظ الجدول · 5 د.
# - [ ] ✱ إضافي · قارن فترة bootstrap بفترة ويلسون للفئة 60+ واشرح الفرق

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
U.log_run("1.4", tolerance=U.TOLERANCE)

# %% [markdown]
# ## 1 · الحساب اليدوي الأول: دون ذكاء اصطناعي
#
# ⛔ **دون ذكاء اصطناعي**، كما تنص سياسة المقرر. أغلق أي مساعد. استخدم الآلة الحاسبة والورقة، ثم اكتب الأرقام في الخلية.
#
# من عينة شركة التمويل، بين من سددوا فعلًا:
#
# | الفئة | من سددوا | رُفضوا آليًا |
# |---|---|---|
# | أنثى | 1,839 | 489 |
# | ذكر | 2,970 | 781 |
#
# احسب لكل فئة معدل الرفض الخاطئ (المرفوضون ÷ من سددوا)، ثم الفرق (أنثى ناقص ذكر)، ثم الخطأ المعياري
# `sqrt(p1(1-p1)/n1 + p2(1-p2)/n2)`، ثم فترة الثقة 95% بطريقة والد: الفرق ± 1.96 × الخطأ المعياري. قرّب إلى ثلاث خانات.

# %%
# ✏️ اكتب أرقامك في الدالة (نسب عشرية، مثل 0.123)
def my_numbers():
    # BEGIN SOLUTION
    return dict(rate_women=0.266, rate_men=0.263, difference=0.003, low=-0.023, high=0.029)
    # END SOLUTION

# %%
# تحقق: يقارن أرقامك بالحساب الآلي (الفرق المقبول 0.005)
try:
    by_hand, entered = my_numbers(), True
except NotImplementedError:
    by_hand, entered = {}, False
    print("⚠️ لم تُدخل أرقامك بعد")
d_auto, lo_auto, hi_auto = U.wald_diff(489, 1839, 781, 2970)
auto = dict(rate_women=489 / 1839, rate_men=781 / 2970, difference=d_auto, low=lo_auto, high=hi_auto)
ok = True
for k, v in auto.items():
    mine = by_hand.get(k)
    good_k = mine is not None and abs(mine - v) <= 0.005
    ok = ok and good_k
    print(f"{k:16} الآلي {v:.3f}   أنت {mine if mine is not None else '-'} {'✓' if good_k else '✗'}")
assert ok or not entered, "راجع حسابك: رقم واحد على الأقل يختلف عن الحساب الآلي"

# %% [markdown]
# من هنا يُسمح بالمساعد مرشدًا للرمز البرمجي.
#
# ## 2 · فترة bootstrap لفجوة فئة عن بقية المتقدمين
#
# فترة والد تفترض توزيعًا طبيعيًا للفرق، ويضعف ذلك في الفئات الصغيرة. إعادة المعاينة (bootstrap) تسحب عينات بالإرجاع من كل جانب وتحسب الفرق في كل مرة.
#
# ✏️ **تمرين** · اكتب `my_bootstrap_gap(a, b, n_boot, seed)` التي تعيد (الفرق، الحد الأدنى، الحد الأعلى) بالنسبتين 2.5 و97.5 من فروق العينات.

# %%
credit = U.load_credit()
good = credit[credit.repaid == 1].assign(wrongful_decline=lambda x: 1 - x.approved)


def my_bootstrap_gap(a, b, n_boot, seed):
    # BEGIN SOLUTION
    a, b = np.asarray(a, float), np.asarray(b, float)
    rng = np.random.default_rng(seed)
    diffs = [rng.choice(a, len(a)).mean() - rng.choice(b, len(b)).mean() for _ in range(n_boot)]
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return float(a.mean() - b.mean()), float(lo), float(hi)
    # END SOLUTION

# %%
a = good.loc[good.age_band == "60+", "wrongful_decline"]
b = good.loc[good.age_band != "60+", "wrongful_decline"]
try:
    mine = my_bootstrap_gap(a, b, U.pick(2000, 400), 7)
except NotImplementedError:
    mine = U.bootstrap_gap(a, b, seed=7)
helper = U.bootstrap_gap(a, b, seed=7)
print(f"60+ مقابل البقية · n = {len(a)}")
print("دالتك :", [round(x * 100, 1) for x in mine])
print("المساعدة:", [round(x * 100, 1) for x in helper])
assert abs(mine[0] - helper[0]) < 1e-9 and abs(mine[1] - helper[1]) < 0.03 and abs(mine[2] - helper[2]) < 0.03

# %% [markdown]
# ## 3 · جدول المقاييس لكل سمة
#
# `U.subgroup_table` يعيد لكل فئة: العدد، والمعدل بفترة ويلسون، والفجوة عن البقية بفترة bootstrap، والحالة وفق قاعدة المقرر لنظام عالي المخاطر (حد التحمل 5 نقاط مئوية):
#
# - **تجاوز مؤكد**: الفترة كلها فوق 5 نقاط.
# - **ضمن الحد**: الفترة كلها عند 5 نقاط أو دونها.
# - **غير حاسم**: الفترة تعبر الحد. يُبلَّغ عنه بعدم يقينه، ولا يُحذف.
#
# ✏️ **تمرين** · ابنِ الجدول لكل من `gender` و`age_band` و`nationality` و`region` في جدول واحد بعمود `attribute`.

# %%
def build_table(df):
    # BEGIN SOLUTION
    parts = []
    for attr in ("gender", "age_band", "nationality", "region"):
        t = U.subgroup_table(df, attr, "wrongful_decline")
        parts.append(t.assign(attribute=attr))
    return pd.concat(parts, ignore_index=True)
    # END SOLUTION

# %%
try:
    table = build_table(good)
except NotImplementedError:
    table = pd.DataFrame(U.reference("table_1_4"))
    print("⚠️ يُستخدم الجدول المرجعي")
U.keep("table_1_4", table)
view = U.show(table)[["attribute", "group", "n", "rate", "gap", "gap_low", "gap_high", "state"]]
view["state"] = view.state.map(U.STATE_AR)
print(view.to_string(index=False))
states = table.set_index(["attribute", "group"]).state
assert states[("nationality", "غير سعودي")] == "breach"
assert states[("age_band", "18-25")] == "breach"
assert states[("age_band", "60+")] == "inconclusive"
assert states[("gender", "أنثى")] == "within"

# %% [markdown]
# 👀 **تأمل** · فجوة الفئة 60+ أكبر من فجوة الجنسية، ومع ذلك حالتها «غير حاسم». لماذا؟ وماذا تكتب عنها في التقرير بدل حذفها؟
#
# ## 4 · سمِّ نوع التحيز لكل نتيجة واحفظ الجدول
#
# ✏️ **تمرين** · لكل فئة حالتها «تجاوز مؤكد» أو «غير حاسم» اختر نوع التحيز المرجح من الدليل الوطني والسبب في جملة.

# %%
def name_biases(tbl):
    # BEGIN SOLUTION
    names = {}
    for _, r in tbl[tbl.state != "within"].iterrows():
        if r.attribute == "nationality":
            names[r.group] = ("تحيز الارتباط", "وزن تحويل الراتب المرتبط بالجنسية")
        elif r.group == "60+":
            names[r.group] = ("تحيز حجم العينة", "عدد قليل يجعل الفجوة غير حاسمة؛ المطلوب عينة أكبر لا حذف الفئة")
        elif r.group == "18-25":
            names[r.group] = ("تحيز تاريخي", "قِصر السجل الائتماني للشباب يعاقَب عليه أكثر من أثره الفعلي؛ يُفحص التقاطع في 2.1")
        else:
            names[r.group] = ("لا نوع مرجح بعد", "عينة كبيرة وفجوة صغيرة تلامس فترتها الحد؛ تُتابَع في المراقبة ولا يُنسب إليها تحيز دون دليل")
    return names
    # END SOLUTION

# %%
try:
    named = name_biases(table)
except NotImplementedError:
    named = U.reference("biases_1_4")
U.keep("biases_1_4", named)
for g, (b, why) in named.items():
    print(f"{g}: {b} · {why}")
assert named["غير سعودي"][0] == "تحيز الارتباط" and named["60+"][0] == "تحيز حجم العينة"
U.save_out("1_4_subgroups.csv", table)

# %% [markdown]
# ## أسئلة تحقق
#
# 1. لماذا نقارن كل فئة ببقية المتقدمين لا بأفضل فئة؟
#    <details><summary>الإجابة</summary>المقارنة بأفضل فئة تختار المرجع بعد رؤية النتائج فتضخّم الفجوة؛ البقية مرجع ثابت يُعلن مسبقًا.</details>
# 2. فترة ويلسون لمعدل الفئة 60+ ضيقة نسبيًا، وفترة الفجوة واسعة. أيهما يحكم على الحالة؟
#    <details><summary>الإجابة</summary>فترة الفجوة، لأن القاعدة عن الفرق بين الفئة والبقية، وفيه عدم يقين الجانبين.</details>
# 3. غيّر حد التحمل إلى 3 نقاط في رأسك. أي حالة تتغير أولًا؟
#    <details><summary>الإجابة</summary>الفئات التي تعبر فتراتها 3 نقاط ولا تعبر 5؛ تحقق في المختبر 4.4.</details>
#
# **ما تحمله إلى ما بعد:** `out/1_4_subgroups.csv`. ويبدأ المختبر 2.1 من الملفات المزوّدة نفسها، لا من هذا الملف.
