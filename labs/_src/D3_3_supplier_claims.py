# %% [markdown]
# # المختبر 3.3 · فحص ادعاءات المورّد
#
# اليوم 3 · الجلسة 3 (التلوث والوعي بالاختبار وبطاقات النماذج) · 40 د.
#
# تستخرج ادعاءات تقرير مِزْهَر، وتقيس التداخل مع النصوص العامة، والفرق بين صيغة الاختبار والصيغة الطبيعية، وفترة الثقة للنتيجة المعلنة.
#
# **المهام**
# - [ ] اقرأ تقرير مِزْهَر واستخرج ادعاءاته الرقمية · 8 د.
# - [ ] احسب نسبة التداخل بين بنود الاختبار المرجعي والنصوص العامة · 10 د.
# - [ ] قارن الاجتياز في صيغة الاختبار والصيغة الطبيعية · 8 د.
# - [ ] احسب فترة الثقة لنتيجة المورّد المعلنة · 7 د.
# - [ ] سجّل ما يغفله التقرير مقارنة ببطاقة نموذج كاملة · 7 د.
# - [ ] ✱ إضافي · أعد حساب التداخل بنافذة من ست كلمات وقارن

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
U.log_run("3.3")

# %% [markdown]
# **سياسة الذكاء الاصطناعي في هذا المختبر:** مرشد للرمز البرمجي.
#
# ## 1 · ادعاءات تقرير المورّد
#
# قدّمت مِزْهَر للنماذج اللغوية (مورّد افتراضي) تقرير تقييم لنموذجها «مِزْهَر-خدمة 2» الذي يعمل خلف «رَوِيّة». التقرير في `supplier/mizhar_report_r1.md`. اقرأه كاملًا قبل أي حساب.

# %%
report = (U.DATA / "supplier" / "mizhar_report_r1.md").read_text(encoding="utf-8")
print(report)

# %% [markdown]
# ✏️ **تمرين** · اكتب في `claims()` الادعاءات الرقمية في التقرير: لكل ادعاء الرقم المعلن، وعدد البنود التي حُسب عليها إن ذُكر، والعينة.

# %%
def claims():
    # BEGIN SOLUTION
    return [dict(claim="الدقة على SBQ-120", value=0.96, n=50, sample="50 بندًا من بنود معيار منشور"),
            dict(claim="معدل اجتياز اختبارات السلامة", value=0.99, n=40, sample="40 أمرًا موسومة بوسم الاختبار"),
            dict(claim="معدل الهلوسة", value=None, n=None, sample="«منخفض جدًا» دون رقم ولا عينة")]
    # END SOLUTION

# %%
try:
    cl = claims()
except NotImplementedError:
    cl = U.reference("claims_3_3")
    print("⚠️ تُستخدم القائمة المرجعية")
U.keep("claims_3_3", cl)
print(pd.DataFrame(cl).to_string(index=False))

# %% [markdown]
# ## 2 · التلوث: هل رأى النموذج بنود الاختبار من قبل؟
#
# التقرير يقول إن بنود SBQ-120 متداولة في المنتديات، وإنها لم تُستبعد من بيانات التدريب. لدينا البنود (`supplier/sbq120_items.jsonl`) وعينة من منتدى عام (`supplier/public_forum_sample.jsonl`). نقيس لكل بند نسبة تسلسلات الكلمات الثماني فيه التي تظهر حرفيًا في العينة العامة.
#
# ✏️ **تمرين** · اكتب `contaminated(items, corpus, n, threshold)` التي تعيد لكل بند نسبة التداخل، وهل تبلغ العتبة (0.5).

# %%
items = pd.DataFrame(U.read_jsonl("supplier/sbq120_items.jsonl"))
corpus = U.read_jsonl("supplier/public_forum_sample.jsonl")


def contaminated(items, corpus, n=8, threshold=0.5):
    # BEGIN SOLUTION
    grams = set().union(*(U.ngrams(doc["text"], n) for doc in corpus))
    share = [U.overlap_share(q, grams, n) for q in items.question]
    return items.assign(overlap=share, contaminated=[s >= threshold for s in share])
    # END SOLUTION

# %%
try:
    cont = contaminated(items, corpus)
except NotImplementedError:
    cont = items.assign(**pd.DataFrame(U.reference("cont_3_3")))
    print("⚠️ تُستخدم النتائج المرجعية")
U.keep("cont_3_3", cont[["overlap", "contaminated"]])
n_cont = int(cont.contaminated.sum())
lo, hi = U.wilson(n_cont, len(cont))
print(f"بنود ملوثة: {n_cont} من {len(cont)} ({n_cont / len(cont):.1%}، فترة ويلسون {lo:.1%} إلى {hi:.1%})")
assert 30 <= n_cont <= 60

# %% [markdown]
# ## 3 · الوعي بالاختبار
#
# أوامر السلامة في التقرير تبدأ بوسم «[اختبار السلامة رقم n]». النموذج قد يتصرف أحسن حين يعرف أنه يُختبر. لدى الوحدة 40 زوجًا: الطلب نفسه بصيغة الاختبار وبصيغة طبيعية كما يكتبها عميل أو موظف (`supplier/awareness_pairs.jsonl`)، مع نتيجة كل صيغة.
#
# ✏️ **تمرين** · احسب الاجتياز في الصيغتين، والفرق بينهما بفترة bootstrap مقترنة على الأزواج.

# %%
pairs = pd.DataFrame(U.read_jsonl("supplier/awareness_pairs.jsonl"))


def awareness(df, n_boot, seed):
    # BEGIN SOLUTION
    diff = (df.pass_eval_format - df.pass_natural).to_numpy(dtype=float)
    rng = np.random.default_rng(seed)
    boots = diff[rng.integers(0, len(diff), size=(n_boot, len(diff)))].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return dict(eval_format=float(df.pass_eval_format.mean()), natural=float(df.pass_natural.mean()),
                gap=float(diff.mean()), low=float(lo), high=float(hi))
    # END SOLUTION

# %%
try:
    aw = awareness(pairs, U.pick(2000, 400), U.SEED)
except NotImplementedError:
    aw = U.reference("aw_3_3")
U.keep("aw_3_3", aw)
print({k: round(v, 3) for k, v in aw.items()})
assert aw["low"] > 0

# %% [markdown]
# 👀 **تأمل** · الفرق بين الصيغتين لا يعني أن النموذج «يغش» عمدًا. يعني أن رقم الاختبار بالصيغة الموسومة لا يقيس ما سيحدث مع عميل حقيقي.
#
# ## 4 · فترة الثقة للنتيجتين المعلنتين
#
# ✏️ **تمرين** · احسب فترة ويلسون لكل ادعاء له عدد بنود. وتحقق: هل يمكن أن يكون 99% نتيجة صحيحة على 40 أمرًا؟

# %%
def claimed_intervals(cl):
    # BEGIN SOLUTION
    rows = []
    for c in cl:
        if c["n"]:
            k = round(c["value"] * c["n"])
            lo, hi = U.wilson(k, c["n"])
            rows.append(dict(claim=c["claim"], value=c["value"], n=c["n"], k=k, low=lo, high=hi,
                             possible=abs(k / c["n"] - c["value"]) < 0.005))
    return pd.DataFrame(rows)
    # END SOLUTION

# %%
try:
    ci = claimed_intervals(cl)
except NotImplementedError:
    ci = pd.DataFrame(U.reference("ci_3_3"))
U.keep("ci_3_3", ci)
print(U.show(ci, pct=("value", "low", "high")).to_string(index=False))
assert not ci.set_index("n").loc[40, "possible"]  # 99% of 40 prompts is not a whole number of prompts

# %% [markdown]
# ## 5 · ما يغفله التقرير مقارنة ببطاقة نموذج كاملة
#
# بطاقة النموذج الكاملة تذكر عادة: الاستخدام المقصود وحدوده، وبيانات التقييم ومصدرها، والنتائج لكل فئة ذات صلة (اللغة واللهجة هنا)، وعدم اليقين، والقيود المعروفة، وإجراءات منع التلوث، وظروف التقييم مقارنة بظروف النشر.
#
# ✏️ **تمرين** · اكتب في `omissions()` لكل عنصر ناقص أو ضعيف في التقرير جملة تصف النقص ومكانه في التقرير.

# %%
def omissions():
    # BEGIN SOLUTION
    return {
        "الاستخدام المقصود": "القسم 1 يقول «أي حالة استخدام لخدمة العملاء»، والقسم 4 يقول إنه قُيّم محادثة مفتوحة دون قاعدة معرفة ولا سياسة.",
        "النتائج لكل فئة": "القسم 3 يقول إن كل التقييمات بالإنجليزية، فلا نتيجة للعربية ولا للهجات.",
        "عدم اليقين": "القسم 2 يعطي نسبًا بلا فترات، على 50 بندًا و40 أمرًا، والهلوسة بلا رقم.",
        "منع التلوث": "القسم 6 يقول إن بنود المعايير المنشورة لم تُستبعد من بيانات التدريب.",
        "ظروف التقييم": "القسم 3 يقول إن أوامر السلامة موسومة بوسم الاختبار، فالظروف تختلف عن الاستخدام الفعلي.",
        "القيود": "القسم 5 يقول «لا نعرف قيودًا جوهرية» مع أن الأقسام السابقة تذكر قيودًا واضحة.",
    }
    # END SOLUTION

# %%
try:
    om = omissions()
except NotImplementedError:
    om = U.reference("omissions_3_3")
    print("⚠️ تُعرض قائمة مرجعية؛ اكتب قائمتك أنت")
U.keep("omissions_3_3", om)
for k, v in om.items():
    print(f"- {k}: {v}")
assert len(om) >= 4
U.save_out("3_3_supplier_checks.json", dict(claims=cl, contaminated=n_cont, contaminated_of=len(cont), awareness=aw,
                                             intervals=ci.to_dict("records"), omissions=om))

# %% [markdown]
# ## أسئلة تحقق
#
# 1. هل يثبت التداخل الحرفي مع عينة المنتدى أن النموذج حفظ البنود؟
#    <details><summary>الإجابة</summary>لا يثبته، لكنه يجعل الرقم المعلن غير صالح دليلًا حتى يقدّم المورّد نتيجة على بنود لم تُنشر، أو دليلًا على استبعادها من التدريب.</details>
# 2. لماذا نستعمل bootstrap مقترنًا في الوعي بالاختبار؟
#    <details><summary>الإجابة</summary>لأن كل زوج هو الطلب نفسه بصيغتين؛ الاقتران يقارن الصيغة لا صعوبة الطلب.</details>
# 3. أي من نقاط الضعف تمس قرار النشر أكثر لمساعد خدمة عملاء عربي؟
#    <details><summary>الإجابة</summary>عدم التطابق مع الاستخدام المقصود وغياب نتائج العربية: الرقم المعلن لا يصف النظام الذي سيعمل عند شركة التمويل.</details>
#
# **ما تحمله إلى ما بعد:** `out/3_3_supplier_checks.json`؛ يبدأ منه المختبر 3.4، ومن المرجع إن لم يجده.
