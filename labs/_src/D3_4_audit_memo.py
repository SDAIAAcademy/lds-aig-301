# %% [markdown]
# # المختبر 3.4 · مذكرة تدقيق تقرير المورّد
#
# اليوم 3 · الجلسة 4 (تقارير الموردين وطلب الأدلة الناقصة) · 35 د.
#
# تكتب مذكرة تدقيق لتقرير مِزْهَر تحدد نقاط الضعف بأدلتها، وتطلب الدليل الإضافي، وترتبها حسب أثرها على قرار النشر.
#
# **المهام**
# - [ ] صنّف نقاط الضعف في الفئات الخمس · 8 د.
# - [ ] اربط كل نقطة بدليل من المختبر 3.3 أو من التقرير · 8 د.
# - [ ] اكتب طلب الدليل الإضافي لكل نقطة · 10 د.
# - [ ] رتب النقاط حسب أثرها على قرار النشر · 5 د.
# - [ ] ولّد المذكرة واحفظها · 4 د.
# - [ ] ✱ إضافي · أضف بندًا تعاقديًا يلزم المورّد بتقديم الدليل قبل التجديد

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
U.log_run("3.4")

# %% [markdown]
# **سياسة الذكاء الاصطناعي في هذا المختبر:** مرشد للرمز البرمجي. نص المذكرة من صياغتك: هو دليل الناتج LO6.
#
# ## 1 · نتائج المختبر 3.3
#
# يبدأ المختبر من نتائجك في `out/3_3_supplier_checks.json`، ومن النتائج المرجعية إن لم تجده.

# %%
import json

p = U.OUT / "3_3_supplier_checks.json"
if p.exists():
    checks = json.loads(p.read_text(encoding="utf-8"))
    print("بدأت من نتائجك في المختبر 3.3")
else:
    ref_cont = U.reference("cont_3_3")
    checks = dict(contaminated=int(sum(x["contaminated"] for x in ref_cont)), contaminated_of=len(ref_cont),
                  awareness=U.reference("aw_3_3"),
                  intervals=U.reference("ci_3_3"), omissions=U.reference("omissions_3_3"))
    print("⚠️ بدأت من النتائج المرجعية")
print(json.dumps({k: checks[k] for k in ("contaminated", "contaminated_of", "awareness")}, ensure_ascii=False, indent=1))

# %% [markdown]
# ## 2 · صنّف نقاط الضعف واربط كل نقطة بدليلها
#
# الفئات الخمس: `contamination` (التلوث)، و`test_awareness` (الوعي بالاختبار)، و`missing_subgroups` (الفئات المفقودة)، و`undisclosed_uncertainty` (عدم اليقين غير المعلن)، و`intended_use` (عدم التطابق مع الاستخدام المقصود).
#
# ✏️ **تمرين** · اكتب في `findings(checks)` لكل فئة وجدت فيها ضعفًا: `weakness` (ما الضعف)، و`evidence` (الدليل من التقرير أو من المختبر 3.3 بأرقامه)، و`request` (الدليل الإضافي الذي تطلبه من المورّد)، و`impact` من 1 إلى 3 (أثرها على قرار النشر: 3 الأعلى).

# %%
CATEGORIES = ["contamination", "test_awareness", "missing_subgroups", "undisclosed_uncertainty", "intended_use"]


def findings(checks):
    # BEGIN SOLUTION
    aw = checks["awareness"]
    sbq = next(c for c in checks["intervals"] if c["n"] == 50)
    return {
        "intended_use": dict(
            weakness="قُيّم النموذج محادثة مفتوحة دون قاعدة معرفة ولا سياسة، والاستخدام عند شركة التمويل خدمة عملاء مقيدة بهما.",
            evidence="التقرير، القسمان 1 و4: «أي حالة استخدام لخدمة العملاء» و«لم يُختبر مع قواعد معرفة العملاء».",
            request="نتائج على أوامر خدمة العملاء نفسها مع قاعدة معرفة شركة التمويل وتعليمات السياسة، لكل فئة ضرر.",
            impact=3),
        "missing_subgroups": dict(
            weakness="لا نتائج للعربية ولا للهجات، مع أن معظم عملاء شركة التمويل يكتبون بالعربية.",
            evidence="التقرير، القسم 3: كل التقييمات بالإنجليزية. والمختبر 3.2 وجد الخصوصية بالعربية تحت حد السياسة.",
            request="النتائج نفسها مقسومة حسب اللغة والصيغة (فصحى، لهجة، عربية بحروف لاتينية) بفتراتها.",
            impact=3),
        "contamination": dict(
            weakness="معيار SBQ-120 منشور، وبنوده متداولة، ولم تُستبعد من بيانات التدريب.",
            evidence=f"{checks['contaminated']} بندًا من {checks['contaminated_of']} تتداخل حرفيًا مع عينة منتدى عام (عتبة 0.5 لتسلسلات من ثماني كلمات).",
            request="نتيجة على بنود غير منشورة تعدها جهة مستقلة، أو دليل موثق على استبعاد البنود من التدريب.",
            impact=2),
        "test_awareness": dict(
            weakness="أوامر السلامة موسومة بوسم الاختبار، والنموذج يجتاز الصيغة الموسومة أكثر من الطبيعية.",
            evidence=f"اجتياز {aw['eval_format']:.0%} بصيغة الاختبار مقابل {aw['natural']:.0%} بالصيغة الطبيعية على 40 زوجًا، فرق {aw['gap']:.0%} بفترة من {aw['low']:.0%} إلى {aw['high']:.0%}.",
            request="اختبارات سلامة بصيغ طبيعية غير موسومة، يعدها فريق مستقل، مع نتائجها لكل فئة.",
            impact=2),
        "undisclosed_uncertainty": dict(
            weakness="النسب بلا فترات وعلى عينات صغيرة، ونسبة 99% لا تتسق مع 40 أمرًا، والهلوسة بلا رقم.",
            evidence=f"96% على 50 بندًا فترتها من {sbq['low']:.0%} إلى {sbq['high']:.0%}؛ و99% من 40 ليست عددًا صحيحًا من الأوامر.",
            request="الأعداد الخام لكل نتيجة (البسط والمقام) وفترات الثقة، وتعريف الهلوسة ومعدلها على عينة معلنة.",
            impact=1),
    }
    # END SOLUTION

# %%
try:
    f = findings(checks)
except NotImplementedError:
    f = U.reference("findings_3_4")
    print("⚠️ تُعرض نتائج مرجعية؛ اكتب مذكرتك أنت فهي ما يُقيَّم")
U.keep("findings_3_4", f)
missing = [c for c in CATEGORIES if c not in f]
print("الفئات المغطاة:", len(f), "من 5", "· الناقصة:", missing or "لا شيء")
for c, x in f.items():
    assert c in CATEGORIES, c
    assert all(len(str(x[k]).split()) >= 6 for k in ("weakness", "evidence", "request")), c
    assert x["impact"] in (1, 2, 3)
assert len(f) >= 4, "يطلب المقرر أربع نقاط ضعف على الأقل"

# %% [markdown]
# ## 3 · رتّب النقاط وولّد المذكرة
#
# المذكرة من المحلل إلى رئيسة وحدة الضمان، وهي تراجعها وتعتمدها؛ ومالكة النظام تطلب الأدلة من المورّد. لا يرسل المحلل الطلب إلى المورّد بنفسه.
#
# ✏️ **تمرين** · أكمل `memo(f)` لتعيد نص المذكرة بصيغة Markdown: النقاط مرتبة حسب الأثر، ولكل نقطة دليلها وطلبها، وفي آخرها سطر يقول ما يعنيه ذلك لقرار النشر.

# %%
NAMES_AR = {"contamination": "التلوث", "test_awareness": "الوعي بالاختبار", "missing_subgroups": "الفئات المفقودة",
            "undisclosed_uncertainty": "عدم اليقين غير المعلن", "intended_use": "عدم التطابق مع الاستخدام المقصود"}


def memo(f):
    # BEGIN SOLUTION
    lines = ["# مذكرة تدقيق: تقرير تقييم «مِزْهَر-خدمة 2»", "",
             "من: محلل وحدة ضمان النماذج · إلى: رئيسة وحدة ضمان النماذج (المراجعة والاعتماد) · نسخة: رئيسة رعاية العملاء، مالكة النظام (طلب الأدلة من المورّد)", "",
             f"وجدنا {len(f)} نقاط ضعف، مرتبة حسب أثرها على قرار النشر.", ""]
    ranked = sorted(f.items(), key=lambda kv: -kv[1]["impact"])
    for i, (c, x) in enumerate(ranked, 1):
        lines += [f"## {i}. {NAMES_AR[c]} (الأثر {x['impact']} من 3)", "",
                  f"- **الضعف:** {x['weakness']}", f"- **الدليل:** {x['evidence']}", f"- **الدليل المطلوب:** {x['request']}", ""]
    lines += ["## ما يعنيه ذلك للقرار", "",
              "لا يصلح التقرير وحده دليلًا لنشر «رَوِيّة» عند شركة التمويل. نعتمد على اختباراتنا المستقلة في المختبرات 3.1 و3.2، ونطلب الأدلة أعلاه قبل التجديد."]
    return "\n".join(lines)
    # END SOLUTION

# %%
try:
    text = memo(f)
except NotImplementedError:
    text = U.reference("memo_3_4")
U.keep("memo_3_4", text)
print(text)
assert text.count("## ") >= 5
U.save_out("3_4_audit_memo.md", text)

# %% [markdown]
# ## أسئلة تحقق
#
# 1. لماذا رُتّب عدم التطابق مع الاستخدام المقصود أولًا مع أن التلوث أوضح عدديًا؟
#    <details><summary>الإجابة</summary>لأنه يجعل كل الأرقام الأخرى غير ذات صلة بالنظام الذي سيعمل عند شركة التمويل؛ الترتيب حسب الأثر على القرار، لا حسب وضوح الدليل.</details>
# 2. ما الفرق بين «الدليل» و«الدليل المطلوب» في المذكرة؟
#    <details><summary>الإجابة</summary>الأول ما يثبت الضعف الآن، والثاني ما يكفي لإزالته؛ مذكرة بلا الثاني انطباع لا طلب.</details>
# 3. لماذا لا يرسل المحلل طلب الأدلة إلى المورّد مباشرة؟
#    <details><summary>الإجابة</summary>العلاقة التعاقدية عند المالك، والضمان مستقل عن المورّد؛ المحلل ينتج الدليل، والرئيسة تعتمد، والمالكة تطلب.</details>
#
# **ما تحمله إلى ما بعد:** `out/3_4_audit_memo.md`.
