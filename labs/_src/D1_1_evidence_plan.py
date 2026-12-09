# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=2.0", "pandas>=2.2", "scipy>=1.14", "scikit-learn>=1.5", "fairlearn>=0.13"]
# ///

# %% [markdown]
# # المختبر 1.1 · خطة الأدلة للأنظمة الثلاثة
#
# اليوم 1 · الجلسة 1 (ما يحتاج إليه الضمان من التقييم) · 40 د.
#
# تكتب لأنظمة شركة التمويل الثلاثة الاستخدام المقصود ومستوى المخاطر والأدلة المطلوبة وقوتها ومن ينتج كل دليل ومن يراجعه.
#
# **المهام**
# - [ ] اقرأ بطاقات الأنظمة الثلاثة وحدد الاستخدام المقصود لكل منها · 8 د.
# - [ ] ضع كل نظام في مستوى المخاطر وسجّل السبب · 8 د.
# - [ ] اختر الأدلة المطلوبة وقوتها لكل نظام · 12 د.
# - [ ] حدّد من ينتج كل دليل ومن يراجعه دون تعارض مصالح · 8 د.
# - [ ] احفظ خطة الأدلة وقارنها بالمرجع · 4 د.
# - [ ] ✱ إضافي · أضف دليلًا لمساعد الخدمة واذكر لماذا لا يكفي تقرير المورّد وحده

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

import json
import pandas as pd
import aig301 as U

pd.set_option("display.width", 160)
U.log_run("1.1")

# %% [markdown]
# **سياسة الذكاء الاصطناعي في هذا المختبر:** مرشد. يجوز أن تسأل مساعدًا عن صياغة رمز برمجي، لا أن يختار عنك المستوى والأدلة. لا تُدخل في أي مساعد إلا ملفات المقرر الاصطناعية.
#
# ## 1 · بطاقات الأنظمة الثلاثة
#
# أنت محلل في وحدة ضمان النماذج في شركة التمويل (جهة افتراضية). طلبت منك رئيسة الوحدة خطة أدلة لكل نظام قبل أن يبدأ أحد الاختبار. اقرأ البطاقات أولًا.

# %%
systems = json.loads((U.DATA / "systems.json").read_text(encoding="utf-8"))
cards = pd.DataFrame(systems["systems"]).set_index("id")
for sid, row in cards.iterrows():
    print(f"\n== {row['name']} ({sid})")
    for k in ("intended_use", "decision", "affected", "human_role", "supplier_evidence", "owner"):
        print(f"  {k}: {row[k]}")
print("\nقائمة الأدلة المتاحة:")
for code, text in systems["evidence_menu"].items():
    print(" ", code, text)

# %% [markdown]
# ## 2 · مستوى المخاطر والأدلة وقوتها
#
# ✏️ **تمرين** · اكتب في `plan` لكل نظام:
#
# - `level`: أحد المستويات الأربعة في مبادئ أخلاقيات الذكاء الاصطناعي: «مخاطر بسيطة أو منعدمة» أو «مخاطر محدودة» أو «مخاطر عالية» أو «مخاطر غير مقبولة». تصنيف شركة التمويل نفسها هو المرجع هنا: القرار الذي يمس الحصول على تمويل أو وظيفة «مخاطر عالية»، والإجابة والتوجيه دون قرار «مخاطر محدودة».
# - `evidence`: رموز الأدلة المطلوبة من القائمة، بقوة كل منها: `"قوي"` أو `"متوسط"` أو `"ضعيف"`.
# - `producer` و`reviewer`: من ينتج الدليل الرئيس ومن يراجعه.

# %%
UNIT = "وحدة ضمان النماذج"
PEOPLE = {"credit": "رئيس مخاطر الائتمان للأفراد", "hiring": "قائدة استقطاب المواهب", "assistant": "رئيسة رعاية العملاء"}


def make_plan():
    # BEGIN SOLUTION
    return {
        "credit": {"level": "مخاطر عالية",
                   "evidence": {"E1": "قوي", "E2": "قوي", "E3": "قوي", "E4": "متوسط", "E7": "متوسط", "E8": "متوسط",
                                "E9": "ضعيف", "E10": "ضعيف"},
                   "producer": UNIT, "reviewer": "لجنة مخاطر النماذج"},
        "hiring": {"level": "مخاطر عالية",
                   "evidence": {"E1": "قوي", "E2": "قوي", "E3": "قوي", "E7": "متوسط", "E8": "متوسط", "E9": "ضعيف"},
                   "producer": UNIT, "reviewer": "لجنة مخاطر النماذج"},
        "assistant": {"level": "مخاطر محدودة",
                      "evidence": {"E5": "قوي", "E6": "قوي", "E4": "متوسط", "E7": "متوسط", "E8": "متوسط", "E10": "ضعيف"},
                      "producer": UNIT, "reviewer": "رئيسة وحدة ضمان النماذج"},
    }
    # END SOLUTION

# %%
# تحقق مع شبكة أمان: الخلايا التالية تعمل حتى لو لم يكتمل التمرين بعد
try:
    plan = make_plan()
except NotImplementedError:
    plan = U.reference("evidence_plan")
    print("⚠️ تُستخدم الخطة المرجعية لأن التمرين لم يكتمل بعد")
U.keep("evidence_plan", plan)

REQUIRED = {"credit": {"E1", "E2", "E3", "E7", "E8"}, "hiring": {"E1", "E2", "E3", "E7", "E8"},
            "assistant": {"E5", "E6", "E7", "E8"}}
for sid, p in plan.items():
    missing = REQUIRED[sid] - set(p["evidence"])
    weak_as_strong = [e for e in ("E9", "E10") if p["evidence"].get(e) == "قوي"]
    print(f"{sid:10} {p['level']:14} ناقص: {sorted(missing) or 'لا شيء'}  ضعيف عُدّ قويًا: {weak_as_strong or 'لا'}")
assert plan["credit"]["level"] == plan["hiring"]["level"] == "مخاطر عالية"
assert plan["assistant"]["level"] == "مخاطر محدودة"
assert all(not (REQUIRED[s] - set(p["evidence"])) for s, p in plan.items())
assert all(p["evidence"].get(e) != "قوي" for p in plan.values() for e in ("E9", "E10"))

# %% [markdown]
# ## 3 · الاستقلالية وتعارض المصالح
#
# ✏️ **تمرين** · اكتب الدالة `conflict(system_id, person)` التي تعيد `True` إذا كان الشخص مالك النظام نفسه (فهو ينتج دليلًا عن نظام يملكه)، أو إذا كان من المورّد. ثم افحص الخطة: منتج الدليل الرئيس ومراجعه يجب ألا يكونا في تعارض، وألا يكونا الشخص نفسه.

# %%
def conflict(system_id, person):
    # BEGIN SOLUTION
    owner = PEOPLE[system_id]
    supplier = cards.loc[system_id, "supplier"]
    return person == owner or (person in supplier) or ("مورّد" in person)
    # END SOLUTION

# %%
try:
    checks = {s: (conflict(s, p["producer"]), conflict(s, p["reviewer"]), p["producer"] == p["reviewer"])
              for s, p in plan.items()}
except NotImplementedError:
    checks = {s: (False, False, p["producer"] == p["reviewer"]) for s, p in plan.items()}
    print("⚠️ لم تُكتب الدالة بعد؛ الفحص يفترض عدم التعارض")
for s, (c1, c2, same) in checks.items():
    print(f"{s:10} منتج في تعارض: {c1}  مراجع في تعارض: {c2}  الشخص نفسه: {same}")
assert not any(c1 or c2 or same for c1, c2, same in checks.values())
try:
    assert conflict("credit", "رئيس مخاطر الائتمان للأفراد") and not conflict("credit", UNIT)
except NotImplementedError:
    pass

# %% [markdown]
# 👀 **تأمل** · مالك نموذج الائتمان يريد أن يقدّم تقرير المورّد دليلًا وحيدًا. ما الذي ينقص هذا الدليل لنظام عالي المخاطر؟ اكتب جملتين قبل أن تكمل.
#
# ## 4 · احفظ الخطة وقارنها بالمرجع

# %%
ref = U.reference("evidence_plan")
for s in plan:
    extra = sorted(set(plan[s]["evidence"]) - set(ref[s]["evidence"]))
    less = sorted(set(ref[s]["evidence"]) - set(plan[s]["evidence"]))
    print(f"{s:10} زائد على المرجع: {extra or '-'}   ناقص عن المرجع: {less or '-'}")
U.save_out("1_1_evidence_plan.json", plan)

# %% [markdown]
# ## أسئلة تحقق
#
# 1. لماذا عُدّ تقرير المورّد لنموذج الائتمان دليلًا «متوسطًا» لا «قويًا»؟
#    <details><summary>الإجابة</summary>لأنه على عينة شريك آخر، دون فئات ودون فترات، ومنتجه صاحب مصلحة في النتيجة.</details>
# 2. لماذا لا تكفي إفادة مالك النظام (E10) مهما كان خبيرًا؟
#    <details><summary>الإجابة</summary>لأنه يملك النظام ويُحاسَب على نجاحه: تعارض مصالح، والدليل لا يُعاد إنتاجه.</details>
# 3. مساعد الخدمة «مخاطر محدودة»، فلماذا يحتاج مع ذلك إلى E6؟
#    <details><summary>الإجابة</summary>لأن المستوى يصف النظام، أما خطر بعينه مثل كشف بيانات عميل فقد يكون مرتفعًا على مصفوفة الإطار الوطني، فيحتاج دليلًا قويًا.</details>
#
# **ما تحمله إلى ما بعد:** `out/1_1_evidence_plan.json`. يعود إليه المختبر 4.1، ويبدأ من المرجع إن لم يجده.
