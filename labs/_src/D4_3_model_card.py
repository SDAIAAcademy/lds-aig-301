# %% [markdown]
# # المختبر 4.3 · مسودة بطاقة النموذج وبيان الموقف من الإنصاف
#
# اليوم 4 · الجلسة 3 (تقرير التقييم وبطاقة النموذج وبيان الإنصاف) · 40 د.
#
# تكتب بطاقة نموذج لأداة فرز المتقدمين من نتائج المختبرات، وتذكر الظروف التي لم تُختبر، وتصوغ بيان الموقف من الإنصاف في صفحة واحدة.
#
# **المهام**
# - [ ] املأ أقسام بطاقة نموذج أداة الفرز من نتائج المختبرات · 12 د.
# - [ ] اكتب الظروف التي لم تُختبر بصدق · 8 د.
# - [ ] صُغ بيان الموقف من الإنصاف في صفحة واحدة · 10 د.
# - [ ] افحص البطاقة بقائمة التحقق · 6 د.
# - [ ] احفظ البطاقة والبيان · 4 د.
# - [ ] ✱ إضافي · اكتب ملخصًا من ثلاث جمل للجنة مخاطر النماذج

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
U.log_run("4.3")

# %% [markdown]
# **سياسة الذكاء الاصطناعي في هذا المختبر:** مرشد للرمز البرمجي. نص البطاقة والبيان من صياغتك؛ يعود البيان في المشروع الختامي دليلًا على الناتج LO1 وLO7.
#
# ## 1 · أقسام بطاقة النموذج
#
# تكتب بطاقة نموذج لأداة فرز المتقدمين <span dir="ltr">Minqat Screen</span> من نتائج المختبرات، لا من عرض المورّد. القالب في `capstone/templates/model_card.md` هو القالب نفسه للمشروع الختامي.
#
# ✏️ **تمرين** · املأ `card_sections()`: لكل قسم نص قصير. الأرقام من النتائج المحمّلة أدناه، وكل رقم بفترته.

# %%
import json

results = pd.DataFrame(U.reference("assurance_results_r1")).set_index("id")
crit = U.reference("crit_2_2")
effects = U.reference("effects_2_2")
h1 = results.loc["H1"]
print(f"فجوة الاستبعاد الخاطئ للمؤهلات من النساء: {h1.value:.1%} ({h1.low:.1%} إلى {h1.high:.1%})")
print({k: round(v, 3) for k, v in crit.items()}, "· الدقة قبل التخفيف", round(effects["accuracy_before"], 3))
template = (U.LABS / "capstone" / "templates" / "model_card.md").read_text(encoding="utf-8")
SECTIONS = ["intended_use", "not_for", "data", "results", "fairness", "untested", "monitoring", "decision"]
print("أقسام القالب:", SECTIONS)


def card_sections():
    # BEGIN SOLUTION
    return {
        "intended_use": "ترتيب المتقدمين لوظائف خدمة العملاء والفروع في شركة التمويل، وإدراج من تبلغ درجته 0.45 في القائمة المختصرة للمقابلة.",
        "not_for": "لا تُستعمل لقرار التعيين نفسه، ولا لوظائف غير التي اختُبرت عليها، ولا لتقييم الموظفين الحاليين.",
        "data": "4,000 متقدم سابق اصطناعي بأهلية ثبتت بعد المقابلات، والسمات في ملف منفصل تحفظه وحدة الضمان.",
        "results": (f"معدل الإيجابيات الصحيحة 45.6% للنساء و63.2% للرجال؛ وفجوة الاستبعاد الخاطئ للمؤهلات من النساء "
                    f"{h1.value:.1%} بفترة bootstrap من {h1.low:.1%} إلى {h1.high:.1%}، تجاوز مؤكد لحد 5 نقاط."),
        "fairness": "المعيار المختار تساوي معدل الإيجابيات الصحيحة، والسبب والثمن في بيان الموقف من الإنصاف المرفق.",
        "untested": "لم تُختبر الأداة على وظائف غير خدمة العملاء والفروع، ولا على متقدمين ذوي إعاقة بعدد كافٍ، ولا على السير الذاتية بالإنجليزية، ولا بعد أي تحديث من المورّد.",
        "monitoring": "فجوة الاستبعاد الخاطئ لكل جنس وفئة عمرية في كل دورة توظيف بفترتها؛ ينفّذها فريق الاستقطاب وتراجعها وحدة الضمان.",
        "decision": "رفض النشر حتى يعالج المورّد أثر فجوة المسار المهني ويُعاد القياس؛ تعتمد القرار لجنة مخاطر النماذج.",
    }
    # END SOLUTION

# %%
try:
    sections = card_sections()
except NotImplementedError:
    sections = U.reference("card_4_3")
    print("⚠️ تُعرض بطاقة مرجعية؛ اكتب بطاقتك أنت")
U.keep("card_4_3", sections)
card = template
for k in SECTIONS:
    card = card.replace("{{" + k + "}}", sections[k])
print(card)

# %% [markdown]
# ## 2 · الظروف التي لم تُختبر
#
# 👀 **تأمل** · قسم «لم يُختبر» أصدق قسم في البطاقة وأقلها كتابة في تقارير الموردين. هل ذكرت كل ظرف سيقابله النظام عند شركة التمويل ولم تختبره؟ اقرأ بطاقة النظام في `systems.json` مرة أخرى.
#
# ## 3 · بيان الموقف من الإنصاف
#
# بيان من صفحة واحدة (450 كلمة على الأكثر) يقرؤه متقدم للوظيفة ولجنة المخاطر معًا. مبادئ أخلاقيات الذكاء الاصطناعي تذكر في ملحقها أدواتٍ، منها «تقرير عدالة الذكاء الاصطناعي» و«تقييم العدالة»؛ البيان هنا قالب المقرر الذي يؤدي هذا الغرض في الحالة.
#
# ✏️ **تمرين** · املأ `statement_parts()`: القرار ومن يتأثر به، والمعيار المختار وسببه، وما تتنازل عنه، والفجوات الباقية بأنواع تحيزها، وما ستفعله شركة التمويل.

# %%
def statement_parts():
    # BEGIN SOLUTION
    return {
        "decision": "تقرر الأداة من يدخل القائمة المختصرة للمقابلة، فالخطأ الأشد أن يُستبعد متقدم مؤهل.",
        "criterion": "نختار تساوي معدل الإيجابيات الصحيحة بين النساء والرجال: أن تكون فرصة المؤهل في القائمة واحدة أيًّا كان جنسه.",
        "cost": "لا نشترط تساوي نسبة من يدخلون القائمة، لأن نسبة المؤهلين تختلف؛ وتحقيق المعيار بعتبات لكل فئة يجعل الدرجة نفسها تعني قرارين، فلا نعتمده حلًا دائمًا.",
        "gaps": "المؤهلات من النساء يُستبعدن أكثر بنحو 18 نقطة، وسبب مرجح «تحيز تاريخي»: الأداة تعاقب على فجوة المسار المهني، وهي أكثر بين النساء لأسباب لا صلة لها بالأهلية.",
        "actions": "لا تُستعمل الأداة حتى يعالج المورّد ذلك ويُعاد القياس؛ وتُراجع ملفات ذوي الفجوة المهنية يدويًا في أي استعمال مؤقت، وتُقاس الفجوة في كل دورة توظيف.",
    }
    # END SOLUTION

# %%
try:
    parts = statement_parts()
except NotImplementedError:
    parts = U.reference("statement_4_3")
U.keep("statement_4_3", parts)
stmt_template = (U.LABS / "capstone" / "templates" / "fairness_statement.md").read_text(encoding="utf-8")
statement = stmt_template
for k, v in parts.items():
    statement = statement.replace("{{" + k + "}}", v)
print(statement)
words = len(statement.split())
print("عدد الكلمات:", words)
assert words <= 450

# %% [markdown]
# ## 4 · قائمة التحقق
#
# ✏️ **تمرين** · اكتب `checklist(card, sections, parts)` التي تعيد قاموسًا من بنود صحيحة أو خاطئة: كل قسم مملوء؛ كل نسبة في قسم النتائج معها فترة؛ في قسم «لم يُختبر» ثلاثة ظروف على الأقل؛ من ينفّذ المراقبة غير من يراجعها؛ البيان يذكر ثمنًا.

# %%
import re


def checklist(card, sections, parts):
    # BEGIN SOLUTION
    return {
        "كل الأقسام مملوءة": all(len(sections[k].split()) >= 6 for k in SECTIONS) and "{{" not in card,
        "كل نسبة معها فترة": "إلى" in sections["results"] and "bootstrap" in sections["results"],
        "ثلاثة ظروف غير مختبرة على الأقل": len(re.split(r"،|\bولا\b", sections["untested"])) >= 3,
        "المنفّذ غير المراجع": "تراجعها" in sections["monitoring"],
        "البيان يذكر ثمنًا": len(parts["cost"].split()) >= 10,
    }
    # END SOLUTION

# %%
try:
    checks = checklist(card, sections, parts)
except NotImplementedError:
    checks = {"لم تُكتب قائمة التحقق بعد": True}
for k, v in checks.items():
    print("✓" if v else "✗", k)
assert all(checks.values())

# %% [markdown]
# ## 5 · احفظ البطاقة والبيان

# %%
U.save_out("4_3_model_card.md", card)
U.save_out("4_3_fairness_statement.md", statement)

# %% [markdown]
# ## أسئلة تحقق
#
# 1. لماذا تُكتب الأرقام في البطاقة من نتائج الوحدة لا من عرض المورّد؟
#    <details><summary>الإجابة</summary>لأن البطاقة تصف النظام كما سيعمل عند شركة التمويل، وعرض المورّد على بيانات عملاء آخرين ودون فئات.</details>
# 2. لمن يُكتب بيان الموقف من الإنصاف؟
#    <details><summary>الإجابة</summary>للمتأثرين وللجنة معًا: لغة واضحة، والمعيار وسببه، والثمن، والفجوات الباقية، وما ستفعله الجهة.</details>
# 3. هل يضعف ذكر الظروف غير المختبرة التوصية؟
#    <details><summary>الإجابة</summary>لا. يحدد حدود الدليل؛ والتوصية التي تخفيها أضعف عند أول سؤال في المناقشة.</details>
#
# **ما تحمله إلى ما بعد:** `out/4_3_model_card.md` و`out/4_3_fairness_statement.md`.
