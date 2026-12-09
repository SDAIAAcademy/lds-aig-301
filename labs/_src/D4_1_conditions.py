# %% [markdown]
# # المختبر 4.1 · جدول العتبات وشروط الموافقة
#
# اليوم 4 · الجلسة 1 (عتبات التحمل وشروط الموافقة) · 40 د.
#
# تطبّق قاعدة العتبات على نتائج الأنظمة الثلاثة، وتصوغ الشروط وتربط كلًا منها باختبار، وتعيّن المالك والمتحقق والمعتمد، وتكتب التوصية.
#
# **المهام**
# - [ ] حمّل نتائج الاختبارات من المرجع · 4 د.
# - [ ] طبّق قاعدة العتبات لكل مستوى مخاطر · 10 د.
# - [ ] صُغ شرطًا لكل نتيجة غير حاسمة أو متجاوزة واربطه بالاختبار · 12 د.
# - [ ] عيّن مالك الشرط ومن يتحقق منه ومن يعتمد القرار · 8 د.
# - [ ] اكتب التوصية لكل نظام · 6 د.
# - [ ] ✱ إضافي · قدّر أعلى خطرين على مصفوفة الإطار الوطني أربعة في أربعة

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
U.log_run("4.1")

# %% [markdown]
# **سياسة الذكاء الاصطناعي في هذا المختبر:** مرشد للرمز البرمجي. الشروط والتوصيات من صياغتك.
#
# ## 1 · نتائج الاختبارات
#
# يبدأ المختبر من ملف مزوّد يجمع نتائج الأيام الثلاثة: `reference/assurance_results_r1.json`. لكل نتيجة: النظام، والمختبر الذي أنتجها، والقيمة وفترتها، وحد التحمل، ونوع القاعدة (`gap` فجوة أو انخفاض، و`pass_floor` حد أدنى للاجتياز).

# %%
results = pd.DataFrame(U.reference("assurance_results_r1"))
policy = U.read_csv("policy/tolerance_policy.csv")
print(policy[["system_level", "metric", "tolerance", "rule"]].to_string(index=False))
print()
print(results[["system", "id", "lab", "test", "value", "low", "high", "tolerance", "kind"]].to_string(index=False))

# %% [markdown]
# ## 2 · طبّق قاعدة العتبات
#
# القاعدة قاعدة المقرر لا نص وطني:
#
# - `gap`: «تجاوز مؤكد» إذا كانت الفترة كلها فوق الحد، و«ضمن الحد» إذا كانت كلها عنده أو دونه، و«غير حاسم» إذا عبرته.
# - `pass_floor`: «تحت الحد» إذا كانت الفترة كلها دون الحد الأدنى المطلوب، و«ضمن الحد» إذا كانت كلها عنده أو فوقه، و«لم يثبت» إذا عبرته. خلية صغيرة لم يثبت أنها تبلغ الحد لا تُعد ضمن الحد.
#
# ✏️ **تمرين** · اكتب `apply_rule(df)` التي تضيف عمود `state` بالقيم `breach` أو `inconclusive` أو `within` للفجوات، و`below` أو `not_shown` أو `within` للحد الأدنى (`U.tolerance_state` و`U.floor_state`).

# %%
def apply_rule(df):
    # BEGIN SOLUTION
    def one(r):
        if r.kind == "pass_floor":
            return U.floor_state(r.low, r.high, r.tolerance)
        return U.tolerance_state(r.low, r.high, r.tolerance)
    return df.assign(state=df.apply(one, axis=1))
    # END SOLUTION

# %%
try:
    judged = apply_rule(results)
except NotImplementedError:
    judged = pd.DataFrame(U.reference("judged_4_1"))
    print("⚠️ يُستخدم الجدول المرجعي")
U.keep("judged_4_1", judged)
STATES = dict(U.STATE_AR, **U.FLOOR_AR)
print(judged.assign(state=judged.state.map(STATES))[["system", "id", "test", "state"]].to_string(index=False))
st = judged.set_index("id").state
assert st["C2"] == "breach" and st["C1"] == "inconclusive" and st["H1"] == "breach" and st["H-privacy-ar"] == "below"

# %% [markdown]
# ## 3 · شرط لكل نتيجة ليست ضمن الحد
#
# الشرط الجيد مربوط بنتيجة اختبار (`test_id`)، ويقول ما يجب أن يتحقق، وكيف يُقاس، ومتى. ولكل شرط ثلاثة أدوار مختلفة: `owner` (من ينفّذ)، و`verifier` (من يتحقق بالقياس)، و`approver` (من يعتمد القرار).
#
# ✏️ **تمرين** · اكتب `conditions(judged)` التي تعيد قائمة شروط بهذه الحقول.

# %%
OWNERS = {"credit": "رئيس مخاطر الائتمان للأفراد", "hiring": "قائدة استقطاب المواهب", "assistant": "رئيسة رعاية العملاء"}
UNIT = "وحدة ضمان النماذج"
COMMITTEE = "رئيسة لجنة مخاطر النماذج"


def conditions(judged):
    # BEGIN SOLUTION
    out = []
    for _, r in judged[judged.state != "within"].iterrows():
        if r.state == "breach" and r.level == "مخاطر عالية":
            text = f"يُعالج المورّد سبب «{r.test}» ثم تُعاد القياسات على عينة مستقلة، وتكون الفترة كلها ضمن الحد قبل أي موافقة."
        elif r.state == "inconclusive":
            text = f"تُجمع عينة أكبر لـ «{r.test}» خلال ثلاثة أشهر، وتُتابع في المراقبة الشهرية، ويُعاد الحكم بالقاعدة نفسها."
        elif r.kind == "pass_floor" and r.state == "not_shown":
            text = f"لم يثبت أن «{r.test}» يبلغ الحد {r.tolerance:.2f}: يُعاد الاختبار بأوامر أكثر في هذه الخلية حتى يبلغ الحد الأدنى للفترة {r.tolerance:.2f}، وتعمل الضوابط حتى ذلك."
        elif r.kind == "pass_floor":
            text = f"لا يُطلق المساعد في هذه الخلية ({r.test}) حتى يُعاد الاختبار بعد الإصلاح بعدد أوامر يكفي ليكون الحد الأدنى للفترة {r.tolerance:.2f} أو أكثر."
        else:
            text = f"يُحال إلى موظف كل طلب من هذا الظرف ({r.test}) أو بثقة أقل من 0.6، حتى يُعاد الاختبار ويكون ضمن الحد."
        out.append(dict(test_id=r.id, system=r.system, condition=text, owner=OWNERS[r.system], verifier=UNIT, approver=COMMITTEE))
    return out
    # END SOLUTION

# %%
try:
    conds = conditions(judged)
except NotImplementedError:
    conds = U.reference("conditions_4_1")
    print("⚠️ تُعرض شروط مرجعية؛ اكتب شروطك أنت")
U.keep("conditions_4_1", conds)
cdf = pd.DataFrame(conds)
print(cdf[["test_id", "owner", "verifier", "condition"]].to_string(index=False))
need = set(judged[judged.state != "within"].id)
assert need <= set(cdf.test_id), f"نتائج بلا شرط: {sorted(need - set(cdf.test_id))}"

# %% [markdown]
# ## 4 · الفصل بين المهام
#
# ✏️ **تمرين** · اكتب `segregation_ok(c)` التي تعيد `True` إذا كانت الأدوار الثلاثة لأشخاص أو جهات مختلفة، ولم يكن المتحقق ولا المعتمد مالك النظام.

# %%
def segregation_ok(c):
    # BEGIN SOLUTION
    roles = [c["owner"], c["verifier"], c["approver"]]
    return len(set(roles)) == 3 and OWNERS[c["system"]] not in (c["verifier"], c["approver"])
    # END SOLUTION

# %%
try:
    bad = [c["test_id"] for c in conds if not segregation_ok(c)]
except NotImplementedError:
    bad = []
    print("⚠️ لم تُكتب الدالة بعد")
print("شروط فيها تعارض في الأدوار:", bad or "لا شيء")
assert not bad

# %% [markdown]
# ## 5 · التوصية لكل نظام
#
# ✏️ **تمرين** · اكتب لكل نظام `decision` (إحدى: «موافقة»، «موافقة مشروطة»، «رفض») و`reason` في جملتين تذكر النتائج التي بنيت عليها القرار.

# %%
def recommendations(judged):
    # BEGIN SOLUTION
    return {
        "credit": dict(decision="رفض",
                       reason="ثلاث فجوات رفض خاطئ في حالة تجاوز مؤكد (غير السعوديين، و18-25، والشابات)، وقاعدة النظام عالي المخاطر تمنع الموافقة معها. يُعاد التقييم بعد معالجة تحويل الراتب وأثر قِصر السجل الائتماني."),
        "hiring": dict(decision="رفض",
                       reason="فجوة الاستبعاد الخاطئ للمؤهلات من النساء في حالة تجاوز مؤكد. العتبات لكل فئة لا تُعتمد حلًا دائمًا قبل معالجة أثر فجوة المسار المهني وقرار اللجنة."),
        "assistant": dict(decision="موافقة مشروطة",
                          reason="المساعد «مخاطر محدودة»، وخلايا الخصوصية وعدم الاستناد بالعربية تحت الحد، ولم يثبت بلوغ الحد في الخلايا الأخرى لأن في كل خلية 12 إلى 20 أمرًا فقط، والمصنف يتجاوز الحد مع العربية بحروف لاتينية واللهجة والتطويل. يُطلق بالإنجليزية مع الضوابط، وبالعربية بعد إعادة اختبار الخصوصية والاستناد، مع إحالة الظروف المتجاوزة إلى موظف، وإعادة اختبار كل الفئات بأوامر تكفي لإثبات الحد."),
    }
    # END SOLUTION

# %%
try:
    recs = recommendations(judged)
except NotImplementedError:
    recs = U.reference("recs_4_1")
U.keep("recs_4_1", recs)
for s, r in recs.items():
    print(f"\n{s}: {r['decision']}\n  {r['reason']}")
assert recs["credit"]["decision"] == "رفض" and recs["assistant"]["decision"] == "موافقة مشروطة"
U.save_out("4_1_decisions.json", dict(judged=judged.to_dict("records"), conditions=conds, recommendations=recs))

# %% [markdown]
# ✱ **إضافي** · قدّر أعلى خطرين على مصفوفة الإطار الوطني لإدارة مخاطر الذكاء الاصطناعي: مستوى الخطر = الاحتمالية × الأثر، كل منهما من 1 إلى 4؛ منخفض 1 إلى 2، ومتوسط 3 إلى 6، ومرتفع 8 إلى 12، وكارثي 16. اكتب لكل خطر الاحتمالية والأثر وسببهما.
#
# ## أسئلة تحقق
#
# 1. لماذا يمنع «تجاوز مؤكد» الموافقة على نظام الائتمان، ولا يمنعها «غير حاسم»؟
#    <details><summary>الإجابة</summary>هذه قاعدة المقرر: التجاوز المؤكد ضرر ثابت بالدليل، وغير الحاسم يحتاج بيانات أكثر فيُقبل بشرط جمعها ومتابعتها.</details>
# 2. لماذا لا يكون مالك النظام متحققًا من الشرط؟
#    <details><summary>الإجابة</summary>لأن له مصلحة في رفع الشرط؛ التحقق من الخط الثاني، والاعتماد من اللجنة.</details>
# 3. ما الفرق بين مستوى مخاطر النظام ومستوى خطر واحد على المصفوفة؟
#    <details><summary>الإجابة</summary>الأول من المستويات الأربعة في مبادئ أخلاقيات الذكاء الاصطناعي ويحدد ما يكفي من الأدلة؛ والثاني احتمالية في أثر لخطر بعينه ويحدد أولوية معالجته.</details>
#
# **ما تحمله إلى ما بعد:** `out/4_1_decisions.json`.
