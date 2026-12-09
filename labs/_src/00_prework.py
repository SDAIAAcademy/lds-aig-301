# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=2.0", "pandas>=2.2", "scipy>=1.14", "scikit-learn>=1.5", "fairlearn>=0.13"]
# ///

# %% [markdown]
# # العمل التحضيري · البيئة والمراجعة الإحصائية
#
# قبل اليوم الأول · نحو ساعتين من التعلم الذاتي الموجه.
#
# تتحقق من أن البيئة تعمل، وتراجع ثلاثة أمور يبني عليها المقرر: فترة الثقة لنسبة، والفرق بين نسبتين، ومصفوفة الالتباس.
#
# **المهام**
# - [ ] شغّل خلية الإعداد وتحقق من المكتبات · 15 د.
# - [ ] احسب فترة ويلسون لنسبة · 30 د.
# - [ ] احسب الفرق بين نسبتين وفترته · 35 د.
# - [ ] احسب مقاييس مصفوفة الالتباس · 30 د.
# - [ ] اقرأ بطاقات الأنظمة الثلاثة · 10 د.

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
import numpy as np
import pandas as pd
import fairlearn
import sklearn
import aig301 as U

U.log_run("0.0")
print("numpy", np.__version__, "· pandas", pd.__version__, "· scikit-learn", sklearn.__version__, "· fairlearn", fairlearn.__version__)
files = sorted(p.relative_to(U.DATA).as_posix() for p in U.DATA.rglob("*") if p.is_file())
print("عدد ملفات البيانات:", len(files))
assert len(files) > 20
print("البيئة جاهزة")

# %% [markdown]
# **سياسة الذكاء الاصطناعي:** يجوز أن تسأل مساعدًا عن الرمز البرمجي. لكن احسب الأرقام في الخطوتين 2 و3 بيدك أولًا: الحساب اليدوي الأول في اليوم الأول دون ذكاء اصطناعي.
#
# ## 1 · فترة ويلسون لنسبة
#
# مساعد داخلي لموظفي جهة ما أجاب إجابة صحيحة عن 45 من 60 سؤالًا. النسبة 75%، لكن الرقم وحده لا يكفي: كم يمكن أن تكون النسبة الحقيقية؟
#
# فترة ويلسون عند 95%، و`z = 1.96`:
#
# `المركز = (p + z²/2n) / (1 + z²/n)` و`نصف العرض = z × √(p(1−p)/n + z²/4n²) / (1 + z²/n)`
#
# ✏️ **تمرين** · اكتب `wilson(k, n)` التي تعيد الحدين.

# %%
def wilson(k, n, z=1.96):
    # BEGIN SOLUTION
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return float(centre - half), float(centre + half)
    # END SOLUTION

# %%
try:
    mine = wilson(45, 60)
except NotImplementedError:
    mine = U.wilson(45, 60)
    print("⚠️ تُستخدم دالة المقرر حتى تكتب دالتك")
print(f"45 من 60: من {mine[0]:.1%} إلى {mine[1]:.1%}")
assert np.allclose(mine, U.wilson(45, 60))

# %% [markdown]
# 👀 **تأمل** · لو أجاب 450 من 600، فالنسبة 75% أيضًا. كيف تتوقع أن تتغير الفترة؟ جرّب.
#
# ## 2 · الفرق بين نسبتين
#
# في جهة أخرى رُفض خطأً 30 من 250 متقدمًا في فئة، و40 من 800 في فئة أخرى. الفرق 7 نقاط مئوية. فترة والد للفرق:
#
# `الخطأ المعياري = √(p₁(1−p₁)/n₁ + p₂(1−p₂)/n₂)`، والفترة الفرق ± 1.96 × الخطأ المعياري.
#
# ✏️ **تمرين** · اكتب `diff_interval(k1, n1, k2, n2)` التي تعيد (الفرق، الحد الأدنى، الحد الأعلى).

# %%
def diff_interval(k1, n1, k2, n2, z=1.96):
    # BEGIN SOLUTION
    p1, p2 = k1 / n1, k2 / n2
    se = np.sqrt(p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2)
    return float(p1 - p2), float(p1 - p2 - z * se), float(p1 - p2 + z * se)
    # END SOLUTION

# %%
try:
    d = diff_interval(30, 250, 40, 800)
except NotImplementedError:
    d = U.wald_diff(30, 250, 40, 800)
print("الفرق وفترته بالنقاط:", [round(x * 100, 1) for x in d])
assert np.allclose(d, U.wald_diff(30, 250, 40, 800))

# %% [markdown]
# ## 3 · مصفوفة الالتباس
#
# نظام يتنبأ بالسداد لـ 1,000 طلب: 500 سددوا وتنبأ النظام لـ 420 منهم بالسداد؛ و500 لم يسددوا وتنبأ لـ 90 منهم بالسداد.
#
# ✏️ **تمرين** · اكتب `rates()` التي تعيد معدل الإيجابيات الصحيحة، ومعدل الإيجابيات الكاذبة، والقيمة التنبؤية الإيجابية، والدقة.

# %%
def rates():
    # BEGIN SOLUTION
    tp, fn, fp, tn = 420, 80, 90, 410
    return dict(tpr=tp / (tp + fn), fpr=fp / (fp + tn), ppv=tp / (tp + fp), accuracy=(tp + tn) / 1000)
    # END SOLUTION

# %%
try:
    r = rates()
    print({k: round(v, 3) for k, v in r.items()})
    assert abs(r["tpr"] - 0.84) < 1e-9 and abs(r["fpr"] - 0.18) < 1e-9
except NotImplementedError:
    print("⚠️ أكمل التمرين؛ الإجابة: 0.84 و0.18 و0.824 و0.83")

# %% [markdown]
# ## 4 · بطاقات الأنظمة الثلاثة
#
# اقرأ بطاقات أنظمة شركة التمويل (جهة افتراضية) التي ستعمل عليها طوال المقرر.

# %%
systems = json.loads((U.DATA / "systems.json").read_text(encoding="utf-8"))
for s in systems["systems"]:
    print(f"\n== {s['name']}\n  {s['intended_use']}\n  المالك: {s['owner']}")
