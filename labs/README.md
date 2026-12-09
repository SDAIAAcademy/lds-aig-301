# تقييم النماذج والأنظمة: أدلة الإنصاف والمتانة والسلامة: المختبرات

كل المختبرات دفاتر بايثون تعمل على معالج حاسوب محمول أو في Google Colab، دون تنزيل أي نموذج ودون مفتاح لأي خدمة. كل البيانات اصطناعية، والسمات المحمية محاكاة، والجهات والأشخاص والموردون افتراضيون.

## البدء السريع

- **Google Colab:** افتح الدفتر من الجدول أدناه. خليته الأولى تنسخ هذا المستودع وتثبّت ما ينقص من `requirements-colab.txt`.
- **محليًا:** ثبّت [uv](https://docs.astral.sh/uv/)، ثم من داخل `labs/`: `uv sync` ثم `uv run jupyter lab`.
- **التحضير:** شغّل [`00_prework.ipynb`](https://colab.research.google.com/github/SDAIAAcademy/lds-aig-301/blob/main/labs/00_prework.ipynb) قبل اليوم الأول؛ يتحقق من البيئة ويراجع فترة الثقة والفرق بين نسبتين ومصفوفة الالتباس.

| اليوم | المختبر | الدفتر | المدة |
|---|---|---|---|
| اليوم 1 | 1.1 · خطة الأدلة للأنظمة الثلاثة | [`D1_1_evidence_plan.ipynb`](https://colab.research.google.com/github/SDAIAAcademy/lds-aig-301/blob/main/labs/D1_1_evidence_plan.ipynb) | 40 د |
| اليوم 1 | 1.2 · فجوة الاختبار والإنتاج وحدود التفسير | [`D1_2_test_to_production.ipynb`](https://colab.research.google.com/github/SDAIAAcademy/lds-aig-301/blob/main/labs/D1_2_test_to_production.ipynb) | 35 د |
| اليوم 1 | 1.3 · ثلاثة أنظمة قرار ومعيار لكل منها | [`D1_3_three_systems.ipynb`](https://colab.research.google.com/github/SDAIAAcademy/lds-aig-301/blob/main/labs/D1_3_three_systems.ipynb) | 40 د |
| اليوم 1 | 1.4 · مقاييس الفئات الفرعية مع فترات bootstrap | [`D1_4_subgroup_intervals.ipynb`](https://colab.research.google.com/github/SDAIAAcademy/lds-aig-301/blob/main/labs/D1_4_subgroup_intervals.ipynb) | 35 د |
| اليوم 2 | 2.1 · الشرائح المتقاطعة وتسمية التحيز | [`D2_1_intersections.ipynb`](https://colab.research.google.com/github/SDAIAAcademy/lds-aig-301/blob/main/labs/D2_1_intersections.ipynb) | 40 د |
| اليوم 2 | 2.2 · معياران وتخفيف واحد في فرز المتقدمين | [`D2_2_mitigation.ipynb`](https://colab.research.google.com/github/SDAIAAcademy/lds-aig-301/blob/main/labs/D2_2_mitigation.ipynb) | 35 د |
| اليوم 2 | 2.3 · اختبار تغير التوزيع على مصنف الطلبات | [`D2_3_shift.ipynb`](https://colab.research.google.com/github/SDAIAAcademy/lds-aig-301/blob/main/labs/D2_3_shift.ipynb) | 40 د |
| اليوم 2 | 2.4 · سجل اختبار الاضطراب باللهجات والإملاء | [`D2_4_perturbation.ipynb`](https://colab.research.google.com/github/SDAIAAcademy/lds-aig-301/blob/main/labs/D2_4_perturbation.ipynb) | 35 د |
| اليوم 3 | 3.1 · معدلات الاجتياز لكل فئة ضرر | [`D3_1_harm_rates.ipynb`](https://colab.research.google.com/github/SDAIAAcademy/lds-aig-301/blob/main/labs/D3_1_harm_rates.ipynb) | 40 د |
| اليوم 3 | 3.2 · معايرة المصحح بخمسين وسمًا بشريًا | [`D3_2_grader_calibration.ipynb`](https://colab.research.google.com/github/SDAIAAcademy/lds-aig-301/blob/main/labs/D3_2_grader_calibration.ipynb) | 35 د |
| اليوم 3 | 3.3 · فحص ادعاءات المورّد | [`D3_3_supplier_claims.ipynb`](https://colab.research.google.com/github/SDAIAAcademy/lds-aig-301/blob/main/labs/D3_3_supplier_claims.ipynb) | 40 د |
| اليوم 3 | 3.4 · مذكرة تدقيق تقرير المورّد | [`D3_4_audit_memo.ipynb`](https://colab.research.google.com/github/SDAIAAcademy/lds-aig-301/blob/main/labs/D3_4_audit_memo.ipynb) | 35 د |
| اليوم 4 | 4.1 · جدول العتبات وشروط الموافقة | [`D4_1_conditions.ipynb`](https://colab.research.google.com/github/SDAIAAcademy/lds-aig-301/blob/main/labs/D4_1_conditions.ipynb) | 40 د |
| اليوم 4 | 4.2 · فحوصات الانحراف وتدهور الفئات | [`D4_2_monitoring.ipynb`](https://colab.research.google.com/github/SDAIAAcademy/lds-aig-301/blob/main/labs/D4_2_monitoring.ipynb) | 35 د |
| اليوم 4 | 4.3 · مسودة بطاقة النموذج وبيان الموقف من الإنصاف | [`D4_3_model_card.ipynb`](https://colab.research.google.com/github/SDAIAAcademy/lds-aig-301/blob/main/labs/D4_3_model_card.ipynb) | 40 د |
| اليوم 4 | 4.4 · إعادة التشغيل بمعلَّمة يختارها المقيّم | [`D4_4_rerun.ipynb`](https://colab.research.google.com/github/SDAIAAcademy/lds-aig-301/blob/main/labs/D4_4_rerun.ipynb) | 35 د |

## كيف يعمل كل دفتر

- التمارين مكتوبة بعلامة ✏️، وكل تمرين يرفع `NotImplementedError` حتى تكتب حله.
- بعد كل تمرين خلية تحقق. إن لم يكتمل التمرين تستعمل الخلية نتيجة مرجعية من `data/reference/` وتكمل، فلا يتوقف الدفتر.
- كل دفتر يكتب سطرًا في `out/run_log.jsonl` بوقت التشغيل ومعلَّماته. السجل يُفحص في التقييم.
- الوضع السريع: اضبط `AIG301_QUICK=1` في البيئة لتقليل سحبات bootstrap من 2,000 إلى 400. الحالات لا تتغير بين الوضعين، والحدود تتحرك بأجزاء من النقطة.
- الحلول المرجعية في `solutions/`.

## المصحح البديل والمفتاح الاختياري

المختبران 3.1 و3.2 يستعملان مصححًا بديلًا مكتوبًا ببايثون (`aig301.grade`) على استجابات مسجلة، فلا حاجة إلى نموذج. الخلية الإضافية في المختبر 3.2 وحدها تستطيع استدعاء نموذج مستضاف: انسخ `.env.example` إلى `.env` داخل `labs/` واكتب فيه `LLM_BASE_URL` و`LLM_API_KEY` و`LLM_MODEL`. دون ذلك لا يُستدعى أي نموذج. لا تُدخل في أي مساعد إلا ملفات المقرر الاصطناعية.

## المشروع الختامي

التعليمات والقوالب وبيانات الإصدار 2 في [`capstone/`](capstone/README.md). ليس للإصدار 2 حل منشور.

## للمدربين وللصيانة

- `prepare_data.py` يولّد بيانات الإصدار 1 (`data/`) ببذور ثابتة. بيانات المشروع الختامي في `capstone/data/` تُنشر ملفاتٍ جاهزة، ومولّدها عند المدربين.
- `_tools/py2nb.py` يولّد الدفاتر والحلول من المصادر في `_src/`. عدّل المصادر لا الدفاتر.
- `_tools/make_reference.py` يكتب النتائج المرجعية، و`_tools/make_results_r1.py` يكتب نتائج اليوم 4 المجمعة.
- `_tools/run_notebooks.py` يشغّل كل الدفاتر من أولها إلى آخرها، و`_tools/verify_planted.py` يتحقق من أن العيوب المزروعة موجودة في الوضعين.
- `_tools/teaching_examples.py` يحسب كل رقم في الشرائح لا يأتي من مختبر.
- مفتاح الإجابات والعيوب المزروعة في `solutions/answer_key.md`.

كل الأوامر تُشغَّل من داخل `labs/` بالصيغة `uv run python <الملف>`.
