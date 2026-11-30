# SPEC — RAG على 6 أبحاث NLP/DL (مشروع مادة)

> الهدف: سيستم بيجاوب أسئلة (عربي/إنجليزي) من 6 أبحاث مع ذكر المصدر، وكل قرار تصميم بيتقرر بأرقام.

## 1) الداتا
`data/papers/` (انقل `papers/` الحالية هنا أو اضبط المسار): attention, word2vec, seq2seq, distilling, adam, deepnets (PDF بطبقة نص). الصفحات: 15, 12, 9, 9, 15, 15.

## 2) المعمارية
**Ingestion (offline):** PDF → (parser) نص → chunking → embeddings (API) → Chroma + فهرس BM25. بالتوازي: صفحات الرسومات كصور → vision model (API) يكتب وصف → عبدالرحمن يراجع يدويًا → الوصف يتحفظ في ملف → يتقسم ويتفهرس كـ chunks موسومة `type=figure`.
**Query (online):** سؤال AR/EN → LangGraph Router (يحدد اللغة + النوع: نص / رسمة / مقارنة بين أبحاث) → Retriever (dense | bm25 | hybrid) top-k → Generator LLM (API) → إجابة + مصادر (اسم البحث + صفحة + مقتطف).
**واجهات:** Notebook للتجارب والجداول، وStreamlit بسيطة للـ demo.
Vector store = Chroma. LangGraph = Router بسيط فقط (2–3 nodes).

## 3) هيكل المشروع المقترح
```
src/ parsing.py chunking.py embed.py index.py retrieve.py router.py generate.py metrics.py evalset.py judge.py
notebooks/ experiments.ipynb
app/ streamlit_app.py
data/ papers/ cache/ figures/ figure_descriptions.json evalset.jsonl   (خارج git)
config.yaml  .env  .env.example  tests/
pyproject.toml  LICENSE  README.md  NOTICE.md
```
- `pyproject.toml`: اسم المشروع، نسخة Python، الـ dependencies بنسخها، إعدادات pytest. (ده بديل `requirements.txt` المتناثر وبيخلي التثبيت `pip install -e .`)
- `LICENSE`: ترخيص **الكود** بتاعك (المقترح MIT، قراره ليك).
- `NOTICE.md`: مصادر الأبحاث وتراخيصها (الأبحاث نفسها مش جزء من ترخيص الكود ومش بتتنشر): Deep nets for poets = CC BY 4.0، وباقي الأبحاث arXiv non-exclusive license. الرسومات اللي اتوصفت من Attention عليها إذن Google بإعادة الاستخدام الأكاديمي مع ذكر المصدر.
- `README.md`: الفكرة، طريقة التثبيت والتشغيل، ونتايج مختصرة.

## 4) المقاييس (تتنفذ في metrics.py وتتختبر بـ pytest)
لكل سؤال q: `rel` = مجموعة الـ chunks الصح، `ranked` = النتائج بالترتيب. k ∈ {1,3,5,10}، والنتيجة متوسط على الأسئلة.
- `Recall@k = |rel ∩ top_k| / |rel|`
- `RR = 1/rank` لأول chunk صح (0 لو مفيش في top-K)، و`MRR` = المتوسط
- `DCG@k = Σ_{i=1..k} rel_i / log2(i+1)`، `nDCG@k = DCG@k / IDCG@k` (rel ثنائي 0/1)
- `RRF(d) = Σ_r 1/(k0 + rank_r(d))` حيث r هما dense وbm25، و`k0 = 60` (قابل للتعديل)
- جودة الإجابة (LLM judge، موديل مختلف عن الـ generator لو أمكن): (أ) faithfulness: هل كل ادعاء في الإجابة مدعوم بالـ chunks؟ (ب) correctness مقارنة بإجابة مرجعية. درجات 0–1. عبدالرحمن يراجع عينة ~10 إجابات يدويًا ويتحسب الاتفاق مع الـ judge.
- الدلالة: paired bootstrap (مثلاً 10,000 إعادة سحب) على الأسئلة لفاصل ثقة 95% لفرق أي إعدادين.

## 5) أسئلة التقييم (`evalset.jsonl`)
حوالي 60 سؤال. Claude Code يسوّد بالتعاون مع عبدالرحمن، وعبدالرحمن يراجع كل سؤال. السطر:
`{id, question, lang: ar|en, qtype: text|table|equation|figure, papers: [..], evidence: [{paper, page, text}], reference_answer}`
- التوزيع: نص / جدول / معادلة / رسمة × عربي / إنجليزي، وفيه أسئلة بتحتاج أكتر من بحث.
- `evidence.text` مقتطف حرفي من البحث (بعد تنظيف بسيط). **الـ ground truth مستقل عن الـ parser وحجم الـ chunk:** الـ chunk يتحسب relevant لو غطّى ≥ نسبة من نص الدليل بمطابقة تقريبية (fuzzy، مثلاً rapidfuzz على نص منظّف)؛ ابدأ بـ 50% وافحص يدويًا على عينة قبل الاعتماد. الأسئلة العربية أدلتها من النص الإنجليزي؛ الإجابة المرجعية بالعربي.
- أسئلة الرسمة: الدليل = وصف الرسمة المراجَع + رقم الصفحة.

## 6) شبكة التجارب
- **Parsers (نصية فقط، بدون OCR):** pypdf, pdfplumber, PyMuPDF. تنضيف موحد بعدها.
- **Chunking (5):** (128، 10%)، (256، 10%)، (512، 10%)، (512، 20%)، (1024، 20%) بالتوكن.
- **Retrievers (3):** dense, bm25, hybrid-RRF.
- **الرسومات:** مع وصف الرسومات / بدونه.
- المجموع 3×5×3×2 = 90 إعداد retrieval × ~60 سؤال. الـ embeddings تتحسب مرة لكل (parser, chunking, figures) وتتخزن في cache.
- **جودة الإجابة:** على أحسن 3–5 إعدادات بس (حسب nDCG@5 وRecall@5).
- **تجربة اختيارية:** ترجمة السؤال العربي للإنجليزي قبل البحث مقابل البحث المباشر.
- Embedding model لازم يدعم العربي: المرشح Qwen3-Embedding (الحجم الصغير مبدئيًا). اتأكد من توفره وسعره وقت التنفيذ، وقارن بموديل ثاني لو الميزانية سمحت.
- مخرجات: جداول (إعداد × مقياس)، رسومات بيانية، وفواصل الثقة، محفوظة في notebook وCSV.

## 7) الرسومات (Figures)
أبسط حل: نرندر صفحات الرسومات كصور (PyMuPDF) ونبعتها لـ vision model عبر API (`image_url` base64) بـ prompt ثابت يطلب: نوع الرسمة، العناصر والتسميات، والفكرة الأساسية، بالإنجليزي. تتحفظ في `figure_descriptions.json` مع (paper, page, figure_id). **عبدالرحمن يراجع كل وصف يدويًا** قبل الفهرسة. ده الحل المبدئي ولسه ما اتجرّبش، فجرّبه على بحث واحد الأول.

## 8) المراحل (اشتغل بالترتيب، وقف بعد كل واحدة)
1. إعداد المشروع: venv، `pyproject.toml`، `LICENSE`، `NOTICE.md`، `README.md`، `.env.example`، `.gitignore`، `config.yaml`، فحص إن المفتاح بيتقرأ من البيئة (من غير ما يتطبع).
2. الـ parsing: 3 parsers + تنظيف، وعرض عينة من كل واحد جنب بعض.
3. الـ chunking: 5 إعدادات، مع حفظ (paper, page) لكل chunk.
4. `metrics.py` + اختبارات pytest بأمثلة بإيد (Recall/MRR/nDCG/RRF).
5. الـ embeddings + Chroma + BM25 + الـ 3 retrievers + cache.
6. الرسومات: وصف + مراجعة + فهرسة.
7. أسئلة التقييم: التسويد والمراجعة وفحص الـ ground truth.
8. تشغيل الشبكة (بعد تقدير التكلفة وموافقة عبدالرحمن) + الجداول + bootstrap.
9. الـ Router (LangGraph) + الـ Generator + الـ judge + تقييم أفضل الإعدادات.
10. Streamlit demo.
11. ملخص النتائج وslides outline للـ presentation.
**Stretch:** 20–30 سؤال عربي على لائحة الكلية (بعد ما الأساسي يتقاس).

## 9) تسليمات
كود + notebook بنتايج + demo + presentation. كل جزء لازم عبدالرحمن يقدر يشرحه.

## 10) نطاق التسليم (deadline بكرة) — ده اللي يتنفذ دلوقتي، وبيعدّل أي حاجة فوق تتعارض معاه
الدكتور يهمه إن المشروع **شغال** وإن عبدالرحمن **يشرح الخوارزمية والماث**. فالأولوية: بساطة ووضوح، مش عدد الميزات.
**داخل التسليم:**
- كل الحسابات الأساسية **مكتوبة بإيد من الصفر بكود طويل وواضح** (loops صريحة، أسماء مفهومة، تعليق على كل خطوة، من غير comprehensions أو one-liners): chunking، cosine similarity، **BM25** (المعادلة كاملة: IDF و k1 و b)، **RRF**، Recall@k، MRR، nDCG@k. ممنوع استخدام مكتبة جاهزة لأي منهم (مسموح numpy للضرب والجمع بس). اختبر كل واحد بمثال صغير بإيد في `tests/`.
- parser واحد أو اتنين (PyMuPDF + pypdf) بدل التلاتة لو الوقت ضاق.
- Chunking: 3 إعدادات على الأقل (الـ 5 لو الوقت سمح).
- Retrievers: dense و BM25 و hybrid-RRF.
- Embeddings عبر API (مع cache) و Chroma أو numpy بسيط لو Chroma عملت مشاكل. الأفضل **numpy بسيط للـ dense search** عشان الشرح أسهل، وChroma اختياري.
- التقييم: ~40 سؤال، جدول نتايج (إعداد × Recall@k/MRR/nDCG).
- Generator (LLM عبر API) يجاوب من الـ top-k مع المصادر، ومعاه Streamlit بسيطة. الـ Router: دالة بسيطة تحدد اللغة، وLangGraph اختياري لو فيه وقت.
**مؤجل (يتذكر في README كـ "future work"):** الرسومات، LLM judge، bootstrap، تجربة الترجمة، وPydantic/abstractions زيادة.
**الشرح:** بعد كل مرحلة، `docs/EXPLAIN_<stage>.md` من صفحة واحدة بالعربي المصري البسيط: الفكرة، المعادلة، مثال بالأرقام، وإزاي الكود بيطبقها.

## 11) قرار الـ embeddings (2026-11-30، نهائي)
- **موديلات embeddings مجانية مفتوحة من Hugging Face، بتشتغل محليًا على الـ CPU** بمكتبة `sentence-transformers`. مفيش API ولا rate limit ولا تكلفة.
- الموديل الأساسي: `intfloat/multilingual-e5-small` (صغير وسريع ويدعم العربي). **لازم** نضيف `"query: "` قبل السؤال و`"passage: "` قبل الـ chunk.
- موديل مقارنة: `BAAI/bge-m3` (أكبر وأقوى، أبطأ على الـ CPU). نقارن الاتنين على الأسئلة كلها وعلى العربي لوحده، والمقارنة دي تتعرض في النتايج.
- `normalize_embeddings=True`، والـ embeddings تتخزن cache على القرص (`.npy`) لكل (parser, chunking, model) عشان متتحسبش تاني.
- `EMBED_MODEL` في `.env`/`config.yaml` بقى اسم موديل Hugging Face مش API.
- الـ chat model (كتابة الإجابة) بس هو اللي عبر الـ API.
