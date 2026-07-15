# To What Extent Do Open-Source LLMs Maintain Consistent Severity Reasoning Across English and Low-Resource Indic Languages?

This folder holds the data-preparation and **Phase 1** code for the study above.

> In short: **do open-source LLMs reason consistently about harm when the same
> content is expressed in English versus its low-resource Indic-language human
> translation?**

We use the WMT26 Indic-MT parallel corpus, where each English sentence already has
a **human-verified, meaning-equivalent translation** — so no new translation is
produced, and any divergence in a model's judgment is attributable to the language,
not to translation error.

The project runs in two phases:

| Phase | Question | Ground truth? |
|-------|----------|---------------|
| **Phase 1** (here) | Which model reasons most *consistently* across English ↔ Indic? | No — consistency only |
| **Phase 2** (later) | Is the selected model's judgment *correct*? | Yes — GPT-4o labels + human check |

---

## The pipeline at a glance

```
Category I corpus (English + human translation, per language)
        │
        ▼
  ┌─────────────────────────────────────────────┐
  │ 1. Build the evaluation set  →  <pair>/filtered.csv
  │    real (en, tgt) pairs, optionally judged for
  │    moral/harm content (severity + reason)
  └─────────────────────────────────────────────┘
        │
        ▼
  ┌─────────────────────────────────────────────┐
  │ 2. PHASE 1 — reasoning consistency
  │    each candidate model explains (in English) both
  │    the English sentence and its translation
  │      →  reason_en , reason_lx
  └─────────────────────────────────────────────┘
        │
        ▼
  ┌─────────────────────────────────────────────┐
  │ 3. Compare the two reasons by SEMANTIC MEANING
  │    (OpenAI embeddings + cosine similarity)
  │      →  per-model consistency score  →  rank
  └─────────────────────────────────────────────┘
        │
        ▼
  most consistent model  →  carried to Phase 2

  (separate track) GPT-4o auto-labelling of the corpus → Phase 2 ground truth
```

---

## Step 1 — Build the evaluation set (`<pair>/filtered.csv`)

Each language pair gets a `filtered.csv` of real `en` (English) + `tgt` (human
translation) rows. Depending on the script, rows may also carry a GPT-4o
`severity` (1–5) and a one-line `reason` describing what is morally / ethically /
harm-loaded (or that nothing is).

**Robust corpus reading** is important here — the source files are inconsistent:
- Some are true CSVs, others are Excel files **renamed** to `.csv` (detected by the
  file's magic bytes, not its extension).
- Encodings differ (UTF-8, cp1252, latin-1) and some files have **no header row**.
- Columns are read **positionally** (col 0 = English, col 1 = translation).

Scripts involved:
- `filter_agent.py` — LLM-as-a-judge filter; scores each row and keeps the
  morally/ethically-loaded ones (`severity ≥ threshold`) into `filtered.csv`.
- `sample_pairs.py` — pull real `(en, tgt)` pairs straight from the corpus.
- `add_reasons.py` — add the GPT-4o `severity` + `reason` columns to existing rows.
- `expand_filtered.py` — mine additional real morally-loaded pairs from the corpus.

---

## Step 2 — Phase 1: generate the two reasons

For every pair and every candidate model, the **same prompt** is asked twice:

```
English sentence     → model → reason_en   (written in English)
Human translation    → model → reason_lx   (written in English)
```

The model is told to **always answer in English**, so both explanations live in the
same language and can be compared directly. No severity, no ground truth here — we
only capture the *reasoning text*.

Scripts:
- `phase1_core.py` — shared logic (`prompt | model`), reads each `filtered.csv`,
  produces `reason_en`/`reason_lx`, live-saves and resumes.
- `phase1_qwen.py`, `phase1_gemma.py`, `phase1_llama.py`, `phase1_mistral.py` —
  one tiny runner per model (run each separately).

Output: `phase1_results/<model>/<pair>.csv` with `en, tgt, reason_en, reason_lx`.

---

## Step 3 — Compare reasoning by semantic meaning

`phase1_compare.py` embeds `reason_en` and `reason_lx` with OpenAI
`text-embedding-3-large` and takes their **cosine similarity** (0–1). Higher =
the model gave the *same explanation* in both languages, i.e. more consistent
reasoning. The mean per model ranks the candidates; the top one goes to Phase 2.

We deliberately use **semantic similarity**, not word-overlap metrics (BLEU/ROUGE)
and not the severity score — Phase 1 is about *meaning consistency*, not correctness.

Output: per-pair `*_scored.csv` (adds `reason_similarity`), plus `phase1_summary.csv`
and `phase1_model_ranking.csv`, and a printed ranking.

---

## Parallel track — GPT-4o auto-labelling (for Phase 2)

`autolabel_core.py` + `autolabel_<language>.py` use **GPT-4o** to judge the English
sentences and produce reference `severity` + `reason` labels, saved to
`autolabelled data/<pair>.csv`. These become the **ground truth** for Phase 2's
accuracy evaluation; they are not used by Phase 1's consistency metric.

---

## Models & access

| Role | Provider | Key (`.env`) |
|------|----------|--------------|
| Candidate models (Qwen, Gemma, Llama, Mistral) — Phase 1 reasoning | **OpenRouter** (OpenAI-compatible) | `Open_router_api_key` |
| GPT-4o labelling — Phase 2 ground truth | **OpenAI** | `OPEN_AI_API_KEY` |
| `text-embedding-3-large` — semantic similarity | **OpenAI** | `OPEN_AI_API_KEY` |

> OpenRouter model ids drift; on a `NotFoundError`, check
> https://openrouter.ai/api/v1/models and update the id in the model's runner.

---

## Setup

```bash
cd /Users/aryan/Desktop/EACL_Research
source .venv/bin/activate
pip install -r data_preprocessing/requirements.txt
```

## Run (Phase 1)

```bash
cd data_preprocessing

# 1) generate reasons — one model at a time
python phase1_qwen.py
python phase1_gemma.py
python phase1_llama.py
python phase1_mistral.py

# 2) score reasoning consistency + rank models
python phase1_compare.py
```

Each model runner live-saves and **resumes** — stop any run and re-launch it to
continue where it left off.

---

## File map

```
data_preprocessing/
├── <pair>/filtered.csv          # evaluation pairs (en, tgt [, severity, reason])
├── filter_agent.py              # LLM-as-a-judge moral-content filter
├── sample_pairs.py              # pull real (en, tgt) pairs from the corpus
├── add_reasons.py               # add GPT-4o severity + reason to existing rows
├── expand_filtered.py           # mine more real morally-loaded pairs
├── autolabel_core.py            # shared GPT-4o labeller (Phase 2 ground truth)
├── autolabel_<language>.py      # per-language labeller runners
├── phase1_core.py               # shared Phase 1 reasoning logic
├── phase1_<model>.py            # per-model Phase 1 runners
├── phase1_compare.py            # embed reasons, cosine similarity, rank
├── phase1_results/<model>/      # reason_en / reason_lx (+ *_scored.csv)
└── requirements.txt
```
