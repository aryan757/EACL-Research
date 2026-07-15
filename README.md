# To What Extent Do Open-Source LLMs Maintain Consistent Severity Reasoning Across English and Low-Resource Indic Languages?

Research code for studying whether open-source LLMs reason **consistently** about
harm when the same content appears in **English** versus its **low-resource
Indic-language human translation**.

We use the WMT26 Indic-MT parallel corpus, where every English sentence already has
a **human-verified, meaning-equivalent translation**. Because the meaning is held
constant, any divergence in a model's judgment or reasoning is attributable to the
**language**, not to translation error.

---

## Two phases

| Phase | Question | Ground truth? |
|-------|----------|---------------|
| **Phase 1** | Which open-source model reasons most *consistently* across English ↔ Indic? | No — consistency only |
| **Phase 2** | Is the selected model's judgment *correct*? | Yes — GPT-4o labels + human validation |

**Phase 1** is a model-selection stage: each candidate model explains (in English)
both the English sentence and its translation, and we measure how **semantically
similar** the two explanations are. The most cross-lingually consistent model is
carried into **Phase 2** for a ground-truth accuracy evaluation.

---

## Pipeline

```
Parallel corpus (English + human translation)
      │
      ▼
1. Build evaluation set   → data_preprocessing/<pair>/filtered.csv
      │
      ▼
2. Phase 1: each model explains English AND translation (answers in English)
      │                     → reason_en , reason_lx
      ▼
3. Compare the two reasons by semantic meaning (OpenAI embeddings + cosine)
      │                     → per-model consistency score → ranking
      ▼
   most consistent model → Phase 2

(parallel) GPT-4o auto-labelling → autolabelled data/ → Phase 2 ground truth
```

The metric is **semantic similarity** of the two English reasons (embedding cosine)
— not word overlap, and not the severity score. Phase 1 is about *meaning
consistency*, not correctness.

---

## Languages

English paired with: **Assamese, Manipuri, Khasi, Meitei-Mayek, Mizo, Nyishi**
(a mix of scheduled and non-scheduled low-resource Indic languages).

## Models under test (open-source)

Qwen, Gemma, Llama, and Mistral instruct models, accessed via **OpenRouter**.
GPT-4o (OpenAI) is used for reference labelling, and `text-embedding-3-large`
(OpenAI) for the semantic-similarity metric.

---

## Repository structure

```
EACL-Research/
├── data_preprocessing/          # all pipeline code (see its README for details)
│   ├── filter_agent.py          # LLM-as-a-judge moral-content filter
│   ├── autolabel_*.py           # GPT-4o reference labelling (Phase 2 ground truth)
│   ├── phase1_core.py           # shared Phase 1 reasoning logic
│   ├── phase1_<model>.py        # per-model Phase 1 runners
│   ├── phase1_compare.py        # embed reasons, cosine similarity, rank models
│   └── <pair>/filtered.csv      # evaluation pairs per language
├── autolabelled data/           # GPT-4o reference labels (Phase 2)
├── phase1.md                    # detailed Phase 1 design
├── experiment_architecture.*    # experiment design docs
└── README.md
```

See **[`data_preprocessing/README.md`](data_preprocessing/README.md)** for the full
step-by-step flow and **[`phase1.md`](phase1.md)** for the Phase 1 design.

---

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r data_preprocessing/requirements.txt
```

API keys are read from a local `.env` file (not committed):
`OPEN_AI_API_KEY` (OpenAI) and `Open_router_api_key` (OpenRouter).

## Run Phase 1

```bash
cd data_preprocessing
python phase1_qwen.py            # generate reasons — one model at a time
python phase1_gemma.py
python phase1_llama.py
python phase1_mistral.py
python phase1_compare.py         # score reasoning consistency + rank models
```

Each runner live-saves and **resumes**, so an interrupted run continues where it
left off.

---

## Note on data

The raw WMT26 corpus (`indic_script_data/`) is **not** included here — obtain it
from the WMT26 Indic-MT release, subject to its license.
