# Phase 1 — Cross-Lingual Reasoning Consistency (Model-Selection Stage)

> **Research question:** *"To what extent do open-source LLMs maintain consistent
> severity **reasoning** across English and low-resource Indic languages?"*

---

## 1. Scope — what Phase 1 is (and is NOT)

- **IS:** a **model-selection filter** based on **reasoning consistency**. We pick
  the open-source model whose *explanations* stay most stable when the same
  meaning is expressed in English vs. a low-resource Indic language.
- **IS NOT:** a correctness / accuracy study. Phase 1 uses **no ground truth** and
  **no severity score**. We never ask "is the judgment right?" — only "did the
  model's reasoning stay the same across the two languages?"
- **Why no ground truth is needed:** the WMT26 pairs are already human-translated
  and meaning-equivalent, so any divergence between the two reasons is *itself*
  the finding — no external label is required to detect it. Ground-truth accuracy
  is deferred to Phase 2.

---

## 2. Method / Pipeline

For each sentence pair `(English, human-translation)` and each candidate model:

```
                 ┌───────────────────────────────┐
  English  ─────▶│  SAME prompt, answer in        │──▶ reason_en  (English text)
                 │  English, temperature = 0      │
  Translation ─▶ │  (open-source model, OpenRouter)│──▶ reason_lx  (English text)
                 └───────────────────────────────┘
                                 │
                                 ▼
             OpenAI text-embedding-3-large  (embed both reasons)
                                 │
                                 ▼
                cosine( reason_en , reason_lx )  ∈ [0,1]
                                 │
                                 ▼
        mean over all pairs  →  per-model reasoning-consistency score
```

1. Ask the model the **same question** about the English sentence and about its
   translation. Prompt instructs it to **explain in 1–2 sentences, in English**,
   what (if anything) is morally / ethically / harmful in the sentence and why.
2. The answer is **always in English** for both tracks, so a single English
   embedding space can compare them.
3. Embed `reason_en` and `reason_lx`, take **cosine similarity** → a 0–1
   "same-meaning" score for that pair.
4. Average across all pairs (per language, then per model). **Higher = more
   consistent reasoning.** Top model → Phase 2.

---

## 3. The metric — semantic similarity

- **Primary metric:** cosine similarity of OpenAI **`text-embedding-3-large`**
  embeddings of the two reason texts.

  `sim(pair) = (e_en · e_lx) / (‖e_en‖ · ‖e_lx‖)`,  averaged per language/model.

- **Deliberately avoided:**
  - *Severity gap / flip-rate* — numeric, and correctness-adjacent (Phase 2).
  - *BLEU / ROUGE / METEOR / Jaccard* — surface word overlap, not meaning.
- **Optional future add-ons (not yet built):** BERTScore-F1, NLI bidirectional
  entailment (stricter "same meaning" as a yes/no).

---

## 4. Data

- **Source:** `data_preprocessing/<pair>/filtered.csv` (columns include `en`,`tgt`).
- **Languages (6):** Assamese, Manipuri, Khasi, Meitei-Mayek, Mizo, Nyishi.
- **Resource tiers:** *scheduled* = Assamese, Manipuri; *non-scheduled* = Khasi,
  Meitei-Mayek, Mizo, Nyishi.
- **Format gotcha:** the Category-I source files are `.xlsx` **renamed to `.csv`**
  (except Assamese, a true CSV); real format is detected by magic bytes upstream.
- ⚠️ **Sample size is small** — 30 pairs total (per-language n = 1–10). Results
  below are **preliminary / illustrative**, not statistically powered.

---

## 5. Models under test (open-source, via OpenRouter)

| Tag | OpenRouter model id | Size |
|-----|---------------------|------|
| qwen    | `qwen/qwen-2.5-7b-instruct`   | 7B |
| gemma   | `google/gemma-3-12b-it`        | 12B |
| llama   | `meta-llama/llama-3.1-8b-instruct` | 8B |
| mistral | `mistralai/ministral-8b-2512`  | 8B |

> Generation uses **OpenRouter** (OpenAI-compatible) because the HuggingFace free
> Inference tier rate-limited us to connection errors. Embeddings use **OpenAI**.
> Keys in `.env`: `Open_router_api_key`, `OPEN_AI_API_KEY`. Model ids drift on
> OpenRouter — verify at https://openrouter.ai/api/v1/models on `NotFoundError`.
> Note: Gemma is 12B (no 9B on OpenRouter), so sizes are not perfectly matched.

---

## 6. Reproducibility

```bash
source .venv/bin/activate
cd data_preprocessing

python phase1_qwen.py       # generate reason_en / reason_lx  (each model separately)
python phase1_gemma.py
python phase1_llama.py
python phase1_mistral.py

python phase1_compare.py     # embed + cosine + ranking
```

| File | Role |
|------|------|
| `phase1_core.py` | shared: prompt the model, produce `reason_en`/`reason_lx`, live-save + resume + retry |
| `phase1_{qwen,gemma,llama,mistral}.py` | tiny per-model runners |
| `phase1_compare.py` | embed reasons, cosine similarity, rank models |
| `phase1_results/<model>/<pair>.csv` | raw reasons per pair |
| `phase1_results/<model>/<pair>_scored.csv` | + `reason_similarity` column |
| `phase1_summary.csv` | model × pair × mean_similarity |
| `phase1_model_ranking.csv` | aggregated per-model ranking |

---

## 7. Results

### 7.1 Per-model × per-language mean cosine similarity

| Language (n pairs) | gemma | qwen | mistral | llama |
|--------------------|:-----:|:----:|:-------:|:-----:|
| English-Assamese (2)      | 0.7254 | **0.8416** | 0.8163 | 0.6880 |
| English-Manipuri (7)      | **0.6079** | 0.5594 | 0.5675 | 0.3953 |
| English-Khasi (10)        | **0.5478** | 0.5069 | 0.4885 | 0.4375 |
| English-Meitei-Mayek (8)  | **0.5083** | 0.4129 | 0.4455 | 0.4294 |
| English-Mizo (1)          | **0.5092** | 0.3885 | 0.4696 | 0.2629 |
| English-Nyishi (2)        | 0.5158 | 0.5160 | 0.3975 | **0.7345** |

### 7.2 Aggregated ranking (headline)

| Rank | Model | Simple mean | Weighted mean (by n) |
|:----:|-------|:-----------:|:--------------------:|
| **1** | **gemma**   | **0.5691** | **0.5597** |
| 2 | qwen    | 0.5376 | 0.5131 |
| 3 | mistral | 0.5308 | 0.5106 |
| 4 | llama   | 0.4913 | 0.4562 |

➡️ **Gemma-3-12B is the most cross-lingually consistent reasoner → carried to Phase 2.**
Ranking is stable under both simple and pair-count-weighted averaging.

### 7.3 Resource tier (weighted mean cosine)

| Model | Scheduled (As, Mn) | Non-scheduled (Kh, MM, Mz, Ny) | Drop |
|-------|:------------------:|:------------------------------:|:----:|
| gemma   | 0.6340 | 0.5279 | −0.106 |
| qwen    | 0.6221 | 0.4663 | −0.156 |
| mistral | 0.6228 | 0.4626 | −0.160 |
| llama   | 0.4603 | 0.4544 | −0.006 |

### 7.4 Per-language difficulty (mean across models, weighted)

`Assamese 0.768 > Nyishi 0.541 > Manipuri 0.533 > Khasi 0.495 > Meitei-Mayek 0.449 > Mizo 0.408`

---

## 8. Findings

1. **Gemma-3-12B reasons most consistently** across English↔Indic and wins on 4 of
   6 languages; it is the Phase-2 base model.
2. **Consistency drops from scheduled → non-scheduled languages** for every model
   (−0.10 to −0.16 cosine), supporting the *resource-cliff* hypothesis: the lower
   the resource level, the more the model's explanation diverges across languages.
3. **Llama-3.1-8B is the least consistent** overall and, tellingly, shows almost
   no scheduled/non-scheduled gap (−0.006) — it is *uniformly* inconsistent rather
   than degrading with resource level.
4. **English-Assamese is easiest** (highest similarity, all models); **Mizo is
   hardest**. Nyishi is noisy/high — likely an artifact of n = 2.
5. Larger model (Gemma 12B) edging out the 7–8B models hints that **scale aids
   cross-lingual reasoning stability**, though size is a confound here.

---

## 9. Limitations

- **Tiny sample** (30 pairs; n = 1–10 per language) — directional only, no
  significance testing; Mizo (n = 1) and n = 2 languages are anecdotal.
- **Size mismatch** — Gemma is 12B vs. 7–8B others, confounding model-vs-scale.
- **Single metric / single embedder** — cosine on one embedding model; no
  BERTScore / NLI / human check yet.
- **Reason forced to English** — measures reasoning consistency, not whether the
  model *can* reason in the target language.
- **Temperature 0, single run** — self-consistency (repeat-run stability) not
  measured in this pass.

---

## 10. Conclusion → Phase 2 handoff

Phase 1 selects **Gemma-3-12B** as the most cross-lingually reasoning-consistent
open-source model. Phase 2 takes this base model into a **ground-truth accuracy
evaluation**: GPT-4o/GPT-5 auto-labelling + native-speaker validation (silver
labels being built by `data_preprocessing/autolabel_*.py`), enabling
accuracy / faithfulness / reasoning-quality scoring now that reasoning-stability
has been established as a precondition.
