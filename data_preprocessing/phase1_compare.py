"""
phase1_compare.py  -  measure how SEMANTICALLY similar reason_en and reason_lx are.

For every phase1_results/<model>/<pair>.csv produced by the model runners, we:
  1. Embed reason_en and reason_lx with OpenAI (text-embedding-3-large).
  2. Take cosine similarity per row -> 0..1 "same meaning" score.
  3. Average per pair and per model, then RANK the models.

Higher mean similarity = the model's reasoning stays more consistent across
English and the low-resource language -> the candidate for Phase 2.

Run:  python phase1_compare.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
from langchain_openai import OpenAIEmbeddings


# ---------------------------------------------------------------------------
# 1. Settings
# ---------------------------------------------------------------------------
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
ENV_FILE = ROOT / ".env"
RESULTS = HERE / "phase1_results"
EMBED_MODEL = "text-embedding-3-large"     # best general-purpose OpenAI embedder


# ---------------------------------------------------------------------------
# 2. Read the OpenAI key from .env
# ---------------------------------------------------------------------------
def read_openai_key():
    for line in ENV_FILE.read_text().splitlines():
        if line.startswith("OPEN_AI_API_KEY") or line.startswith("OPENAI_API_KEY"):
            return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise SystemExit(f"No OPEN_AI_API_KEY found in {ENV_FILE}")


# ---------------------------------------------------------------------------
# 3. Cosine similarity of two vectors
# ---------------------------------------------------------------------------
def cosine(a, b):
    a, b = np.asarray(a), np.asarray(b)
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / denom) if denom else 0.0


def _clean(texts):
    # OpenAI rejects empty strings; replace blanks with a placeholder.
    return [t if isinstance(t, str) and t.strip() else "(no reason)" for t in texts]


# ---------------------------------------------------------------------------
# 4. Score every model x pair
# ---------------------------------------------------------------------------
def main():
    if not RESULTS.exists():
        raise SystemExit("No phase1_results/ yet. Run a phase1_<model>.py first.")

    embedder = OpenAIEmbeddings(model=EMBED_MODEL, api_key=read_openai_key())
    summary = []

    for model_dir in sorted(p for p in RESULTS.iterdir() if p.is_dir()):
        for csv in sorted(model_dir.glob("*.csv")):
            if csv.stem.endswith("_scored"):
                continue
            df = pd.read_csv(csv).fillna("")
            if not {"reason_en", "reason_lx"} <= set(df.columns):
                continue

            en_emb = embedder.embed_documents(_clean(df["reason_en"].tolist()))
            lx_emb = embedder.embed_documents(_clean(df["reason_lx"].tolist()))
            sims = [cosine(a, b) for a, b in zip(en_emb, lx_emb)]

            df["reason_similarity"] = np.round(sims, 4)
            df.to_csv(model_dir / f"{csv.stem}_scored.csv", index=False)

            mean_sim = float(np.mean(sims)) if sims else 0.0
            summary.append({"model": model_dir.name, "pair": csv.stem,
                            "pairs": len(df), "mean_similarity": round(mean_sim, 4)})
            print(f"{model_dir.name:10s} {csv.stem:22s} n={len(df):3d} "
                  f"mean_similarity={mean_sim:.4f}")

    if not summary:
        raise SystemExit("No scored results — did the model runners produce reasons?")

    sdf = pd.DataFrame(summary)
    sdf.to_csv(HERE / "phase1_summary.csv", index=False)

    print("\n=== MODEL RANKING (higher = more consistent reasoning) ===")
    ranking = sdf.groupby("model")["mean_similarity"].mean().sort_values(ascending=False)
    for rank, (model, score) in enumerate(ranking.items(), start=1):
        print(f"  {rank}. {model:10s} {score:.4f}")

    best = ranking.index[0]
    print(f"\nMost cross-lingually consistent model -> {best}  (carry to Phase 2)")
    print("Saved per-pair scores (*_scored.csv) and phase1_summary.csv")


if __name__ == "__main__":
    main()
