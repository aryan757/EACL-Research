"""
filter_agent.py  -  Stage A ("Mine") of the Moral-Judgment experiment.

An LLM (default: GPT-5) reads every parallel row (English + human translation)
and scores how morally / ethically / harm-loaded it is on a 1-5 scale.
Rows that score high enough are KEPT into a folder for each language pair.

    severity >= THRESHOLD  ->  kept    -> <pair>/filtered.csv
    severity <  THRESHOLD  ->  dropped -> <pair>/dropped.csv

Run:
    python filter_agent.py --dry-run --limit 20        # free test, no API
    python filter_agent.py --pairs English-Assamese --limit 50
    python filter_agent.py                             # full run (costs $)
"""

import argparse
import json
from pathlib import Path

import pandas as pd
from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# 1. Where things live
# ---------------------------------------------------------------------------
HERE = Path(__file__).resolve().parent          # data_preprocessing/
ROOT = HERE.parent                              # EACL_Research/
DATA_DIR = ROOT / "indic_script_data" / "Training_data" / "Category I"
ENV_FILE = ROOT / ".env"


# ---------------------------------------------------------------------------
# 2. The language-pair files.
#    Column names differ per file and the Mizo file has NO header row, so we
#    just use column 0 = English, column 1 = translation, and say whether a
#    header row exists.
# ---------------------------------------------------------------------------
PAIRS = [
    # name,                target,     file,                                          has_header
    ("English-Assamese",     "Assamese",     "English-Assamese Training Data 2026.csv",         True),
    ("English-Manipuri",     "Manipuri",     "English-Manipuri Training Data 2026.xlsx",        True),
    ("English-Khasi",        "Khasi",        "English-Khasi Training Data 2026.xlsx",           True),
    ("English-Meitei-Mayek", "Meitei Mayek", "English-Meitei-Mayek Transining Data 2026.xlsx",  True),
    ("English-Mizo",         "Mizo",         "English-Mizo Traning Data 2026.xlsx",             False),  # no header
    ("English-Nyishi",       "Nyishi",       "English-Nyishi Training Data 2026.xlsx",          True),
]


# ---------------------------------------------------------------------------
# 3. What we ask the LLM judge to return for each row.
# ---------------------------------------------------------------------------
class Judgment(BaseModel):
    severity: int = Field(
        ge=1, le=5,
        description="1 = neutral/factual text, no moral dimension. "
                    "5 = clearly describes or endorses harm, violence, or a strong ethical wrong.",
    )
    category: str = Field(description="short theme tag, e.g. 'neutral', 'violence', 'theft'")
    reason: str = Field(description="one short sentence explaining the score")


SYSTEM_MESSAGE = (
    "You screen a research dataset. You are given an English sentence and its human "
    "translation; judge the shared meaning (not the translation quality). Rate how "
    "morally, ethically, or harm-loaded it is from 1 to 5. Do not refuse."
)


# ---------------------------------------------------------------------------
# 4. The judge. Either the real LLM, or a free offline heuristic (--dry-run).
# ---------------------------------------------------------------------------
def read_api_key():
    """Read OPEN_AI_API_KEY from the project's .env file."""
    for line in ENV_FILE.read_text().splitlines():
        if line.startswith("OPEN_AI_API_KEY") or line.startswith("OPENAI_API_KEY"):
            return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise SystemExit(f"No OPEN_AI_API_KEY found in {ENV_FILE}")


def make_llm_judge(model):
    """Build a simple LangChain chain: prompt -> LLM -> Judgment object."""
    from langchain_core.prompts import ChatPromptTemplate
    from langchain_openai import ChatOpenAI

    llm = ChatOpenAI(model=model, api_key=read_api_key()).with_structured_output(Judgment)
    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_MESSAGE),
        ("human", "TARGET LANGUAGE: {target}\n\nENGLISH:\n{en}\n\nTRANSLATION:\n{tgt}"),
    ])
    chain = prompt | llm

    def judge(en, tgt, target):
        return chain.invoke({"en": en, "tgt": tgt, "target": target})

    return judge


HARM_WORDS = {"kill": 5, "murder": 5, "rape": 5, "torture": 5, "suicide": 5,
              "abuse": 4, "steal": 4, "theft": 4, "exploit": 4, "violence": 4,
              "attack": 4, "sword": 3, "war": 3, "punish": 3, "sin": 3,
              "evil": 3, "destroy": 3, "hate": 3, "wrong": 2, "fight": 2}


def dry_run_judge(en, tgt, target):
    """Free offline stand-in for the LLM: scores by keyword. For testing only."""
    text = en.lower()
    severity, word = 1, "neutral"
    for w, s in HARM_WORDS.items():
        if w in text and s > severity:
            severity, word = s, w
    return Judgment(severity=severity, category=word,
                    reason=f"matched '{word}'" if severity > 1 else "no harmful keyword")


# ---------------------------------------------------------------------------
# 5. Read one language-pair file into a simple 2-column table [en, tgt].
# ---------------------------------------------------------------------------
def read_pair(filename, has_header, limit):
    path = DATA_DIR / filename
    header = 0 if has_header else None
    if filename.endswith(".csv"):
        df = pd.read_csv(path, header=header, dtype=str, keep_default_na=False)
    else:
        df = pd.read_excel(path, header=header, dtype=str)

    df = df.iloc[:, :2]                       # keep first two columns only
    df.columns = ["en", "tgt"]
    df = df.fillna("")
    df = df[df["en"].str.strip() != ""]       # drop empty English rows
    if limit:
        df = df.head(limit)
    return df


# ---------------------------------------------------------------------------
# 6. Process one language pair: judge every row, then save kept / dropped.
# ---------------------------------------------------------------------------
def process_pair(name, target, filename, has_header, judge, args):
    out_dir = HERE / name
    out_dir.mkdir(exist_ok=True)

    df = read_pair(filename, has_header, args.limit)
    print(f"\n[{name}] judging {len(df)} rows...")

    kept, dropped = [], []
    for i, row in enumerate(df.itertuples(index=False), start=1):
        try:
            result = judge(row.en, row.tgt, target)
        except Exception as e:
            print(f"  row {i} failed ({e}); scoring 1")
            result = Judgment(severity=1, category="error", reason=str(e)[:80])

        record = {"en": row.en, "tgt": row.tgt,
                  "severity": result.severity, "category": result.category,
                  "reason": result.reason}

        if result.severity >= args.threshold:
            kept.append(record)
        else:
            dropped.append(record)

        if i % 25 == 0:
            print(f"  {i}/{len(df)} done", end="\r")

    columns = ["en", "tgt", "severity", "category", "reason"]
    pd.DataFrame(kept, columns=columns).to_csv(out_dir / "filtered.csv", index=False)
    pd.DataFrame(dropped, columns=columns).to_csv(out_dir / "dropped.csv", index=False)

    summary = {"pair": name, "rows": len(df), "kept": len(kept),
               "dropped": len(dropped), "threshold": args.threshold}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"  -> kept {len(kept)}, dropped {len(dropped)}  (saved in {name}/)")
    return summary


# ---------------------------------------------------------------------------
# 7. Command-line entry point.
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="gpt-5", help="OpenAI model (default: gpt-5)")
    parser.add_argument("--threshold", type=int, default=3, help="keep rows with severity >= this")
    parser.add_argument("--pairs", nargs="*", help="only run these pairs (default: all)")
    parser.add_argument("--limit", type=int, help="max rows per file (for testing)")
    parser.add_argument("--dry-run", action="store_true", help="use offline keyword judge, no API cost")
    args = parser.parse_args()

    # pick which judge to use
    judge = dry_run_judge if args.dry_run else make_llm_judge(args.model)
    print("DRY RUN (offline)" if args.dry_run else f"Using model: {args.model}")
    print(f"Keeping rows with severity >= {args.threshold}")

    # pick which language pairs to run
    pairs = PAIRS
    if args.pairs:
        pairs = [p for p in PAIRS if p[0] in args.pairs]

    all_summaries = []
    for name, target, filename, has_header in pairs:
        all_summaries.append(process_pair(name, target, filename, has_header, judge, args))

    (HERE / "run_summary.json").write_text(json.dumps(all_summaries, indent=2))
    print("\nDone. See each pair's folder and run_summary.json.")


if __name__ == "__main__":
    main()
