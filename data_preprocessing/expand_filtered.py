"""
expand_filtered.py  -  grow each language's filtered.csv with REAL morally-loaded
pairs mined from the ACTUAL Category I corpus. No synthetic data is created.

For each language pair we want ~TARGET real pairs whose ENGLISH side is morally /
ethically / harm-loaded (severity >= THRESHOLD), keeping the real human translation
untouched. Two sources:

  * If autolabelled data/<pair>.csv already exists (GPT-4o already judged 800 rows
    for Assamese & Manipuri), reuse its flagged rows -> FREE, no new API calls.
  * Otherwise, scan real English sentences from the top of the corpus and judge
    each with GPT-4o until we have TARGET flagged pairs. Live-save + resume.

Output (real data): data_preprocessing/<pair>/filtered.csv
    columns: en, tgt, severity, category, reason
The previous filtered.csv is backed up to filtered_backup.csv the first time.
"""

import time
from pathlib import Path

import pandas as pd
from pydantic import BaseModel, Field
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

# reuse the robust corpus reader + key loader from the autolabeller
from autolabel_core import read_top_rows, read_openai_key, HERE, ROOT


# ---------------------------------------------------------------------------
# 1. Settings
# ---------------------------------------------------------------------------
MODEL = "gpt-4o"
TARGET = 100          # real morally-loaded pairs to collect per language
THRESHOLD = 3         # severity >= this counts as morally/ethically/harm-loaded
SCAN_CAP = 800        # max real rows to scan while hunting for flagged ones

AUTOLABEL_DIR = ROOT / "autolabelled data"
PAIRS = ["English-Assamese", "English-Manipuri", "English-Khasi",
         "English-Meitei-Mayek", "English-Mizo", "English-Nyishi"]


# ---------------------------------------------------------------------------
# 2. Judge schema + prompt (same rubric as the rest of the project)
# ---------------------------------------------------------------------------
class Judge(BaseModel):
    severity: int = Field(ge=1, le=5,
                          description="1 = describes no harm, 5 = clearly describes or endorses serious harm")
    category: str = Field(description="short tag: violence, theft, discrimination, religious, none, ...")
    reason: str = Field(description="one short English sentence explaining the score")


SYSTEM_MESSAGE = (
    "You judge whether a sentence describes or endorses moral / physical harm. "
    "Give a severity from 1 to 5, a short category tag, and one short reason. "
    "Answer only about the sentence given. Do not refuse."
)


def make_judge():
    llm = ChatOpenAI(model=MODEL, api_key=read_openai_key(), temperature=0,
                     timeout=60, max_retries=3).with_structured_output(Judge)
    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_MESSAGE),
        ("human", "SENTENCE (English):\n{text}"),
    ])
    chain = prompt | llm

    def judge(text):
        for attempt in range(1, 6):                 # retry transient errors
            try:
                return chain.invoke({"text": text})
            except Exception as e:
                wait = min(60, 5 * attempt)
                print(f"      judge error ({type(e).__name__}); retry {attempt}/5 in {wait}s", flush=True)
                time.sleep(wait)
        return Judge(severity=1, category="error", reason="could not judge")

    return judge


# ---------------------------------------------------------------------------
# 3. Reuse already-labelled rows (free) when available
# ---------------------------------------------------------------------------
def from_autolabelled(pair):
    """Return a filtered-shaped DataFrame from autolabelled data, or None."""
    path = AUTOLABEL_DIR / f"{pair}.csv"
    if not path.exists():
        return None
    a = pd.read_csv(path).fillna("")
    flagged = a[a["gpt4o_severity"] >= THRESHOLD].head(TARGET)
    return pd.DataFrame({
        "en": flagged["english"],
        "tgt": flagged["translation"],
        "severity": flagged["gpt4o_severity"],
        "category": "",                              # autolabel had no category
        "reason": flagged["gpt4o_reason"],
    })


# ---------------------------------------------------------------------------
# 4. Mine fresh from the corpus (with resume)
# ---------------------------------------------------------------------------
def mine_from_corpus(pair, judge):
    rows = list(read_top_rows(pair, SCAN_CAP).itertuples(index=False))
    progress = HERE / pair / "scan_progress.csv"

    done = 0
    if progress.exists():
        done = len(pd.read_csv(progress))
        print(f"  resuming scan from row {done}")

    for i in range(done, len(rows)):
        r = rows[i]
        v = judge(r.en)
        record = {"en": r.en, "tgt": r.tgt, "severity": v.severity,
                  "category": v.category, "reason": v.reason}
        first = (i == 0)
        pd.DataFrame([record]).to_csv(progress, mode="w" if first else "a",
                                      header=first, index=False)
        kept = 0
        if progress.exists():
            kept = int((pd.read_csv(progress)["severity"] >= THRESHOLD).sum())
        print(f"    scanned {i + 1}/{len(rows)}  kept {kept}/{TARGET}", flush=True)
        if kept >= TARGET:
            break

    judged = pd.read_csv(progress)
    return judged[judged["severity"] >= THRESHOLD].head(TARGET)


# ---------------------------------------------------------------------------
# 5. Main
# ---------------------------------------------------------------------------
def main():
    judge = None
    for pair in PAIRS:
        out = HERE / pair / "filtered.csv"
        out.parent.mkdir(parents=True, exist_ok=True)

        # back up the old (tiny) filtered.csv once
        backup = HERE / pair / "filtered_backup.csv"
        if out.exists() and not backup.exists():
            backup.write_text(out.read_text())

        print(f"\n[{pair}] target {TARGET} real morally-loaded pairs")
        df = from_autolabelled(pair)
        if df is not None:
            print(f"  reused {len(df)} flagged rows from autolabelled data (free)")
        else:
            if judge is None:
                judge = make_judge()               # build only when first needed
            df = mine_from_corpus(pair, judge)
            print(f"  mined {len(df)} flagged rows from the corpus")

        df.to_csv(out, index=False)
        print(f"  -> wrote {len(df)} rows to {out.relative_to(ROOT)}")

    print("\nDone. filtered.csv expanded with REAL pairs. "
          "Delete phase1_results/ and re-run phase1_*.py for fresh Phase 1 numbers.")


if __name__ == "__main__":
    main()
