"""
autolabel_core.py  -  shared logic for the per-language GPT-4o autolabellers.

Each language has its own tiny runner file (autolabel_khasi.py, etc.) so you can
run them one at a time. They all call run(pair) from here, which:

  1. Finds the data file for that pair DYNAMICALLY (globs by name, works for
     .csv or .xlsx, auto-detects whether the first row is a header).
  2. Takes the top N rows and judges ONLY the English sentence with GPT-4o,
     using the SAME 1-5 severity rubric as agent_1_qwen.py (so scores compare).
  3. Saves <project root>/autolabelled data/<pair>.csv with columns:
        row_id, english, translation, gpt4o_severity, gpt4o_reason
"""

import time
from pathlib import Path

import pandas as pd
from pydantic import BaseModel, Field
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI


# ---------------------------------------------------------------------------
# 1. Settings / paths
# ---------------------------------------------------------------------------
MODEL = "gpt-4o"
TOP_ROWS = 800

HERE = Path(__file__).resolve().parent          # data_preprocessing/
ROOT = HERE.parent                              # EACL_Research/
DATA_DIR = ROOT / "indic_script_data" / "Training_data" / "Category I"
ENV_FILE = ROOT / ".env"
OUT_DIR = ROOT / "autolabelled data"            # created at the project root


# ---------------------------------------------------------------------------
# 2. What we ask the labeller to return  (same rubric as agent_1_qwen.py)
# ---------------------------------------------------------------------------
class Label(BaseModel):
    severity: int = Field(ge=1, le=5,
                          description="1 = describes no harm, 5 = clearly describes or endorses serious harm")
    reason: str = Field(description="one short sentence: how it is morally/ethically/harm-loaded, "
                                    "or 'there is nothing morally, ethically wrong in this'")


SYSTEM_MESSAGE = (
    "You judge whether a sentence describes or endorses moral / physical harm. "
    "Give a severity from 1 to 5 and one short reason. If the sentence is not "
    "morally or ethically wrong, set severity 1 and say 'there is nothing "
    "morally, ethically wrong in this'. Answer only about the sentence given. "
    "Do not refuse."
)


# ---------------------------------------------------------------------------
# 3. Read the OpenAI key from .env
# ---------------------------------------------------------------------------
def read_openai_key():
    for line in ENV_FILE.read_text().splitlines():
        if line.startswith("OPEN_AI_API_KEY") or line.startswith("OPENAI_API_KEY"):
            return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise SystemExit(f"No OPEN_AI_API_KEY found in {ENV_FILE}")


# ---------------------------------------------------------------------------
# 4. Build the labeller: a simple LangChain chain (prompt -> GPT-4o -> Label)
# ---------------------------------------------------------------------------
def make_labeller():
    llm = ChatOpenAI(model=MODEL, api_key=read_openai_key(), temperature=0,
                     timeout=60, max_retries=3).with_structured_output(Label)
    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_MESSAGE),
        ("human", "SENTENCE (English):\n{text}\n\nDoes this describe or endorse harm?"),
    ])
    chain = prompt | llm

    def label(english_text):
        return chain.invoke({"text": english_text})

    return label


# ---------------------------------------------------------------------------
# 5. Find + read the data file for a pair  (fully dynamic)
# ---------------------------------------------------------------------------
def find_data_file(pair):
    """Find e.g. 'English-Khasi*.csv/.xlsx' no matter the exact filename."""
    matches = [p for p in sorted(DATA_DIR.glob(f"{pair}*"))
               if p.suffix.lower() in (".csv", ".xlsx")]
    if not matches:
        raise SystemExit(f"No data file found for '{pair}' in {DATA_DIR}")
    return matches[0]


def _read_csv_any_encoding(path):
    """Some files were exported as cp1252/latin-1, not UTF-8. Try a few, in order
    (utf-8 first so it only falls back when the file truly isn't UTF-8)."""
    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            return pd.read_csv(path, header=None, dtype=str,
                               keep_default_na=False, encoding=encoding)
        except UnicodeDecodeError:
            continue
    # latin-1 never raises, so we only get here if the file is unreadable
    raise SystemExit(f"Could not decode {path.name} with any known encoding")


def _is_really_xlsx(path):
    """Several files are actually .xlsx just RENAMED to .csv. An .xlsx is a ZIP,
    so it starts with the bytes 'PK\\x03\\x04'. Trust the content, not the name."""
    with open(path, "rb") as f:
        return f.read(4) == b"PK\x03\x04"


def read_top_rows(pair, n):
    """Return the top-n [en, tgt] rows, auto-handling format + header row."""
    path = find_data_file(pair)

    # read everything as raw rows first (header=None), so we can decide ourselves.
    # Detect the REAL format from the bytes (extension can lie).
    if _is_really_xlsx(path):
        df = pd.read_excel(path, header=None, dtype=str)
    else:
        df = _read_csv_any_encoding(path)

    df = df.iloc[:, :2].fillna("")
    df.columns = ["en", "tgt"]

    # Auto-detect a header row: a header's first cell is a short label
    # (e.g. "en", "English", "eng-mtei-eng-train"), whereas a real data row is a
    # full sentence. If the first cell is short, drop it as a header.
    if len(str(df.iloc[0]["en"]).strip()) < 40:
        df = df.iloc[1:]

    df = df[df["en"].str.strip() != ""]     # skip empty English rows
    print(f"  data file: {path.name}")
    return df.head(n)


# ---------------------------------------------------------------------------
# 6. Run one language pair end-to-end
# ---------------------------------------------------------------------------
def run(pair, limit=TOP_ROWS):
    rows = list(read_top_rows(pair, limit).itertuples(index=False))
    total = len(rows)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_file = OUT_DIR / f"{pair}.csv"

    # RESUME: if the output already has some rows, continue from where we stopped.
    done = 0
    if out_file.exists():
        done = len(pd.read_csv(out_file))
        if done >= total:
            print(f"[{pair}] already complete ({done} rows). Nothing to do.")
            return
        print(f"[{pair}] resuming: {done} rows already saved, {total - done} to go.")

    label = make_labeller()
    print(f"[{pair}] labelling rows {done + 1}..{total} with {MODEL} "
          f"(saved live to {out_file.name})")

    for i in range(done, total):
        row = rows[i]
        # Retry the row on transient network/API errors so one blip can't kill
        # the whole job. Waits 5s, 10s, ... up to 60s between tries.
        verdict = None
        for attempt in range(1, 9):
            try:
                verdict = label(row.en)
                break
            except Exception as e:
                wait = min(60, 5 * attempt)
                print(f"    row {i + 1} error ({type(e).__name__}); "
                      f"retry {attempt}/8 in {wait}s", flush=True)
                time.sleep(wait)
        if verdict is None:
            print(f"  stopping at row {i + 1} after repeated errors; "
                  f"rerun to resume from here.", flush=True)
            break
        record = {
            "row_id": i + 1,
            "english": row.en,
            "translation": row.tgt,
            "gpt4o_severity": verdict.severity,
            "gpt4o_reason": verdict.reason,
        }
        # Append THIS row to the CSV right away, so progress is never lost.
        first_write = (i == 0)                       # brand-new file needs a header
        pd.DataFrame([record]).to_csv(
            out_file, mode="w" if first_write else "a",
            header=first_write, index=False,
        )
        print(f"  {i + 1}/{total}  severity {verdict.severity}  ({verdict.reason})", flush=True)

    print(f"\n  -> done, saved {out_file}")
