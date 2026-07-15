"""
add_reasons.py  -  add GPT-4o severity + reason columns to the existing
filtered.csv rows of the languages that only have en/tgt (Khasi, Meitei-Mayek,
Mizo, Nyishi). Same rubric as the Assamese/Manipuri labels.

Judges only the ENGLISH sentence; keeps all rows; live-saves so it resumes.
"""

import time
import pandas as pd
from autolabel_core import make_labeller, HERE

PAIRS = ["English-Khasi", "English-Meitei-Mayek", "English-Mizo", "English-Nyishi"]


def label_with_retry(label, text):
    for attempt in range(1, 6):
        try:
            return label(text)
        except Exception as e:
            wait = min(60, 5 * attempt)
            print(f"      error ({type(e).__name__}); retry {attempt}/5 in {wait}s", flush=True)
            time.sleep(wait)
    raise RuntimeError("gave up after 5 retries")


def main():
    label = make_labeller()          # GPT-4o judge (severity 1-5 + reason)

    for pair in PAIRS:
        fp = HERE / pair / "filtered.csv"
        df = pd.read_csv(fp)

        # make sure the columns exist, in the same order as the Assamese file
        for col in ("severity", "category", "reason"):
            if col not in df.columns:
                df[col] = "" if col == "category" else pd.NA
        df = df[["en", "tgt", "severity", "category", "reason"]]

        print(f"\n[{pair}] adding reasons to {len(df)} rows...")
        for i in range(len(df)):
            already = df.at[i, "reason"]
            if pd.notna(already) and str(already).strip():   # resume: skip done rows
                continue
            verdict = label_with_retry(label, str(df.at[i, "en"]))
            df.at[i, "severity"] = verdict.severity
            df.at[i, "reason"] = verdict.reason
            df.to_csv(fp, index=False)                       # live-save each row
            print(f"  {i + 1}/{len(df)}  sev {verdict.severity}  ({verdict.reason[:60]})", flush=True)

        print(f"  -> done {pair}")

    print("\nAll four languages now have severity + reason columns.")


if __name__ == "__main__":
    main()
