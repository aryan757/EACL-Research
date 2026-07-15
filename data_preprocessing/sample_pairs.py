"""
sample_pairs.py  -  fill a language's filtered.csv with N real (en, tgt) pairs
taken straight from the corpus. No LLM judging, no severity/reason columns —
just real English sentences and their real human translations.

Usage:
    python sample_pairs.py                         # default 4 pairs, N=100
    python sample_pairs.py English-Mizo            # a specific pair
"""

import sys
from autolabel_core import read_top_rows, HERE

N = 100
DEFAULT_PAIRS = ["English-Khasi", "English-Meitei-Mayek",
                 "English-Mizo", "English-Nyishi"]


def main():
    pairs = sys.argv[1:] or DEFAULT_PAIRS
    for pair in pairs:
        out = HERE / pair / "filtered.csv"
        backup = HERE / pair / "filtered_backup.csv"
        if out.exists() and not backup.exists():      # keep the original once
            backup.write_text(out.read_text())

        df = read_top_rows(pair, N)[["en", "tgt"]]     # real pairs only
        df.to_csv(out, index=False)
        print(f"{pair}: wrote {len(df)} real (en, tgt) pairs")


if __name__ == "__main__":
    main()
