"""
autolabel_mizo.py  -  GPT-4o ground-truth labels for English-Mizo.

Run:
    python autolabel_mizo.py            # top 800 rows
    python autolabel_mizo.py --limit 10 # quick test
"""

import argparse
from autolabel_core import run

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=800, help="rows to label")
    args = parser.parse_args()
    run("English-Mizo", args.limit)
