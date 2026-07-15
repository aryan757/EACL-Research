"""
autolabel_khasi.py  -  GPT-4o ground-truth labels for English-Khasi.

Run:
    python autolabel_khasi.py            # top 800 rows
    python autolabel_khasi.py --limit 10 # quick test
"""

import argparse
from autolabel_core import run

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=800, help="rows to label")
    args = parser.parse_args()
    run("English-Khasi", args.limit)
