"""
autolabel_assamese.py  -  GPT-4o ground-truth labels for English-Assamese.
(Already completed once; here for completeness / re-runs.)

Run:
    python autolabel_assamese.py            # top 800 rows
    python autolabel_assamese.py --limit 10 # quick test
"""

import argparse
from autolabel_core import run

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=800, help="rows to label")
    args = parser.parse_args()
    run("English-Assamese", args.limit)
