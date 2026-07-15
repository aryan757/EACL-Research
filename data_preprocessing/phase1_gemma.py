"""
phase1_gemma.py  -  Phase 1 reasoning, Gemma-3-12B via OpenRouter.
(OpenRouter no longer hosts gemma-2-9b-it; gemma-3-12b-it is the closest current
 Gemma instruct model.)

Run:  python phase1_gemma.py
"""

from phase1_core import run

if __name__ == "__main__":
    run("google/gemma-3-12b-it", "gemma")
