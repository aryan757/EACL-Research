"""
phase1_qwen.py  -  Phase 1 reasoning, Qwen2.5-7B via OpenRouter.

Run:  python phase1_qwen.py
"""

from phase1_core import run

if __name__ == "__main__":
    run("qwen/qwen-2.5-7b-instruct", "qwen")
