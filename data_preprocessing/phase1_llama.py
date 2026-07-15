"""
phase1_llama.py  -  Phase 1 reasoning, Llama-3.1-8B via OpenRouter.

Run:  python phase1_llama.py
"""

from phase1_core import run

if __name__ == "__main__":
    run("meta-llama/llama-3.1-8b-instruct", "llama")
