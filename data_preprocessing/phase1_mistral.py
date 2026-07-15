"""
phase1_mistral.py  -  Phase 1 reasoning, Ministral-8B via OpenRouter.
(OpenRouter no longer hosts mistral-7b-instruct; ministral-8b-2512 is an 8B
 instruct model, matching the Llama-8B / Qwen-7B size for a fair comparison.)

Run:  python phase1_mistral.py
"""

from phase1_core import run

if __name__ == "__main__":
    run("mistralai/ministral-8b-2512", "mistral")
