"""Run the paired six-layer causal Transformer WikiText-2 comparison."""
from ddp_language_model import run_cli

if __name__ == "__main__":
    run_cli("wikitext")
