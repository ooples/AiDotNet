"""Run the paired two-layer LSTM Penn Treebank CPU comparison."""
from ddp_language_model import run_cli

if __name__ == "__main__":
    run_cli("ptb")
