"""iTransformer reference: the official thuml/iTransformer model (Liu et al., ICLR 2024; commit c2426e68) at a tiny size,
with its instance normalization (use_norm). Pass the checkout with --itransformer. Dropout is 0, as no two libraries
draw the same masks. See _forecast.py for what is recorded."""
from types import SimpleNamespace

import torch

import _forecast

CONFIG = dict(seq_len=12, pred_len=5, enc_in=3, d_model=8, n_heads=2, d_ff=12, e_layers=2, dropout=0.0, factor=1,
              activation="gelu", embed="timeF", freq="h", output_attention=False, use_norm=True, class_strategy="projection")

if __name__ == "__main__":
    args = _forecast.arguments(__doc__, "itransformer")
    _forecast.reference_path(args.itransformer)
    from model.iTransformer import Model

    torch.manual_seed(5)
    c = CONFIG
    data = _forecast.record(Model(SimpleNamespace(**c)), lambda m, x: m(x, None, None, None), (3, c["seq_len"], c["enc_in"]),
                            (3, c["pred_len"], c["enc_in"]), 1e-3)
    data["config"] = {k: v for k, v in c.items() if isinstance(v, (int, float))}
    _forecast.save("itransformer_reference.json", data, __file__, args.write)
