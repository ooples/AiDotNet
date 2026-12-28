"""Crossformer reference: the official Thinklab-SJTU/Crossformer network (Zhang and Yan, ICLR 2023; commit c10c8ead) at a
tiny size whose window and horizon are no whole number of segments and whose segment count is odd, so that every padding
is used. Pass the checkout with --crossformer. Dropout is 0, as no two libraries draw the same masks. See _forecast.py
for what is recorded. The learned positions drop their leading axis of 1 in AiDotNet, which changes no value."""
import torch

import _forecast

CONFIG = dict(seq_len=17, pred_len=5, enc_in=3, seg_len=4, factor=2, d_model=4, d_ff=6, n_heads=2, e_layers=2)

if __name__ == "__main__":
    args = _forecast.arguments(__doc__, "crossformer")
    _forecast.reference_path(args.crossformer)
    from cross_models.cross_former import Crossformer

    torch.manual_seed(5)
    c = CONFIG
    model = Crossformer(c["enc_in"], c["seq_len"], c["pred_len"], c["seg_len"], win_size=2, factor=c["factor"], d_model=c["d_model"],
                        d_ff=c["d_ff"], n_heads=c["n_heads"], e_layers=c["e_layers"], dropout=0.0, device=torch.device("cpu"))
    data = _forecast.record(model, lambda m, x: m(x), (2, c["seq_len"], c["enc_in"]), (2, c["pred_len"], c["enc_in"]), 1e-3)
    data["config"] = c
    _forecast.save("crossformer_reference.json", data, __file__, args.write)
