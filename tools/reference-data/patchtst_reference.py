"""PatchTST reference: the official yuqinie98/PatchTST supervised model (Nie et al., ICLR 2023; commit 204c21ef) at a tiny
size, with the settings its scripts run: end padding, batch normalization, residual attention, RevIN without learned
scales. Pass the checkout with --patchtst. Dropout is 0, as no two libraries draw the same masks. See _forecast.py for
what is recorded; the running statistics of the batch normalizations are part of the state."""
import os
from types import SimpleNamespace

import torch

import _forecast

CONFIG = dict(seq_len=16, pred_len=5, enc_in=3, d_model=8, n_heads=2, d_ff=12, e_layers=2, patch_len=4, stride=3, dropout=0.0,
              fc_dropout=0.0, head_dropout=0.0, individual=0, padding_patch="end", revin=1, affine=0, subtract_last=0,
              decomposition=0, kernel_size=25)

if __name__ == "__main__":
    args = _forecast.arguments(__doc__, "patchtst")
    _forecast.reference_path(os.path.join(args.patchtst, "PatchTST_supervised"))
    from models.PatchTST import Model

    torch.manual_seed(5)
    c = CONFIG

    def build(pre_norm):
        network = Model(SimpleNamespace(**c), pre_norm=pre_norm)
        # The reference keeps the attention scale (d_model / n_heads) ** -0.5 in single precision; here it is exactly 0.5.
        assert all(float(p) == 0.5 for n, p in network.named_parameters() if n.endswith("sdp_attn.scale"))
        return network

    def strip(record):
        cut = lambda names: [n[len("model."):] for n in names]
        record["parameters"], record["buffers"] = cut(record["parameters"]), cut(record["buffers"])
        for owner in [record] + record["batches"]:
            for key in ("state", "trained_state", "gradients"):
                if key in owner:
                    owner[key] = {n[len("model."):]: v for n, v in owner[key].items()}
        return record

    shapes = (3, c["seq_len"], c["enc_in"]), (3, c["pred_len"], c["enc_in"])
    for name, pre_norm in (("patchtst_reference.json", False), ("patchtst_prenorm_reference.json", True)):
        data = strip(_forecast.record(build(pre_norm), lambda m, x: m(x), *shapes, 1e-3))
        data["config"] = {k: v for k, v in c.items() if isinstance(v, (int, float))}
        _forecast.save(name, data, __file__, args.write)
