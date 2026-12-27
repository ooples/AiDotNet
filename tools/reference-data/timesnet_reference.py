"""TimesNet reference: the authors' long-term forecasting model (Wu et al., ICLR 2023) from thuml/Time-Series-Library,
models/TimesNet.py at commit 4e938a17, at a tiny size and without calendar features. Pass the checkout with --tslib.
Dropout is 0, as no two libraries draw the same masks. See _forecast.py for what is recorded."""
import math
from types import SimpleNamespace

import torch

import _forecast

CONFIG = dict(seq_len=14, pred_len=5, label_len=0, enc_in=3, c_out=3, d_model=4, d_ff=6, e_layers=2, top_k=3, num_kernels=2, dropout=0.0)

if __name__ == "__main__":
    args = _forecast.arguments(__doc__, "tslib")
    _forecast.reference_path(args.tslib)
    from models import TimesNet
    from models.TimesNet import Model

    torch.manual_seed(5)
    c = CONFIG
    model = Model(SimpleNamespace(task_name="long_term_forecast", embed="timeF", freq="h", **c))

    def exact_positions(network):
        # The reference tabulates its sines in single precision; here they are computed in double.
        d = c["d_model"]
        position = torch.arange(network.enc_embedding.position_embedding.pe.shape[1], dtype=torch.float64).unsqueeze(1)
        rate = torch.exp(torch.arange(0, d, 2, dtype=torch.float64) * -(math.log(10000.0) / d))
        table = network.enc_embedding.position_embedding.pe
        table[0, :, 0::2], table[0, :, 1::2] = torch.sin(position * rate), torch.cos(position * rate)

    seen = []
    measure = TimesNet.FFT_for_Period

    def recorded(x, k):
        periods, weights = measure(x, k)
        seen.append(tuple(int(p) for p in periods))
        return periods, weights

    TimesNet.FFT_for_Period = recorded
    data = _forecast.record(model, lambda m, x: m(x, None, None, None), (3, c["seq_len"], c["enc_in"]), (3, c["pred_len"], c["enc_in"]),
                            1e-3, skip=("temporal_embedding", "position_embedding"), prepare=exact_positions)
    # A training step that kept the periods of the step before it has to show: the batches must not share them.
    blocks = c["e_layers"]
    assert seen[:blocks] != seen[2 * blocks:3 * blocks], seen
    data["config"] = {k: v for k, v in c.items() if isinstance(v, (int, float))}
    _forecast.save("timesnet_reference.json", data, __file__, args.write)
