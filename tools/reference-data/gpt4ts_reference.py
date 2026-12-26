"""GPT4TS reference: Long-term_Forecasting/models/GPT4TS.py of the authors' code
(https://github.com/DAMO-DI-ML/NeurIPS2023-One-Fits-All). That repository states no licence, so none of its code is kept
here: the script imports the model from a clone whose path is in the environment variable GPT4TS_REPO, and GPT-2 comes
from transformers (Apache-2.0).

The model runs without pretrained weights and with a small GPT-2 configuration, without dropout, in float64. Recorded are
the weights (PyTorch layout), the forecast, the mean squared error, its gradients and the weights after
one step of Adam at 1e-4, the optimizer and default rate of main.py. GPT-2's token table is not recorded: patches never
read it.
Default: verify; --write: regenerate the fixture.
"""
import os
import sys
from types import SimpleNamespace

import torch
from transformers import GPT2Config

from _fixture import fixture_path, parse_args, write_or_verify

FIXTURE = "tests/AiDotNet.Tests/UnitTests/Finance/ReferenceData/gpt4ts_reference.json"
CONTEXT, HORIZON, PATCH, WIDTH, LAYERS, HEADS, BATCH = 16, 3, 4, 8, 2, 2, 2
TOKENS = (CONTEXT - PATCH) // (PATCH // 2) + 2


def load_original():
    repo = os.environ.get("GPT4TS_REPO")
    if not repo:
        sys.exit("Set GPT4TS_REPO to a clone of https://github.com/DAMO-DI-ML/NeurIPS2023-One-Fits-All.")
    sys.path.append(os.path.join(repo, "Long-term_Forecasting"))
    from models import GPT4TS as module
    module.GPT2Config = lambda: GPT2Config(n_embd=WIDTH, n_layer=LAYERS, n_head=HEADS, n_positions=TOKENS, vocab_size=1,
                                           resid_pdrop=0.0, embd_pdrop=0.0, attn_pdrop=0.0, attn_implementation="eager")
    return module.GPT4TS


def values(tensor):
    return tensor.detach().reshape(-1).tolist()


def named(model):
    """The parameters under AiDotNet's names: the embedding and the head are the first and the last linear layer."""
    linear = [name for name, module in model.named_modules() if isinstance(module, torch.nn.Linear)]
    ours = {linear[0]: "patch_embedding", linear[-1]: "head"}
    for name, p in model.named_parameters():
        owner, kind = name.rsplit(".", 1)
        if "wte" not in name:
            yield f"{ours.get(owner, owner)}.{kind}", p


def weights(model, of=lambda p: p):
    return {name: values(of(p)) for name, p in named(model)}


def compute():
    torch.manual_seed(2302)
    configs = SimpleNamespace(is_gpt=1, patch_size=PATCH, pretrain=0, stride=PATCH // 2, seq_len=CONTEXT, d_model=WIDTH,
                              gpt_layers=LAYERS, pred_len=HORIZON, freeze=1)
    model = load_original()(configs, torch.device("cpu")).double()
    x = 3.0 + 2.0 * torch.randn(BATCH, CONTEXT, 1, dtype=torch.float64)
    y = 3.0 + torch.randn(BATCH, HORIZON, 1, dtype=torch.float64)
    data = {"context": CONTEXT, "horizon": HORIZON, "patch": PATCH, "width": WIDTH, "layers": LAYERS, "heads": HEADS,
            "batch": BATCH, "shapes": {n: list(p.shape) for n, p in named(model)},
            "weights": weights(model), "input": values(x), "target": values(y)}
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    forecast = model(x, 0)
    loss = torch.nn.MSELoss()(forecast, y)
    loss.backward()
    data.update(forecast=values(forecast), loss=loss.item(), gradients=weights(model, lambda p: p.grad))
    optimizer.step()
    data.update(stepped=weights(model))
    return data


def main():
    args = parse_args(__doc__)
    write_or_verify(fixture_path(FIXTURE), compute(), args.write, relative_tolerance=1e-10,
                    versions=("generator", "torch", "transformers"))


if __name__ == "__main__":
    main()
