"""A small random Pix2Struct, run by Hugging Face transformers 4.57.1 on the CPU.

The first word piece's scores, the encoder's output, the loss and one SGD step, two steps of the published Adafactor recipe,
greedy text, and Pillow's bicubic resize of the question header. The activation of both halves is the tanh form of GELU, as in
the official JAX code and in the configuration class; the loss (with its z term) and the Adafactor step are written out here
from t5x's formulas, because transformers has neither. Weights are rounded to float32 values so the fixture reproduces them.
"""
import math

import numpy as np
import torch
from PIL import Image
from transformers import Pix2StructConfig, Pix2StructForConditionalGeneration

from _fixture import Comparison, flat, load, parse_args, save

FIXTURE = "tests/AiDotNet.Tests/UnitTests/Document/ReferenceData/pix2struct_reference.json"
PATCH, ROWS, COLUMNS, VOCABULARY, WIDTH = 4, 2, 3, 14, 12
RATE, Z_LOSS = 0.1, 0.01
PEAK, STEPS, DECAY = 0.05, 4, 1e-3


def build():
    text = dict(vocab_size=VOCABULARY, hidden_size=WIDTH, d_kv=6, d_ff=18, num_layers=2, num_heads=2, dropout_rate=0.0,
                relative_attention_num_buckets=8, relative_attention_max_distance=20, layer_norm_epsilon=1e-6,
                dense_act_fn="gelu_new", decoder_start_token_id=0, pad_token_id=0, eos_token_id=1, use_cache=False)
    vision = dict(hidden_size=WIDTH, patch_embed_hidden_size=3 * PATCH * PATCH, d_ff=18, d_kv=6, num_hidden_layers=2,
                  num_attention_heads=2, dropout_rate=0.0, attention_dropout=0.0, layer_norm_eps=1e-6, dense_act_fn="gelu_new",
                  seq_len=9)
    return Pix2StructForConditionalGeneration(Pix2StructConfig(text_config=text, vision_config=vision)).to(torch.float64).eval()


def flattened(pages):
    count = pages[0].numel()
    mean = pages.mean((1, 2, 3), keepdim=True)
    deviation = pages.std((1, 2, 3), keepdim=True).clamp_min(1 / math.sqrt(count))
    pages = (pages - mean) / deviation
    batch = pages.shape[0]
    cells = pages.reshape(batch, 3, ROWS, PATCH, COLUMNS, PATCH).permute(0, 2, 4, 3, 5, 1).reshape(batch, ROWS * COLUMNS, -1)
    places = torch.tensor([[r + 1, c + 1] for r in range(ROWS) for c in range(COLUMNS)], dtype=torch.float64)
    return torch.cat([places.expand(batch, -1, -1), cells], 2)


def scores(model, patches, tokens):
    return model(flattened_patches=patches, attention_mask=torch.ones(patches.shape[:2]), decoder_input_ids=tokens,
                 decoder_attention_mask=torch.ones_like(tokens)).logits


def loss_of(model, patches, labels):
    read = torch.cat([torch.zeros_like(labels[:, :1]), labels[:, :-1]], 1)
    logits = scores(model, patches, read)
    normalizer = torch.logsumexp(logits, -1)
    chosen = logits.gather(-1, labels[..., None])[..., 0]
    known = (labels > 0).double()
    return ((normalizer - chosen + Z_LOSS * normalizer ** 2) * known).sum() / known.sum()


def step_adafactor(parameters, state, step):
    rate = PEAK * (1 + math.cos(math.pi * step / STEPS)) / 2
    keep = 1 - (step + 1) ** -0.8
    for i, parameter in enumerate(parameters):
        state[i] = keep * state.get(i, 0) + (1 - keep) * (parameter.grad ** 2 + 1e-30)
        update = parameter.grad / state[i].sqrt()
        update = update / max(1.0, float(update.pow(2).mean().sqrt()))
        size = max(float(parameter.pow(2).mean().sqrt()), 1e-3)
        parameter.copy_((1 - DECAY) * parameter - rate * size * update)


def run(tensors, data):
    pages = torch.tensor(data["pages"], dtype=torch.float64).reshape(2, 3, ROWS * PATCH, COLUMNS * PATCH)
    labels = torch.tensor(data["labels"])
    patches = flattened(pages)
    start = torch.zeros((2, 1), dtype=torch.long)
    out = {}
    for name in ("sgd", "adafactor"):
        model = build()
        model.load_state_dict(tensors, strict=False)
        parameters, state = list(model.parameters()), {}
        if name == "sgd":
            out["first_scores"] = scores(model, patches, start).reshape(-1).tolist()
            out["encoded"] = model.encoder(flattened_patches=patches, attention_mask=torch.ones(patches.shape[:2])).last_hidden_state.reshape(-1).tolist()
            read = [0, 5]
            while len(read) < 8:
                read.append(int(scores(model, patches[:1], torch.tensor([read]))[0, -1].argmax()))
                if read[-1] == 1:
                    break
            out["written"] = [token for token in read[2:] if token != 1]
        for step in range(1 if name == "sgd" else 2):
            model.zero_grad()
            loss = loss_of(model, patches, labels)
            loss.backward()
            out[f"{name}_loss_{step}"] = float(loss.detach())
            with torch.no_grad():
                if name == "sgd":
                    for parameter in parameters:
                        parameter -= RATE * parameter.grad
                else:
                    step_adafactor(parameters, state, step)
        out[f"{name}_scores"] = scores(model, patches, start).detach().reshape(-1).tolist()
    page = np.array(data["pages"][:96], dtype=np.float32).reshape(8, 12)
    out["bicubic_smaller"] = np.asarray(Image.fromarray(page).resize((5, 3), Image.BICUBIC), dtype=np.float64).reshape(-1).tolist()
    out["bicubic_larger"] = np.asarray(Image.fromarray(page).resize((17, 11), Image.BICUBIC), dtype=np.float64).reshape(-1).tolist()
    return out


def main():
    args = parse_args(__doc__)
    torch.manual_seed(3188)
    if args.write:
        model = build()
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.copy_((parameter if parameter.dim() == 1 else torch.randn_like(parameter) * 0.3).float().double())
        tied = {id(v) for v in model.state_dict().values()}
        assert len(tied) == len(model.state_dict())
        data = {"rate": RATE, "z_loss": Z_LOSS, "peak": PEAK, "steps": STEPS, "decay": DECAY,
                "pages": [round(v, 4) for v in torch.rand(2 * 3 * ROWS * PATCH * COLUMNS * PATCH).tolist()],
                "labels": [[5, 9, 3, 1], [7, 1, 0, 0]],
                "weights": {k: {"shape": list(v.shape), "values": flat(v)} for k, v in model.state_dict().items()}}
    else:
        data = load(FIXTURE)
    tensors = {k: torch.tensor(v["values"], dtype=torch.float64).reshape(v["shape"]) for k, v in data["weights"].items()}
    out = run(tensors, data)
    if args.write:
        data["expected"] = out
        save(FIXTURE, data, __file__)
        return
    check = Comparison("pix2struct")
    for key, value in out.items():
        check.floats(key, data["expected"][key], value, relative_tolerance=1e-6)
    check.report(exact=False)


if __name__ == "__main__":
    main()
