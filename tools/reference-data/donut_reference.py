"""A small random Donut (Swin encoder, mBART decoder), run by Hugging Face transformers 4.57.1 on the CPU, and Nougat's text rules.

The encoder's output, the first word piece's scores, the loss and one SGD step, three steps of Donut's Adam and of Nougat's AdamW with
their learning-rate schedules, and greedy text. Then page preparation with Pillow's filters, Nougat's margins, its rule for repeating
text, its text clean-up and Donut's JSON markup. The margins and the repetition rule are written out here from the authors' code (MIT),
because transformers has the first with OpenCV only and leaves out the second. Weights are rounded to float32 values so the fixture reproduces them.
"""
import json
import math
import types

import numpy as np
import torch
from PIL import Image
from transformers import DonutSwinConfig, DonutSwinModel, MBartConfig, MBartForCausalLM, VisionEncoderDecoderModel
from transformers.models.donut.processing_donut import DonutProcessor
from transformers.models.nougat import tokenization_nougat_fast as nougat_text

from _fixture import Comparison, flat, load, parse_args, save

FIXTURE = "tests/AiDotNet.Tests/UnitTests/Document/ReferenceData/donut_reference.json"
HEIGHT, WIDTH, VOCABULARY, POSITIONS = 16, 12, 14, 10
RATE, PEAK, WARMUP, STEPS = 0.1, 0.01, 1, 4
DECAY, FACTOR, EVERY, LAST = 0.05, 0.5, 1, 0.004
MEAN, DEVIATION = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


def build(tied):
    encoder = DonutSwinModel(DonutSwinConfig(image_size=[HEIGHT, WIDTH], patch_size=2, embed_dim=4, depths=[2, 2], num_heads=[1, 2],
                                             window_size=2, mlp_ratio=2.0, drop_path_rate=0.0, layer_norm_eps=1e-5), add_pooling_layer=False)
    decoder = MBartForCausalLM(MBartConfig(vocab_size=VOCABULARY, max_position_embeddings=POSITIONS, d_model=12, decoder_layers=2,
                                           decoder_attention_heads=2, decoder_ffn_dim=18, dropout=0.0, attention_dropout=0.0,
                                           activation_function="gelu", scale_embedding=True, is_decoder=True, is_encoder_decoder=False,
                                           add_cross_attention=True, add_final_layer_norm=True, tie_word_embeddings=tied))
    decoder.config.tie_word_embeddings = tied
    if not tied:
        decoder.lm_head.weight = torch.nn.Parameter(decoder.lm_head.weight.detach().clone())
    return VisionEncoderDecoderModel(encoder=encoder, decoder=decoder).to(torch.float64).eval()


def normalized(pages):
    return (pages - torch.tensor(MEAN).double().view(1, 3, 1, 1)) / torch.tensor(DEVIATION).double().view(1, 3, 1, 1)


def scores(model, pages, tokens):
    return model(pixel_values=pages, decoder_input_ids=tokens, use_cache=False).logits


def loss_of(model, pages, texts):
    """The texts hold a prompt's id i as -1 - i; prompts and padding are not scored."""
    ids = torch.where(texts < 0, -1 - texts, texts)
    labels = torch.where((texts < 0) | (texts == 1), torch.full_like(texts, -100), texts)[:, 1:]
    return torch.nn.functional.cross_entropy(scores(model, pages, ids[:, :-1]).reshape(-1, VOCABULARY), labels.reshape(-1), ignore_index=-100)


def write(model, page, read):
    """What greedy decoding writes after the tokens it has read, without <unk> and the end token."""
    prompt = len(read)
    while len(read) < POSITIONS:
        last = scores(model, page, torch.tensor([read]))[0, -1]
        last[3] = -math.inf
        read.append(int(last.argmax()))
        if read[-1] == 2:
            break
    return [token for token in read[prompt:] if token != 2]


def donut_rate(step):
    if step < WARMUP:
        return step / max(1, WARMUP)
    return max(0.0, 0.5 * (1 + math.cos(math.pi * (step - WARMUP) / max(1, STEPS - WARMUP))))


def nougat_rate(step):
    return max(FACTOR ** (step // EVERY), LAST / PEAK)


def run_model(name, tensors, data, out):
    tied = name != "nougat"
    model = build(tied)
    tensors = dict(tensors)
    if tied:
        tensors["decoder.lm_head.weight"] = tensors["decoder.model.decoder.embed_tokens.weight"]
    missing, unexpected = model.load_state_dict(tensors, strict=False)
    assert not unexpected and all("relative_position_index" in key for key in missing), (missing, unexpected)
    pages = normalized(torch.tensor(data["pages"], dtype=torch.float64).reshape(2, 3, HEIGHT, WIDTH))
    texts, start = torch.tensor(data["texts"]), torch.zeros((2, 1), dtype=torch.long)
    if name == "sgd":
        out["first_scores"] = scores(model, pages, start).reshape(-1).tolist()
        out["encoded"] = model.encoder(pages).last_hidden_state.reshape(-1).tolist()
        out["written"] = write(model, pages[:1], [0, 5])
    if name == "nougat":
        out["untied_scores"] = scores(model, pages, start).reshape(-1).tolist()
        out["untied_written"] = write(model, pages[:1], [0])
    parameters = list(model.parameters())
    if name == "sgd":
        optimizer, rate = torch.optim.SGD(parameters, lr=RATE), lambda step: 1.0
    elif name == "donut":
        optimizer, rate = torch.optim.Adam(parameters, lr=PEAK), donut_rate
    else:
        optimizer, rate = torch.optim.AdamW(parameters, lr=PEAK, weight_decay=DECAY), nougat_rate
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, rate)
    for step in range(1 if name == "sgd" else 3):
        optimizer.zero_grad()
        loss = loss_of(model, pages, texts)
        loss.backward()
        out[f"{name}_loss_{step}"] = float(loss.detach())
        optimizer.step()
        schedule.step()
    out[f"{name}_scores"] = scores(model, pages, start).detach().reshape(-1).tolist()


def scaled(image, height, width):
    """torchvision's resize of the shorter side, then Pillow's thumbnail, on floating-point values."""
    w, h = image.size
    shorter = min(height, width)
    size = (shorter, int(shorter * h / w)) if w <= h else (int(shorter * w / h), shorter)
    if min(w, h) != shorter:
        image = image.resize(size, Image.BILINEAR)
    image = image.copy()
    image.thumbnail((width, height), Image.BICUBIC, reducing_gap=None)
    return np.asarray(image, dtype=np.float64)


def margins(page):
    """Left, top, width and height of what Nougat keeps of an RGB page of bytes."""
    gray = np.array(Image.fromarray(page).convert("L")).astype(np.uint8)
    if gray.max() == gray.min():
        return [0, 0, gray.shape[1], gray.shape[0]]
    stretched = (gray - gray.min()) / (gray.max() - gray.min()) * 255
    rows, columns = np.where(stretched < 200)
    return [int(columns.min()), int(rows.min()), int(columns.max() - columns.min() + 1), int(rows.max() - rows.min() + 1)]


def stops_after(values):
    """How many scores Nougat's stopping rule reads; all of them if it never stops."""
    recent, variances, warned = [], [], False
    for size, value in enumerate(values, 1):
        recent = (recent + [value])[-15:]
        variances = (variances + [float(torch.var(torch.tensor(recent, dtype=torch.float64), 0)) / len(recent) if size > 1 else math.nan])[-200:]
        if size < 200:
            continue
        still = float(torch.var(torch.tensor(variances, dtype=torch.float64), 0)) < 0.015
        if still and warned:
            return size
        warned = still
    return len(values)


def kept(values):
    """How many written word pieces stay of a text that did not end; the authors count the start token, which is not one."""
    count = len(values)
    var = np.array([np.var(values[i:i + 15]) / 15 for i in range(count - 15)])
    if len(var) < 10:
        return count
    back = var[::-1]
    varvar = np.array([np.var(back[:i + 10]) for i in range(len(back) - 10)][::-1])
    small = np.where(varvar < 0.045)[0]
    if len(small) < 2 or not np.all(np.diff(small) < 2):
        return count
    index = int(min(max(small[0], 1) * 1.08 + 120, 4095))
    if index / count > 0.9:
        return count
    return 0 if small[0] < 30 else index - 1


def ratio(a, b):
    """Levenshtein.ratio: twice the longest common subsequence over both lengths."""
    if not a and not b:
        return 1.0
    row = [0] * (len(b) + 1)
    for c in a:
        diagonal = 0
        for j, d in enumerate(b, 1):
            above = row[j]
            row[j] = diagonal + 1 if c == d else max(above, row[j - 1])
            diagonal = above
    return 2 * row[-1] / (len(a) + len(b))


def cleaned(text, markdown):
    def no_dictionary():
        raise LookupError
    nougat_text.ratio = ratio
    nougat_text.nltk = types.SimpleNamespace(corpus=types.SimpleNamespace(words=types.SimpleNamespace(words=no_dictionary)))
    tokenizer = object.__new__(nougat_text.NougatTokenizerFast)
    return tokenizer.post_process_single(text, fix_markdown=markdown)


def markup(value, ordered):
    """json2token of Donut's code."""
    if isinstance(value, dict):
        if len(value) == 1 and "text_sequence" in value:
            return value["text_sequence"]
        return "".join(f"<s_{key}>{markup(value[key], ordered)}</s_{key}>" for key in (sorted(value, reverse=True) if ordered else value))
    if isinstance(value, list):
        return "<sep/>".join(markup(item, ordered) for item in value)
    value = str(value)
    return f"<{value}/>" if value == "paid" else value


def text_cases():
    long = "a sentence that says the same thing over and over again, "
    entry = lambda n: f"* [{n}] A. Author and B. Writer. A study of learned page readers. Journal of Pages, 2020."
    return [
        "# Title\n\nWe show that _x_ is small. See https://arxiv.org/abs/1706.03762 for more",
        "(3.1) \\[a = b\\]\n\\[c = d\\] (4)\n\\[e\\] (5a) \\[f\\]\nBold \\bm{x} and \\mbox{\\boldmath$y$}",
        "Text before\n\n## 3.1\n\nMore text.\n\n### Results",
        "## " + "a very long title " * 8 + "\nBody",
        "Intro text here. " + long * 6,
        "One. Two. " + "The end is near and it is always the same end! " * 5,
        "Paper text.\n\n## References\n\n" + "\n".join(entry(n) for n in range(1, 30)),
        "Paper text.\n\n## References\n\n* [1] C. First. Quite another title about rivers. 1999.\n" + "\n".join(entry(n) for n in range(2, 30)) + "\n\nNext page",
        "* first item * second item * third item\nplain - text - line",
        "- 1.1 one - 1.2.1 two - three words here\nEnd",
        "\\begin{table} \\begin{tabular}{l l} a & b \\\\ \\end{tabular} \\end{table} Table 1: Things",
        "Here \\begin{tabular}{cc} & \\\\ \\end{tabular} gone",
        "Footnote text\nFootnote 1: thanks: Funded by nobody.\n\nx\n\nFigure 2",
        "The value ,_a__b_, and [FOOTNOTE:3]note[ENDFOOTNOTE] end",
        "&" * 401 + "\nkept line",
        "```  x = 1\ny = 2  ```\n.\n#\nDone",
        "7",
        "",
    ]


def run_rules(data, out):
    wide = Image.fromarray(np.array(data["wide"], dtype=np.float32).reshape(9, 20))
    tall = Image.fromarray(np.array(data["wide"], dtype=np.float32).reshape(20, 9))
    out["wide_scaled"] = scaled(wide, HEIGHT, WIDTH).reshape(-1).tolist()
    out["tall_scaled"] = scaled(tall, HEIGHT, WIDTH).reshape(-1).tolist()
    page = np.array(data["bytes"], dtype=np.uint8).reshape(14, 11, 3)
    out["margins"] = margins(page)
    out["stops"] = [stops_after(values) for values in data["series"]]
    out["kept"] = [kept(np.array(values)) for values in data["series"]]
    out["cleaned"] = [cleaned(text, False) for text in data["written_texts"]]
    out["markdown"] = [cleaned(text, True) for text in data["written_texts"]]
    out["markup"] = [markup(json.loads(text), True) for text in data["documents"]]
    out["markup_in_order"] = [markup(json.loads(text), False) for text in data["documents"]]
    out["json"] = [json.dumps(read_markup(text), ensure_ascii=False, separators=(",", ":")) for text in data["markups"] + out["markup"]]


def read_markup(text):
    processor = object.__new__(DonutProcessor)
    return processor.token2json(text, added_vocab=["<paid/>"])


def inputs():
    generator = np.random.default_rng(3188)
    page = np.full((14, 11, 3), 250, dtype=np.int64) - generator.integers(0, 9, (14, 11, 3))
    page[3:9, 2:7] = generator.integers(0, 120, (6, 5, 3))
    page[11, 9] = [90, 200, 40]
    quiet = lambda count, spread: (20 + spread * generator.standard_normal(count))
    noisy = lambda count: 18 + 6 * generator.standard_normal(count)
    series = [noisy(300), np.concatenate([noisy(260), quiet(500, 0.01)]), quiet(420, 0.01), noisy(20), np.concatenate([noisy(500), quiet(60, 0.01)]),
              np.concatenate([noisy(120), quiet(300, 0.01), noisy(80)])]
    return {
        "wide": [round(float(v), 4) for v in generator.random(180)],
        "bytes": page.reshape(-1).tolist(),
        "series": [[round(float(v), 4) for v in values] for values in series],
        "written_texts": text_cases(),
        "documents": ['{"menu":[{"nm":"Tea","price":"3.50"},{"nm":"Cake"}],"total":{"cash":10,"tax":0.5,"tip":2.0},"state":"paid"}',
                      '{"text_sequence":"just text"}', '["a",["b","c"],true,null]', '{"b":{"a":{"c":"x"}},"a":[]}'],
        "markups": ["<s_a>1</s_a><s_b>2<sep/> 3</s_b>", "<s_a><s_b>x</s_b><sep/><s_b>y</s_b></s_a>", "<s_a>x</s_a><sep/><s_a>y</s_a>",
                    "<s_open>text <s_a>1</s_a>", "no fields", "<s_a></s_a>", "<s_state><paid/></s_state><s_x><other/></s_x>", "", "<s_A>1</s_a> rest"],
    }


def main():
    args = parse_args(__doc__)
    torch.manual_seed(3188)
    if args.write:
        model = build(tied=False)
        weights = {name: parameter for name, parameter in model.named_parameters()}
        with torch.no_grad():
            for parameter in weights.values():
                parameter.copy_((parameter if parameter.dim() == 1 else torch.randn_like(parameter) * 0.3).float().double())
        data = {"rate": RATE, "peak": PEAK, "warmup": WARMUP, "steps": STEPS, "decay": DECAY, "factor": FACTOR, "every": EVERY, "last": LAST,
                "pages": [round(v, 4) for v in torch.rand(2 * 3 * HEIGHT * WIDTH).tolist()],
                "texts": [[-1, -6, 9, 3, 2], [-1, 7, 2, 1, 1]],
                "weights": {k: {"shape": list(v.shape), "values": flat(v)} for k, v in weights.items()}, **inputs()}
    else:
        data = load(FIXTURE)
    tensors = {k: torch.tensor(v["values"], dtype=torch.float64).reshape(v["shape"]) for k, v in data["weights"].items()}
    out = {}
    for name in ("sgd", "donut", "nougat"):
        run_model(name, tensors, data, out)
    run_rules(data, out)
    if args.write:
        data["expected"] = out
        save(FIXTURE, data, __file__)
        return
    check = Comparison("donut")
    for key, value in out.items():
        if key in ("written", "untied_written", "stops", "kept", "margins", "cleaned", "markdown", "markup", "markup_in_order", "json"):
            assert data["expected"][key] == value, f"{key}: {value}"
        else:
            check.floats(key, data["expected"][key], value, relative_tolerance=1e-6)
    check.report(exact=False)


if __name__ == "__main__":
    main()
