"""METER reference: the authors' modules (zdou0830/METER at f4f09345b26ee21add0a756d06598e3c04726345).

Builds a tiny METER from the authors' own classes -- clip_model.VisualTransformer, bert_model.BertEmbeddings,
BertAttention, BertIntermediate, BertOutput and BertCrossLayer, heads.Pooler -- and runs the steps of
METERTransformerSS.infer (meter_module.py) on a fixed image and fixed token ids, for co-attention and for the paper's
merged attention (Sec. 3.3: one stack of BERT layers over the concatenated streams). Every parameter is drawn from a
seeded normal, in float64. Records the parameters by name, the inputs and the pooled features in
tests/AiDotNet.Tests/UnitTests/VisionLanguage/ReferenceData/meter_reference.json.

Pass a checkout of the authors' repository with --meter. Their files import a few names from transformers 4.x that
the layers used here never call (docstring decorators, output classes, pruning helpers); stand-ins for those names are
installed before the import, so the authors' code runs unchanged. meter_module.py itself needs pytorch_lightning and
pretrained weights, so the eleven lines of infer() that wire the modules together are written out below.
Default: verify; --write: regenerate.
"""
import argparse
import importlib.util
import json
import logging
import os
import sys
import types
from collections import OrderedDict

import torch
from torch import nn

FIXTURE = "tests/AiDotNet.Tests/UnitTests/VisionLanguage/ReferenceData/meter_reference.json"
COMMIT = "f4f09345b26ee21add0a756d06598e3c04726345"

# The C# test builds METEROptions with these values.
TINY = {"image_size": 32, "patch": 16, "vision_dim": 8, "text_dim": 8, "fusion_dim": 8, "heads": 2,
        "vision_layers": 1, "text_layers": 1, "fusion_layers": 2, "vocab": 11, "max_length": 5}


def install_transformers_stand_ins():
    """The transformers 4.x names bert_model.py and heads.py import, for code paths these layers never take."""
    def module(name):
        m = types.ModuleType(name)
        sys.modules[name] = m
        return m

    def passthrough(*_args, **_kwargs):
        return lambda f: f

    root = module("transformers")
    activations = module("transformers.activations")
    activations.ACT2FN = {"gelu": nn.functional.gelu}
    file_utils = module("transformers.file_utils")
    file_utils.ModelOutput = OrderedDict
    for name in ("add_code_sample_docstrings", "add_start_docstrings", "add_start_docstrings_to_model_forward",
                 "replace_return_docstrings"):
        setattr(file_utils, name, passthrough)
    outputs = module("transformers.modeling_outputs")
    for name in ("BaseModelOutputWithPastAndCrossAttentions", "BaseModelOutputWithPoolingAndCrossAttentions",
                 "CausalLMOutputWithCrossAttentions", "MaskedLMOutput", "MultipleChoiceModelOutput",
                 "NextSentencePredictorOutput", "QuestionAnsweringModelOutput", "SequenceClassifierOutput",
                 "TokenClassifierOutput"):
        setattr(outputs, name, OrderedDict)
    modeling_utils = module("transformers.modeling_utils")

    class PreTrainedModel(nn.Module):
        def __init__(self, config, *args, **kwargs):
            super().__init__()
            self.config = config

    def apply_chunking_to_forward(forward_fn, chunk_size, chunk_dim, *input_tensors):
        # transformers' own behaviour for chunk_size 0, the value every config here has.
        assert chunk_size == 0
        return forward_fn(*input_tensors)

    modeling_utils.PreTrainedModel = PreTrainedModel
    modeling_utils.apply_chunking_to_forward = apply_chunking_to_forward
    modeling_utils.find_pruneable_heads_and_indices = None
    modeling_utils.prune_linear_layer = None
    utils = module("transformers.utils")
    utils.logging = types.SimpleNamespace(get_logger=logging.getLogger)
    module("transformers.models")
    module("transformers.models.bert")
    configuration = module("transformers.models.bert.configuration_bert")
    configuration.BertConfig = types.SimpleNamespace
    modeling_bert = module("transformers.models.bert.modeling_bert")
    modeling_bert.BertPredictionHeadTransform = None
    root.activations = activations


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def bert_config(width, heads, vocab, max_length):
    return types.SimpleNamespace(
        hidden_size=width, num_attention_heads=heads, intermediate_size=4 * width, hidden_act="gelu",
        hidden_dropout_prob=0.0, attention_probs_dropout_prob=0.0, layer_norm_eps=1e-12, is_decoder=False,
        add_cross_attention=True, chunk_size_feed_forward=0, position_embedding_type="absolute",
        max_position_embeddings=max_length, vocab_size=vocab, type_vocab_size=2, pad_token_id=0)


def compute(meter):
    install_transformers_stand_ins()
    modules = os.path.join(meter, "meter", "modules")
    clip = load(os.path.join(modules, "clip_model.py"), "meter_clip_model")
    bert = load(os.path.join(modules, "bert_model.py"), "meter_bert_model")
    heads = load(os.path.join(modules, "heads.py"), "meter_heads")
    # clip_model.LayerNorm only casts half-precision input to float32 and back; in float64 that cast would round the
    # input to float32, so its parent's forward (the same normalization without the cast) is used.
    clip.LayerNorm.forward = nn.LayerNorm.forward
    t = TINY

    class BertLayer(nn.Module):
        """transformers' BertLayer, from the authors' BertAttention, BertIntermediate and BertOutput."""
        def __init__(self, config):
            super().__init__()
            self.attention = bert.BertAttention(config)
            self.intermediate = bert.BertIntermediate(config)
            self.output = bert.BertOutput(config)

        def forward(self, hidden):
            attended = self.attention(hidden)[0]
            return self.output(self.intermediate(attended), attended)

    class Meter(nn.Module):
        def __init__(self, merged):
            super().__init__()
            self.merged = merged
            # The authors' Transformer builds layers - 1 residual blocks, so layers + 1 gives the C# model's count.
            self.vit_model = clip.VisualTransformer(t["image_size"], t["patch"], t["vision_dim"], t["vision_layers"] + 1,
                                                    t["heads"], 1, t["image_size"])
            text_config = bert_config(t["text_dim"], t["heads"], t["vocab"], t["max_length"])
            fusion_config = bert_config(t["fusion_dim"], t["heads"], t["vocab"], t["max_length"])
            self.text_embeddings = bert.BertEmbeddings(text_config)
            self.text_layers = nn.ModuleList([BertLayer(text_config) for _ in range(t["text_layers"])])
            self.cross_modal_text_transform = nn.Linear(t["text_dim"], t["fusion_dim"])
            self.cross_modal_image_transform = nn.Linear(t["vision_dim"], t["fusion_dim"])
            self.token_type_embeddings = nn.Embedding(2, t["fusion_dim"])
            if merged:
                self.merged_layers = nn.ModuleList([BertLayer(fusion_config) for _ in range(t["fusion_layers"])])
            else:
                self.cross_modal_image_layers = nn.ModuleList([bert.BertCrossLayer(fusion_config) for _ in range(t["fusion_layers"])])
                self.cross_modal_text_layers = nn.ModuleList([bert.BertCrossLayer(fusion_config) for _ in range(t["fusion_layers"])])
            self.cross_modal_image_pooler = heads.Pooler(t["fusion_dim"])
            self.cross_modal_text_pooler = heads.Pooler(t["fusion_dim"])

        def forward(self, img, text_ids):
            # METERTransformerSS.infer, image_token_type_idx = 1, every mask all ones.
            text_embeds = self.text_embeddings(input_ids=text_ids)
            for layer in self.text_layers:
                text_embeds = layer(text_embeds)
            text_embeds = self.cross_modal_text_transform(text_embeds)
            image_embeds = self.cross_modal_image_transform(self.vit_model(img, None))
            text_embeds = text_embeds + self.token_type_embeddings(torch.zeros_like(text_ids))
            image_embeds = image_embeds + self.token_type_embeddings(
                torch.ones(image_embeds.shape[:2], dtype=torch.long))
            x, y = text_embeds, image_embeds
            if self.merged:
                joint = torch.cat([x, y], dim=1)
                for layer in self.merged_layers:
                    joint = layer(joint)
                x, y = joint[:, :x.shape[1]], joint[:, x.shape[1]:]
            else:
                for text_layer, image_layer in zip(self.cross_modal_text_layers, self.cross_modal_image_layers):
                    x1 = text_layer(x, y, None, None)
                    y1 = image_layer(y, x, None, None)
                    x, y = x1[0], y1[0]
            return torch.cat([self.cross_modal_text_pooler(x), self.cross_modal_image_pooler(y)], dim=-1)

    cases = []
    for merged in (False, True):
        torch.manual_seed(5 if merged else 3)
        model = Meter(merged).double().eval()
        with torch.no_grad():
            for name, p in model.named_parameters():
                if name.endswith("LayerNorm.weight") or ".ln_" in name and name.endswith("weight"):
                    p.copy_(1 + 0.1 * torch.randn_like(p))
                else:
                    p.copy_(0.3 * torch.randn_like(p))
            img = torch.sin(0.37 * torch.arange(3 * t["image_size"] ** 2, dtype=torch.float64)).reshape(
                1, 3, t["image_size"], t["image_size"]) * 0.8
            ids = torch.tensor([[2, 5, 7]])
            pooled = model(img, ids)
        cases.append({
            "fusion": "SingleStream" if merged else "CoAttention",
            "image": img.flatten().tolist(),
            "ids": ids.flatten().tolist(),
            "pooled": pooled.flatten().tolist(),
            "parameters": {name: {"shape": list(p.shape), "values": p.detach().flatten().tolist()}
                           for name, p in model.named_parameters()},
        })
    return cases


def largest_difference(computed, stored, where="cases"):
    """The largest gap between two fixtures' numbers; raises if names, shapes, lengths or text differ."""
    if isinstance(computed, dict) and isinstance(stored, dict) and computed.keys() == stored.keys():
        return max((largest_difference(computed[k], stored[k], f"{where}.{k}") for k in computed), default=0.0)
    if isinstance(computed, list) and isinstance(stored, list) and len(computed) == len(stored):
        return max((largest_difference(a, b, f"{where}[{i}]") for i, (a, b) in enumerate(zip(computed, stored))), default=0.0)
    if isinstance(computed, (int, float)) and isinstance(stored, (int, float)):
        return abs(computed - stored)
    if computed == stored:
        return 0.0
    raise ValueError(f"the stored fixture differs at {where}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--meter", default=os.path.expanduser("~/source/repos/ref/METER"))
    args = parser.parse_args()
    cases = compute(args.meter)
    if args.write:
        os.makedirs(os.path.dirname(FIXTURE), exist_ok=True)
        with open(FIXTURE, "w", encoding="utf-8") as f:
            json.dump({"reference": f"zdou0830/METER {COMMIT} modules, float64", "tiny": TINY, "cases": cases}, f)
        print(f"wrote {len(cases)} cases")
        return
    with open(FIXTURE, encoding="utf-8") as f:
        stored = json.load(f)["cases"]
    worst = largest_difference(cases, stored)
    print(f"max difference {worst:.3g}")
    sys.exit(0 if worst < 1e-12 else 1)


if __name__ == "__main__":
    main()
