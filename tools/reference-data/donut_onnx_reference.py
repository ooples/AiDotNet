"""The random Donut of donut_reference.py as an ONNX graph, exported by PyTorch.

The graph takes pixel_values and decoder_input_ids and gives logits; the test
compares it with the outputs in donut_reference.json. Verifying runs the committed graph in ONNX's reference evaluator.
"""
import base64
import io

import numpy as np
import onnx
import torch
from onnx.reference import ReferenceEvaluator

import donut_reference as reference
from _fixture import Comparison, load, parse_args, save

FIXTURE = "tests/AiDotNet.Tests/UnitTests/Document/ReferenceData/donut_onnx_reference.json"


class Graph(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, pixel_values, decoder_input_ids):
        return self.model(pixel_values=pixel_values, decoder_input_ids=decoder_input_ids, use_cache=False).logits


def compact(model):
    """Drops what only names things, which is most of the exported file."""
    graph, short = model.graph, {}
    assert not any(attribute.HasField("g") for node in graph.node for attribute in node.attribute)
    fixed = {value.name for value in [*graph.input, *graph.output]}
    name = lambda old: old if not old or old in fixed else short.setdefault(old, f"v{len(short)}")
    for node in graph.node:
        node.ClearField("name")
        node.ClearField("doc_string")
        del node.metadata_props[:]
        node.input[:], node.output[:] = [name(i) for i in node.input], [name(o) for o in node.output]
    for tensor in graph.initializer:
        tensor.name = name(tensor.name)
    del graph.value_info[:]
    return model.SerializeToString()


def main():
    args = parse_args(__doc__)
    source = load(reference.FIXTURE)
    pages = reference.normalized(torch.tensor(source["pages"], dtype=torch.float64).reshape(2, 3, reference.HEIGHT, reference.WIDTH)).float()
    if args.write:
        model = reference.build(tied=True)
        weights = {k: torch.tensor(v["values"]).reshape(v["shape"]) for k, v in source["weights"].items()}
        weights["decoder.lm_head.weight"] = weights["decoder.model.decoder.embed_tokens.weight"]
        model.load_state_dict(weights, strict=False)
        buffer = io.BytesIO()
        torch.onnx.export(Graph(model.float()), (pages, torch.tensor([[0, 5, 2], [0, 7, 1]])), buffer,
                          input_names=["pixel_values", "decoder_input_ids"], output_names=["logits"], opset_version=17, dynamo=False,
                          dynamic_axes={"pixel_values": {0: "batch"}, "decoder_input_ids": {0: "batch", 1: "tokens"},
                                        "logits": {0: "batch", 1: "tokens"}})
        data = {"graph": base64.b64encode(compact(onnx.load_from_string(buffer.getvalue()))).decode("ascii")}
    else:
        data = load(FIXTURE)
    graph = ReferenceEvaluator(onnx.load_from_string(base64.b64decode(data["graph"])))
    check = Comparison("donut_onnx")
    for length in (1, 2):   # Another length than the exported one.
        for count in (1, 2):
            logits = graph.run(None, {"pixel_values": pages[:count].numpy(), "decoder_input_ids": np.zeros((count, length), dtype=np.int64)})[0]
            check.floats(f"logits.{length}.{count}", source["expected"]["first_scores"][:count * reference.VOCABULARY],
                         logits[:, 0].reshape(-1).tolist(), relative_tolerance=1e-4)
    check.report(exact=False)
    if args.write:
        save(FIXTURE, data, __file__)


if __name__ == "__main__":
    main()
