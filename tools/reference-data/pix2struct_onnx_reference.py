"""The random Pix2Struct of pix2struct_reference.py as an ONNX graph, exported by PyTorch.

The graph takes the inputs of the published exports (flattened_patches, attention_mask, decoder_input_ids) and gives logits; the
test compares it with the outputs in pix2struct_reference.json. Verifying runs the committed graph in ONNX's reference evaluator.
"""
import base64
import io

import numpy as np
import onnx
import torch
from onnx.reference import ReferenceEvaluator

import pix2struct_reference as reference
from _fixture import Comparison, load, parse_args, save

FIXTURE = "tests/AiDotNet.Tests/UnitTests/Document/ReferenceData/pix2struct_onnx_reference.json"


class Graph(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, flattened_patches, attention_mask, decoder_input_ids):
        return self.model(flattened_patches=flattened_patches, attention_mask=attention_mask, decoder_input_ids=decoder_input_ids,
                          decoder_attention_mask=torch.ones_like(decoder_input_ids)).logits


def main():
    args = parse_args(__doc__)
    source = load(reference.FIXTURE)
    pages = torch.tensor(source["pages"], dtype=torch.float64).reshape(2, 3, 8, 12)
    patches = reference.flattened(pages).float()
    if args.write:
        model = reference.build()
        model.load_state_dict({k: torch.tensor(v["values"]).reshape(v["shape"]) for k, v in source["weights"].items()}, strict=False)
        buffer = io.BytesIO()
        names = ["flattened_patches", "attention_mask", "decoder_input_ids"]
        torch.onnx.export(Graph(model.float()), (patches, torch.ones(2, 6, dtype=torch.long), torch.tensor([[0, 5, 2], [0, 7, 1]])), buffer,
                          input_names=names, output_names=["logits"], opset_version=17, dynamo=False,
                          dynamic_axes={"flattened_patches": {0: "batch", 1: "patches"}, "attention_mask": {0: "batch", 1: "patches"},
                                        "decoder_input_ids": {0: "batch", 1: "tokens"}, "logits": {0: "batch", 1: "tokens"}})
        data = {"graph": base64.b64encode(buffer.getvalue()).decode("ascii")}
    else:
        data = load(FIXTURE)
    graph = ReferenceEvaluator(onnx.load_from_string(base64.b64decode(data["graph"])))
    check = Comparison("pix2struct_onnx")
    for length in (1, 2):   # Another length than the exported one, on padded patches.
        tokens = np.zeros((2, length), dtype=np.int64)
        padded = np.concatenate([patches.numpy(), np.zeros((2, 2, patches.shape[2]), dtype=np.float32)], 1)
        mask = np.concatenate([np.ones((2, 6), dtype=np.int64), np.zeros((2, 2), dtype=np.int64)], 1)
        logits = graph.run(None, {"flattened_patches": padded, "attention_mask": mask, "decoder_input_ids": tokens})[0]
        check.floats(f"logits.{length}", source["expected"]["first_scores"], logits[:, 0].reshape(-1).tolist(), relative_tolerance=1e-4)
    check.report(exact=False)
    if args.write:
        save(FIXTURE, data, __file__)


if __name__ == "__main__":
    main()
