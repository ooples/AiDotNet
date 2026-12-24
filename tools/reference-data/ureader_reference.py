"""Check the UReader v1 page prefix and cached generation against PyTorch on CPU.

The published evaluation uses X-PLUG/mPLUG-DocOwl f91a7685 UReader/configs/sft/release.yaml.
See pipeline/data_utils/processors/doc_processor.py (anchor_rank and
DocNewMultiScaleSFTProcessor) and mplug_owl/modeling_mplug_owl.py (post positions).
Model and precision notes are in mplug_docowl_reference.py. No weights are downloaded.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from mplug_docowl_reference import parameter, reference


ANCHORS = (
    (1, 1), (1, 2), (2, 1), (1, 3), (3, 1), (1, 4), (2, 2), (4, 1),
    (1, 5), (5, 1), (1, 6), (2, 3), (3, 2), (6, 1), (1, 7), (7, 1),
    (1, 8), (2, 4), (4, 2), (8, 1), (1, 9), (3, 3), (9, 1), (1, 10),
    (2, 5), (5, 2), (10, 1), (1, 11), (11, 1), (2, 6), (3, 4), (4, 3),
    (6, 2), (2, 7), (7, 2), (3, 5), (5, 3), (2, 8), (4, 4), (8, 2),
    (2, 9), (3, 6), (6, 3), (9, 2), (2, 10), (4, 5), (5, 4), (10, 2),
)
SIDE = 28


def grid(height, width):
    boxes = torch.tensor(ANCHORS, dtype=torch.long) * SIDE
    shape = boxes.clone()
    shape[:, 0] = (height / width) * boxes[:, 1].float()

    def iou(other):
        intersection = torch.minimum(boxes, other).prod(dim=1)
        union = boxes.prod(dim=1) + other.prod(dim=1) - intersection
        return intersection.float() / (union.float() + 1e-5)

    index = (100 * iou(shape) + iou(torch.tensor([[height, width]]))).argmax()
    return ANCHORS[index]


def tiles():
    height, width = 37, 73
    page = np.arange(3 * height * width, dtype=np.uint8).reshape(3, height, width)
    page = Image.fromarray(page.transpose(1, 2, 0))
    rows, columns = grid(height, width)

    def resize(r, c):
        pixels = page.resize((SIDE * c, SIDE * r), Image.Resampling.BICUBIC)
        return torch.tensor(np.asarray(pixels)).permute(2, 0, 1) / 255

    details = resize(rows, columns).reshape(3, rows, SIDE, columns, SIDE)
    detail_images = details.permute(1, 3, 0, 2, 4).flatten(0, 1)
    image = torch.cat((resize(1, 1).unsqueeze(0), detail_images))
    overview = max(max(pair) for pair in ANCHORS)
    coordinates = [(overview, overview)] + [(r, c) for r in range(rows) for c in range(columns)]
    row, col = (parameter(f"abstractor.cut_patch_embedding_{axis}.weight", 15, 8) for axis in "hw")
    positions = [(row[r] + col[c]) / 2 for r, c in coordinates]
    return image, positions


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    fixture = Path(__file__).resolve().parents[2] / "tests/AiDotNet.Tests/NeuralNetworks/ReferenceData/ureader_reference.json"
    result = reference(tiles)
    sizes = [(28, 28), (56, 56), (73, 37), (37, 73), (91, 123), (28, 308), (280, 56),
             (140, 112), (1, 3000), (114, 57), (19, 125), (104, 72), (104, 104)]
    result["grids"] = [dim for h, w in sizes for dim in (h, w, *grid(h, w))]
    if args.write:
        fixture.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    else:
        expected = json.loads(fixture.read_text(encoding="utf-8"))
        for key, actual in result.items():
            torch.testing.assert_close(torch.tensor(actual), torch.tensor(expected[key]), atol=1e-10, rtol=0)
