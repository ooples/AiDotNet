"""Writes the PyTorch float32 references that catalog entries are checked against.

For every entry in ``index.json`` (or the IDs given with ``--only``), this downloads the pinned revision's config,
tokenizer files and safetensors into ``<out>/<owner>__<name>/`` and writes ``ref_logits.f32``: the float32 logits
Hugging Face Transformers produces for token IDs ``[1, 2, 3]``, row-major ``[3, vocab]``. ``ModelHubCatalogParityTests``
then loads the same files through ``PretrainedSource.Safetensors`` and compares every logit.

    python catalog/v1/verify_catalog.py --out D:/catalog-refs
    set AIDOTNET_CATALOG_DIR=D:/catalog-refs
    dotnet test --filter FullyQualifiedName~ModelHubCatalogParityTests
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM

TOKENS = [1, 2, 3]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, help="directory that receives one folder per checkpoint")
    parser.add_argument("--index", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "index.json"))
    parser.add_argument("--only", nargs="*", default=None, help="model IDs to process (default: every entry)")
    args = parser.parse_args()

    with open(args.index, encoding="utf-8") as f:
        entries = json.load(f)
    if args.only:
        entries = [e for e in entries if e["modelId"] in set(args.only)]

    torch.manual_seed(0)
    for entry in entries:
        model_id, revision = entry["modelId"], entry["revision"]
        folder = os.path.join(args.out, model_id.replace("/", "__"))
        snapshot_download(
            model_id,
            revision=revision,
            local_dir=folder,
            allow_patterns=["*.json", "*.safetensors", "tokenizer.model", "*.txt"],
        )
        model = AutoModelForCausalLM.from_pretrained(folder, torch_dtype=torch.float32)
        model.eval()
        with torch.no_grad():
            logits = model(torch.tensor([TOKENS])).logits[0].float().numpy()
        np.ascontiguousarray(logits, dtype=np.float32).tofile(os.path.join(folder, "ref_logits.f32"))
        with open(os.path.join(folder, "ref_meta.json"), "w", encoding="utf-8") as f:
            json.dump({"modelId": model_id, "revision": revision, "tokens": TOKENS,
                       "shape": list(logits.shape), "transformers": __import__("transformers").__version__,
                       "torch": torch.__version__}, f, indent=2)
        print(f"{model_id}@{revision[:12]}: logits {list(logits.shape)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
