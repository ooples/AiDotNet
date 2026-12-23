"""Reference values of CausalVAE on images with labelled concepts.

Writes tests/AiDotNet.Tests/IntegrationTests/NeuralNetworks/ReferenceData/causal_vae_images_reference.json, read by
CausalVAEReferenceTests: the loss and its gradients, the parameters after two Adam steps without noise, the drawn images, and
interventions on every concept, of the authors' model for the pendulum images.

The authors' code has fixed sizes. To keep the file small, this script reads their source with smaller ones: images of 6 x 6
pixels with 4 channels, layers of 7, 6 and 5 units instead of 900, 300 and 1024, and 8 instead of 32 units in the small
networks. The noise of the loss is
recorded. The graph starts with the effects of the
pendulum: the first two concepts each cause the last two.

git clone https://github.com/huawei-noah/trustworthyAI
pip install torch==2.16.0
python scripts/reference-fixtures/causal_vae_images.py <trustworthyAI checkout>/research/CausalVAE
"""
import json
import pathlib
import sys
import tempfile
import types

import numpy as np
import torch

OUT = (pathlib.Path(__file__).resolve().parents[2] / "tests/AiDotNet.Tests/IntegrationTests/NeuralNetworks"
       / "ReferenceData/causal_vae_images_reference.json")
SIZES = [("96*96", "6*6"), ("900", "7"), ("300", "6"), ("1024", "5"), (", 32)", ", 8)"), ("(32,", "(8,")]


def small_copy(source, folder):
    """The authors' package with the smaller sizes; only the files that the pendulum model needs."""
    for name in ("codebase/utils.py", "codebase/models/mask_vae_pendulum.py", "codebase/models/nns/mask.py"):
        text = (source / name).read_text(encoding="utf-8")
        if name.endswith("mask.py"):
            for old, new in SIZES:
                assert old in text, old
                text = text.replace(old, new)
        path = folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    for package in ("codebase", "codebase/models"):
        (folder / package / "__init__.py").write_text("")
    (folder / "codebase/models/nns/__init__.py").write_text("from . import mask\n")


def dag_penalty(graph):
    """_h_A of the authors' utils.py, whose other imports are not needed here."""
    d = graph.size()[0]
    return torch.trace(torch.matrix_power(torch.eye(d) + graph * graph / d, d)) - d


def values(tensor):
    return tensor.detach().double().numpy().ravel().tolist()


def main():
    torch.set_default_dtype(torch.double)
    torch.manual_seed(5)
    with tempfile.TemporaryDirectory() as folder:
        small_copy(pathlib.Path(sys.argv[1]), pathlib.Path(folder))
        sys.path.insert(0, folder)
        # The authors' utils.py imports these, but nothing here calls them.
        for name in ("torchvision", "torchvision.datasets", "torchvision.transforms"):
            sys.modules[name] = types.ModuleType(name)
        sys.modules["torchvision"].datasets = sys.modules["torchvision.datasets"]
        sys.modules["torchvision"].transforms = sys.modules["torchvision.transforms"]
        from codebase import utils
        from codebase.models.mask_vae_pendulum import CausalVAE

        model = CausalVAE(z_dim=16)
        with torch.no_grad():
            model.dag.A.zero_()
            for cause, effect, weight in [(0, 2, 0.9), (0, 3, -0.6), (1, 2, 0.5), (1, 3, 0.7)]:
                model.dag.A[cause, effect] = weight

        rows = 3
        images = torch.rand(rows, 4, 6, 6)
        labels = torch.tensor([[10.0, 80.0, 5.0, 12.0], [-20.0, 120.0, 7.0, 8.0], [35.0, 95.0, 9.0, 14.0]])
        noises, draws = [], {"noise": True}

        def sample(mean, variance):
            noise = torch.randn(mean.size()) if draws["noise"] else torch.zeros(mean.size())
            draws["last"].append(noise)
            return mean + torch.sqrt(variance.clamp(min=0)) * noise

        utils.conditional_sample_gaussian = sample

        # In the order of AiDotNet's parameters: graph, attention, encoder, concept networks, label networks, decoders.
        # The encoder's last layer also has outputs for variances that the authors never use; they are left out.
        def parts(read):
            networks = [model.enc.net] + [getattr(model.mask_z, f"net{k}") for k in range(1, 5)]
            networks += [getattr(model.mask_u, f"net{k}") for k in range(1, 5)]
            networks += [getattr(model.dec, f"net{k}") for k in range(1, 5)]
            result = [read(model.dag.A), read(model.attn.M)]
            for network in networks:
                for layer in network:
                    if isinstance(layer, torch.nn.Linear):
                        weight, bias = read(layer.weight), read(layer.bias)
                        if network is model.enc.net and layer.out_features == 32:
                            weight, bias = weight[:16], bias[:16]
                        result += [weight.T, bias]
            return [values(part) for part in result]

        out = dict(images=values(images), labels=values(labels), start=parts(lambda p: p.data))
        with torch.no_grad():
            draws.update(noise=False, last=[])
            out["drawn"] = values(torch.sigmoid(model.negative_elbo_bound(images, labels)[3]))
            out["changed"] = []
            for concept in range(4):
                for value in (-0.8, 1.5):
                    logits = model.negative_elbo_bound(images, labels, concept, adj=value)[3]
                    out["changed"].append(dict(concept=concept, value=value, images=values(torch.sigmoid(logits))))

        def step(noise):
            draws.update(noise=noise, last=[])
            optimizer.zero_grad()
            loss = model.negative_elbo_bound(images, labels, sample=False)[0]
            cycles = dag_penalty(model.dag.A)
            loss = loss + 3 * cycles + 0.5 * cycles * cycles
            loss.backward()
            return loss.item()

        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, betas=(0.9, 0.999))
        out["loss"] = step(True)
        # The first draw is the noise of the concepts, [image, concept, feature]; the later ones have no effect.
        out["noise"] = values(draws["last"][0].permute(1, 0, 2))
        out["gradients"] = parts(lambda p: p.grad)
        out["stepLosses"] = []
        for _ in range(2):
            out["stepLosses"].append(step(False))
            optimizer.step()
        out["end"] = parts(lambda p: p.data)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out) + "\n", newline="\n")
    print(out["loss"], out["stepLosses"], len(out["start"]), OUT.stat().st_size)


if __name__ == "__main__":
    main()
