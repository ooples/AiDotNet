"""Medical SAM 2's own training code, run in float64 on the CPU: func_2d/function.py's train_sam (image sets) and
func_3d/function.py's (volumes) of MedicineToken/Medical-SAM2 at commit 18b0f5b, on a small SAM 2.

The authors' functions, network and optimizers run as published, on a copy of their package with these changes: CUDA
devices become the CPU, float32 and bfloat16 become float64, sizes written for 1024-pixel images follow the small model
(64 pixels), the compiled connected-components extension is replaced by scipy's, and dropout is 0. Their random draws (the
click, the memory drawn from the bank) are answered from this file and recorded.

The weights are not stored: weights() derives them from each tensor's name and shape, and the test does the same.

images: one epoch over seven images with batch size 1 and a bank of three memories. An image is one update; images 0 and
5 get a click. The authors pass a click as (row, column) where their prompt encoder reads (x, y); the clicks lie on the
diagonal, where both are the same point.
volumes: two updates on four slices, with boxes on slices 0 and 2; in the second volume slice 2 does not show the object.

Usage: python medicalsam2_training_reference.py [--write], with MEDICAL_SAM2 set to a checkout of the repository.
"""
import argparse
import importlib
import importlib.machinery
import os
import re
import shutil
import sys
import tempfile
import types
import warnings

import numpy as np
import torch

import _fixture
import _weight_start

FIXTURE = "tests/AiDotNet.Tests/ComputerVision/ReferenceData/medicalsam2_training_reference.json"
S, GRID, DIM, MEMORY = 64, 4, 64, 32
# SAM 2 creates this weight and, with directly_add_no_mem_embed as in every released configuration, never reads it.
UNREAD = "no_mem_pos_enc"
RATES = {"image": 1e-4, "maskDecoder": 1e-4, "memory": 1e-8}


def replace(text, pairs, name):
    for old, new in pairs:
        if old not in text:
            raise SystemExit(f"{name} no longer contains {old!r}")
        text = text.replace(old, new)
    return text


def stub(name, **members):
    module = types.ModuleType(name)
    module.__spec__ = importlib.machinery.ModuleSpec(name, None)
    module.__dict__.update(members)
    sys.modules[name] = module


def adapt(checkout, folder, parts, package, pairs):
    """Copies parts of a checkout into folder for a float64 run on the CPU at the fixture's size, applies the replacements
    of pairs, and puts the folder on the import path. package holds SAM 2."""
    pairs = {f"{package}/modeling/sam2_base.py": [("mlp_dim=2048", "mlp_dim=32")], **pairs}
    for part in parts:
        source = os.path.join(checkout, part)
        (shutil.copytree if os.path.isdir(source) else shutil.copy)(source, os.path.join(folder, part))
    for root, _, files in os.walk(folder):
        for name in files:
            if not name.endswith(".py"):
                continue
            path = os.path.join(root, name)
            with open(path, encoding="utf-8") as handle:
                text = handle.read()
            text = re.sub(r"\.cuda\([^()]*\)", "", text)
            text = text.replace("torch.device('cuda:' + str(args.gpu_device))", "torch.device('cpu')")
            text = re.sub(r"torch\.device\('cuda[^)]*\)|torch\.device\(\"cuda[^)]*\)", "torch.device('cpu')", text)
            text = text.replace('device="cuda"', 'device="cpu"').replace(".float()", ".double()")
            text = re.sub(r"torch\.(float32|bfloat16|float)\b", "torch.float64", text)
            text = text.replace("if torch.cuda.get_device_properties(0).major >= 8:", "if False:")
            relative = os.path.relpath(path, folder).replace(os.sep, "/")
            if relative == f"{package}/__init__.py":
                text = ""
            text = replace(text, pairs.get(relative, []), relative)
            with open(path, "w", encoding="utf-8") as handle:
                handle.write(text)

    sys.path.insert(0, folder)
    sys.argv = [sys.argv[0]]


def install(checkout, folder):
    """The authors' package, adapted as the module says."""
    adapt(checkout, folder, ("sam2_train", "func_2d", "func_3d", "conf", "cfg.py"), "sam2_train", {"func_2d/function.py": [
        ("feat_sizes = [(256, 256), (128, 128), (64, 64)]", f"feat_sizes = {[(4 * GRID,) * 2, (2 * GRID,) * 2, (GRID,) * 2]}"),
        (".reshape(B, -1, 64, 64)", f".reshape(B, -1, {GRID}, {GRID})")]})

    class Unused:
        def __init__(self, *_, **__):
            pass

    stub("monai")
    stub("monai.losses", DiceLoss=Unused, FocalLoss=Unused)
    for name in ("pandas", "matplotlib", "matplotlib.pyplot", "dateutil", "dateutil.tz"):
        try:
            importlib.import_module(name)
        except ImportError:
            stub(name)

    import scipy.ndimage
    misc = importlib.import_module("sam2_train.utils.misc")

    def components(mask):
        labels, areas = np.zeros(mask.shape, np.int64), np.zeros(mask.shape, np.int64)
        for index in np.ndindex(*mask.shape[:2]):
            labels[index], _ = scipy.ndimage.label(mask[index].numpy(), structure=np.ones((3, 3)))
            sizes = np.bincount(labels[index].reshape(-1))
            areas[index] = np.where(labels[index] > 0, sizes[labels[index]], 0)
        return torch.from_numpy(labels), torch.from_numpy(areas)

    misc.get_connected_components = components


def build(package, model, **overrides):
    """sam2_hiera_s.yaml at the fixture's sizes, made of package's modules."""
    def part(module, *names):
        loaded = importlib.import_module(f"{package}.modeling.{module}")
        return [getattr(loaded, name) for name in names]

    Hiera, = part("backbones.hieradet", "Hiera")
    FpnNeck, ImageEncoder = part("backbones.image_encoder", "FpnNeck", "ImageEncoder")
    MemoryAttention, MemoryAttentionLayer = part("memory_attention", "MemoryAttention", "MemoryAttentionLayer")
    CXBlock, Fuser, MaskDownSampler, MemoryEncoder = part("memory_encoder", "CXBlock", "Fuser", "MaskDownSampler", "MemoryEncoder")
    PositionEmbeddingSine, = part("position_encoding", "PositionEmbeddingSine")
    RoPEAttention, = part("sam.transformer", "RoPEAttention")

    def sine(channels):
        return PositionEmbeddingSine(num_pos_feats=channels, normalize=True, scale=None, temperature=10000)

    def rope(**more):
        return RoPEAttention(rope_theta=10000.0, feat_sizes=[GRID, GRID], embedding_dim=DIM, num_heads=1, downsample_rate=1,
                             dropout=0.0, **more)

    encoder = ImageEncoder(
        scalp=1,
        trunk=Hiera(embed_dim=8, num_heads=1, stages=[1, 1, 2, 1], global_att_blocks=[3], window_pos_embed_bkg_spatial_size=[7, 7],
                    window_spec=[4, 4, 4, 2]),
        neck=FpnNeck(position_encoding=sine(DIM), d_model=DIM, backbone_channel_list=[64, 32, 16, 8], fpn_top_down_levels=[2, 3],
                     fpn_interp_model="nearest"))
    attention = MemoryAttention(
        d_model=DIM, pos_enc_at_input=True, num_layers=2,
        layer=MemoryAttentionLayer(
            activation="relu", dim_feedforward=32, dropout=0.0, pos_enc_at_attn=False, d_model=DIM, pos_enc_at_cross_attn_keys=True,
            pos_enc_at_cross_attn_queries=False, self_attention=rope(), cross_attention=rope(rope_k_repeat=True, kv_in_dim=MEMORY)))
    memory = MemoryEncoder(
        out_dim=MEMORY, in_dim=DIM, position_encoding=sine(MEMORY),
        mask_downsampler=MaskDownSampler(embed_dim=DIM, kernel_size=3, stride=2, padding=1),
        fuser=Fuser(num_layers=2, layer=CXBlock(dim=DIM, kernel_size=7, padding=3, layer_scale_init_value=1e-6, use_dwconv=True)))
    return model(
        image_encoder=encoder, memory_attention=attention, memory_encoder=memory, num_maskmem=7, image_size=S,
        sigmoid_scale_for_mem_enc=20.0, sigmoid_bias_for_mem_enc=-10.0, use_mask_input_as_output_without_sam=True,
        directly_add_no_mem_embed=True, use_high_res_features_in_sam=True, multimask_output_in_sam=True,
        iou_prediction_use_sigmoid=True, use_obj_ptrs_in_encoder=True, add_tpos_enc_to_obj_ptrs=False,
        only_obj_ptrs_in_the_past_for_eval=True, pred_obj_scores=True, pred_obj_scores_mlp=True, fixed_no_obj_ptr=True,
        multimask_output_for_tracking=True, use_multimask_token_for_obj_ptr=True, multimask_min_pt_num=0, multimask_max_pt_num=1,
        use_mlp_for_obj_ptr_proj=True, compile_image_encoder=False, **overrides)


def build_as_authors(video):
    """As their build_sam2 (images) or build_sam2_video_predictor (volumes) does, with its overrides."""
    from sam2_train.modeling.sam2_base import SAM2Base
    from sam2_train.sam2_video_predictor import SAM2VideoPredictor

    more = {"sam_mask_decoder_extra_args": dict(dynamic_multimask_via_stability=True, dynamic_multimask_stability_delta=0.05,
                                                dynamic_multimask_stability_thresh=0.98)}
    if video:
        more.update(binarize_mask_from_pts_for_mem_enc=True, fill_hole_area=8)
    return build("sam2_train", SAM2VideoPredictor if video else SAM2Base, **more)


def uniform(seed, count):
    """count values in [-1, 1) of a linear congruential generator, which any language reproduces exactly."""
    out, state = np.empty(count), seed
    for i in range(count):
        state = (state * 1103515245 + 12345) % 2147483648
        out[i] = state / 1073741824 - 1
    return out


def weights(net):
    """Sets every tensor to offset + scale * uniform(seed) and returns the rule and shape of each."""
    rules = {}
    state = net.state_dict()
    for index, (name, tensor) in enumerate(state.items()):
        norm = tensor.dim() == 1 and "norm" in name and name.endswith("weight") or name.endswith("gamma")
        fan = int(np.prod(tensor.shape[1:])) if tensor.dim() > 1 else 1
        scale = 0.1 if tensor.dim() == 1 else round(1.7 / np.sqrt(fan), 4)
        # The first four stride-2 mask convolutions have their channel norms by position, not by name.
        channel_norm = tensor.dim() == 1 and name.endswith("weight") and not norm
        rule = {"shape": list(tensor.shape), "seed": 1000 + 7 * index, "scale": scale, "offset": 1.0 if norm or channel_norm else 0.0}
        if name == "sam_mask_decoder.pred_obj_score_head.layers.2.bias":
            rule["offset"] = 2.0                                                        # tracked frames find the object
        tensor.copy_(torch.from_numpy(rule["offset"] + scale * uniform(rule["seed"], tensor.numel())).reshape(tensor.shape))
        rules[name] = rule
    net.load_state_dict(state)
    net.get_parameter(UNREAD).register_hook(unread)
    del rules[UNREAD]
    return rules


def unread(_):
    raise AssertionError(f"{UNREAD} is read after all")


class Recorder(torch.optim.Adam):
    """The authors' optimizer, which also notes every gradient it uses and how far it moves each weight."""

    def __init__(self, net, parameters, lr):
        super().__init__(parameters, lr=lr, betas=(0.9, 0.999), eps=1e-08, weight_decay=0, amsgrad=False)
        self.named = [(n, p) for n, p in net.named_parameters() if any(p is q for g in self.param_groups for q in g["params"])]
        self.start = {n: p.detach().clone() for n, p in self.named}
        self.steps = []

    def total(self):
        """How far every weight has moved, in units of the reference rate."""
        return {n: (p.detach() - self.start[n]) / RATES["maskDecoder"] for n, p in self.named}

    def step(self, closure=None):
        before = {n: p.detach().clone() for n, p in self.named}
        gradients = {n: p.grad.detach().clone() for n, p in self.named if p.grad is not None}
        super().step(closure)
        self.steps.append((gradients, {n: (p.detach() - before[n]) / RATES["maskDecoder"] for n, p in self.named}))


def digest(tensor):
    v = tensor.detach().numpy().reshape(-1)
    i = np.arange(len(v))
    return [float((v * np.cos(i + 1)).sum()), float((v * np.sin(2 * i + 1)).sum()), float(np.sqrt((v * v).sum())), float(v[0]),
            float(v[len(v) // 2])]


def digests(tensors):
    return {name: digest(value) for name, value in tensors.items() if value.abs().max() > 0}


def picture(seed, count):
    y, x = np.mgrid[0:S, 0:S]
    return np.stack([[0.5 + 0.2 * np.sin((0.11 + 0.03 * c + 0.02 * t) * x + 0.17 * y + c + seed)
                      + 0.2 * np.cos((0.07 + 0.01 * seed) * x - (0.13 + 0.02 * t) * y + 2 * c) for c in range(3)] for t in range(count)])


def square(left, top, right, bottom):
    mask = np.zeros((S, S))
    mask[top:bottom, left:right] = 1
    return mask


class Losses:
    """The authors' BCEWithLogitsLoss, noting each value."""

    def __init__(self, loss):
        self.loss, self.values = loss, []

    def __call__(self, prediction, target):
        value = self.loss(prediction, target)
        self.values.append(value.item())
        return value


def images():
    function = importlib.import_module("func_2d.function")
    torch.manual_seed(0)
    net = build_as_authors(video=False)
    rules = weights(net)
    data, count = picture(0, 7), 7
    boxes = [[12 + 2 * t, 10 + 3 * t, 36 + t, 40 + 2 * t] for t in range(count)]
    clicks = {0: 20, 5: 30}
    uniforms = [0.35, 0.6, 0.85, 0.1, 0.5, 0.95]
    loader = []
    for t in range(count):
        point = clicks.get(t, 0)
        loader.append({"image": torch.from_numpy(data[t : t + 1]), "mask": torch.from_numpy(square(*boxes[t]))[None, None],
                       "pt": torch.tensor([[point, point]]), "p_label": torch.tensor([1]), "image_meta_dict": {"filename_or_obj": str(t)}})
        assert t not in clicks or square(*boxes[t])[point, point] == 1
    draws, drawn = iter(uniforms), []
    multinomial = torch.multinomial

    def draw(probabilities, num_samples, replacement):
        assert num_samples == 1 and replacement and probabilities.shape[0] == 1
        index = int((torch.cumsum(probabilities[0], 0) <= next(draws)).sum())
        drawn.append(min(index, probabilities.shape[1] - 1))
        return torch.tensor([[drawn[-1]]])

    torch.multinomial = draw
    function.criterion_G = Losses(function.criterion_G)
    assert float(function.criterion_G.loss.pos_weight) == 2
    optimizer = Recorder(net, net.parameters(), RATES["image"])
    args = types.SimpleNamespace(memory_bank_size=3, out_size=S, image_size=S, gpu_device=0)
    try:
        function.train_sam(args, net, optimizer, loader, 0, None)
    finally:
        torch.multinomial = multinomial
    print("2D losses", [round(v, 6) for v in function.criterion_G.values], "memories drawn", drawn)
    return {"boxes": boxes, "clicks": {str(k): v for k, v in clicks.items()}, "uniforms": uniforms, "bank": 3, "seed": 0,
            "losses": function.criterion_G.values,
            "gradients": [digests(g) for g, _ in optimizer.steps], "weights": digests(optimizer.total())}, rules


def volumes():
    function = importlib.import_module("func_3d.function")
    from func_3d.utils import generate_bbox
    torch.manual_seed(0)
    net = build_as_authors(video=True)
    rules = weights(net)
    count, seeds = 4, [1, 2]
    boxes = [[[14 + t, 12 + 2 * t, 40 + t, 38 + t] for t in range(count)], [[10 + 2 * t, 16, 34 + 2 * t, 44 + t] for t in range(count)]]
    boxes[1][2] = None
    loader = []
    for seed, sequence in zip(seeds, boxes):
        masks = [None if b is None else square(*b).astype(np.int64) for b in sequence]
        loader.append({
            "image": torch.from_numpy(picture(seed, count) * 255.0)[None],
            "label": [{} if m is None else {1: torch.from_numpy(m)[None, None]} for m in masks],
            "bbox": [{} if m is None else {1: torch.from_numpy(generate_bbox(m)).double()[None]} for m in masks],
            "image_meta_dict": {"filename_or_obj": [str(seed)]}})
    function.criterion_G = Losses(function.criterion_G)
    decoder = Recorder(net, list(net.sam_mask_decoder.parameters()), RATES["maskDecoder"])
    memory = Recorder(net, list(net.obj_ptr_proj.parameters()) + list(net.memory_encoder.parameters())
                      + list(net.memory_attention.parameters()) + list(net.mask_downsample.parameters()), RATES["memory"])
    args = types.SimpleNamespace(video_length=count, gpu_device=0, prompt="bbox", prompt_freq=2, train_vis=False)
    _, prompted, others = function.train_sam(args, net, decoder, memory, loader, 0)
    values = function.criterion_G.values
    losses = [(values[i] + values[i + 2]) / 2 + (values[i + 1] + values[i + 3]) / 2 for i in (0, count)]
    assert abs(sum(losses) / 2 - prompted - others) < 1e-12
    print("3D losses", [round(v, 6) for v in values])
    return {"boxes": boxes, "seeds": seeds, "losses": losses,
            "gradients": [digests({**dg, **mg}) for (dg, _), (mg, _) in zip(decoder.steps, memory.steps)],
            "weights": [digests({**dw, **mw}) for (_, dw), (_, mw) in zip(decoder.steps, memory.steps)]}, rules


def differences(a, b, path=""):
    if isinstance(a, dict) or isinstance(a, list):
        items = a.items() if isinstance(a, dict) else enumerate(a)
        if type(a) is not type(b) or len(a) != len(b):
            return [path]
        return [d for k, v in items for d in (differences(v, b[k], f"{path}/{k}") if not isinstance(b, dict) or k in b else [f"{path}/{k}"])]
    if isinstance(a, float) and isinstance(b, (int, float)):
        return [] if abs(a - b) <= 1e-9 * max(1, abs(a)) else [f"{path}: {a} {b}"]
    return [] if a == b else [f"{path}: {a} {b}"]


def starts():
    """How the authors' network starts when their build_sam2 gets no checkpoint; volumes use the same modules."""
    weights = _weight_start.collect(lambda: _weight_start.weights_of(build_as_authors(video=False)), 100)
    del weights[UNREAD]
    return {"source": "official", "code": "MedicineToken/Medical-SAM2 18b0f5b, build_sam2 without a checkpoint", "weights": weights}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--write", action="store_true", help="rewrite the fixture (default: verify it)")
    args = parser.parse_args()
    checkout = os.environ.get("MEDICAL_SAM2")
    if not checkout:
        raise SystemExit("set MEDICAL_SAM2 to a checkout of MedicineToken/Medical-SAM2 at 18b0f5b")
    warnings.filterwarnings("ignore")
    torch.set_default_dtype(torch.float64)
    with tempfile.TemporaryDirectory() as folder:
        install(checkout, folder)
        result = {"source": "https://github.com/MedicineToken/Medical-SAM2/tree/18b0f5bcea75cb0c212d652ff22ad063bf39ee3a", "rates": RATES}
        result["images"], result["weights"] = images()
        result["volumes"], rules = volumes()
        assert rules == result["weights"]
        result["start"] = starts()
    if args.write:
        _fixture.save(FIXTURE, result, __file__)
        return 0
    stored = _fixture.load(FIXTURE)
    wrong = [d for key in result for d in differences(result[key], stored.get(key), key)]
    print("\n".join(wrong[:20]) or "fixture matches")
    return 1 if wrong else 0


if __name__ == "__main__":
    sys.exit(main())
