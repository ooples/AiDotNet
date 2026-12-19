"""SAM-family references: MobileSAM, EdgeSAM, SlimSAM, EfficientSAM and MedSAM against their official code.

Each model is built from its official repository's own modules, at a small size, the way its build function builds the
released model:

- mobilesam (ChaoningZhang/MobileSAM, mobile_sam/modeling): TinyViT (widths 16, 24, 32, 40; depths 1, 1, 2, 1; heads
  -, 2, 2, 4; windows -, 3, 3, 3, so every stage pads its grid to whole windows) on 64-pixel images. The released
  TinyViT keeps its last merge at stride 1 because its last width is 320 (stride_c = 1 for 320, 448 and 576); the
  narrower test width gets the same stride by setting it on that convolution. forward_features' hardcoded 64x64 view is
  the 1024-pixel grid; here it is the 4x4 grid. SAM's prompt encoder and mask decoder from the same repository.
- edgesam (chongzhou96/EdgeSAM, edge_sam/modeling): RepViT with fuse=True over an eight-block table of the m1 form
  (widths 8, 16, 24, 32; SE on alternate blocks; stride 2 entering each stage), the stride-16 and bicubically upsampled
  stride-32 stages fused by 1x1 convolutions; SAM's prompt encoder and mask decoder from the same repository.
- slimsam (czg1225/SlimSAM, segment_anything): SAM's ViT with the pruned MLP width (width 24, MLP 40, 2 heads, 3 blocks,
  window 4, block 1 global, relative positions); SAM's prompt encoder and mask decoder from the same repository.
- efficientsam (yformer/EfficientSAM, efficient_sam): the plain ViT (width 16, 2 heads, 2 blocks; the 224-pixel
  pretraining position table with its cls token, bicubically resized to the grid), EfficientSAM's prompt encoder and
  its GELU decoder with a GroupNorm upscaling, run through EfficientSam.preprocess and predict_masks (bilinear resize of
  the image to the square, prompts padded with invalid points to six, bicubic resize of the masks to the image).
- medsam (bowang-lab/MedSAM, segment_anything): SAM's ViT (width 32, 2 heads, 2 blocks, block 1 global), prompt encoder
  and mask decoder, run as MedSAM_Inference.py runs them on an image already at the encoder size (its skimage resize is
  then the identity): min-max normalization to [0, 1] with no pixel mean and std, a box prompt, a single mask, the
  sigmoid of the low-resolution logits resized bilinearly to the image. Its skimage.transform.resize(order=3,
  anti_aliasing=True, preserve_range=True) is recorded on its own, upscaling and downscaling. The training loss is train_one_gpu.py's:
  MONAI DiceLoss(sigmoid=True, squared_pred=True, reduction="mean") plus BCEWithLogitsLoss on the logits resized to the
  image, the prompt encoder frozen.

The neck and decoder are narrowed to 16 channels (the released models' 256; the MobileSAM and EdgeSAM necks hardcode
256, so the test replaces the neck with the same four modules at 16). Weights are float32 values run in float64, with
every BatchNorm's affine parameters and running statistics, TinyViT's attention biases and the zero-initialized
position tables randomized; BatchNorm runs in eval mode. The fixture records the state dict, inputs, the image
embedding, the outputs for each prompt set with multimask output on and off, a loss (the mean of every low-resolution
logit squared plus every IoU prediction squared; MedSAM's training loss), and that loss after one plain SGD step
(lr 0.1) on every trainable parameter.

Usage: python sam_family_reference.py MODEL --refs DIR [--write]. DIR holds the official repositories' sources:
MobileSAM-master, EdgeSAM-master, EfficientSAM-main, SlimSAM-master and MedSAM-main (each as downloaded from GitHub),
read with timm, loralib and scikit-image installed. Default: verify; --write: regenerate
tests/AiDotNet.Tests/ComputerVision/ReferenceData/MODEL_reference.json.
"""
import argparse
import importlib
import inspect
import json
import os
import sys
import types

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _fixture  # noqa: E402

# Resolved from the repository root (this script's grandparent), so verify and --write read and replace the tracked
# fixture whether the command runs from the repository root or from tools/reference-data.
FIXTURE = "tests/AiDotNet.Tests/ComputerVision/ReferenceData/{}_reference.json"
# Relative to max(1, |stored value|), for every recomputed number; keys, shapes and labels are compared exactly.
RELATIVE_TOLERANCE = 1e-9
REPOS = {
    "mobilesam": ("MobileSAM-master", "mobile_sam"),
    "edgesam": ("EdgeSAM-master", "edge_sam"),
    "slimsam": ("SlimSAM-master", "segment_anything"),
    "efficientsam": ("EfficientSAM-main", "efficient_sam"),
    "medsam": ("MedSAM-main", "segment_anything"),
}


def find_repo(refs, folder):
    for root, dirs, _ in os.walk(refs):
        if folder in dirs:
            return os.path.join(root, folder)
    raise FileNotFoundError(f"{folder} not found under {refs}")


def package(repo, name):
    """Imports a repository's modeling modules without running its package __init__ (which imports demo and export
    dependencies): the package and its modeling subpackage are registered as namespaces over their folders."""
    for key in [k for k in sys.modules if k == name or k.startswith(name + ".")]:
        del sys.modules[key]
    root = os.path.join(repo, name)
    for full, path in ((name, root), (name + ".modeling", os.path.join(root, "modeling"))):
        module = types.ModuleType(full)
        module.__path__ = [path]
        sys.modules[full] = module
    return lambda sub: importlib.import_module(f"{name}.{sub}")


def neck(cin, cout, LayerNorm2d):
    import torch.nn as nn
    return nn.Sequential(nn.Conv2d(cin, cout, 1, bias=False), LayerNorm2d(cout),
                         nn.Conv2d(cout, cout, 3, padding=1, bias=False), LayerNorm2d(cout))


def sam_parts(mod, prompt_dim, grid, image):
    from functools import partial  # noqa: F401
    pe = mod("modeling.prompt_encoder").PromptEncoder(embed_dim=prompt_dim, image_embedding_size=(grid, grid),
                                                      input_image_size=(image, image), mask_in_chans=8)
    transformer = mod("modeling.transformer").TwoWayTransformer(depth=2, embedding_dim=prompt_dim, mlp_dim=32, num_heads=2)
    decoder = mod("modeling.mask_decoder").MaskDecoder(num_multimask_outputs=3, transformer=transformer,
                                                        transformer_dim=prompt_dim, iou_head_depth=3, iou_head_hidden_dim=16)
    return pe, decoder


def build(model, repo):
    import torch
    torch.manual_seed(3)
    if model == "mobilesam":
        mod = package(repo, "mobile_sam")
        tiny = mod("modeling.tiny_vit_sam")
        encoder = tiny.TinyViT(img_size=64, in_chans=3, num_classes=1000, embed_dims=[16, 24, 32, 40], depths=[1, 1, 2, 1],
                               num_heads=[1, 2, 2, 4], window_sizes=[3, 3, 3, 3], mlp_ratio=4., drop_rate=0.,
                               drop_path_rate=0.0, use_checkpoint=False, mbconv_expand_ratio=4.0, local_conv_size=3,
                               layer_lr_decay=0.8)
        encoder.layers[2].downsample.conv2.c.stride = (1, 1)
        encoder.neck = neck(40, 16, mod("modeling.common").LayerNorm2d)

        def features(self, x):
            x = self.patch_embed(x)
            for layer in self.layers:
                x = layer(x)
            b, n, c = x.size()
            g = int(round(n ** 0.5))
            return self.neck(x.view(b, g, g, c).permute(0, 3, 1, 2))

        encoder.forward_features = types.MethodType(features, encoder)
        pe, decoder = sam_parts(mod, 16, 4, 64)
        sam = mod("modeling.sam").Sam(image_encoder=encoder, prompt_encoder=pe, mask_decoder=decoder)
    elif model == "edgesam":
        mod = package(repo, "edge_sam")
        rep = mod("modeling.rep_vit")
        rep.RepViT.arch_settings["test"] = [
            [3, 2, 8, 1, 0, 1], [3, 2, 8, 0, 0, 1],
            [3, 2, 16, 0, 0, 2], [3, 2, 16, 1, 0, 1],
            [3, 2, 24, 0, 1, 2], [3, 2, 24, 1, 1, 1],
            [3, 2, 32, 0, 1, 2], [3, 2, 32, 1, 1, 1],
        ]
        encoder = rep.RepViT(arch="test", img_size=64, upsample_mode="bicubic", fuse=True)
        common = mod("modeling.common")
        encoder.fuse_stage2 = torch.nn.Conv2d(24, 16, kernel_size=1, bias=False)
        encoder.fuse_stage3 = common.OpSequential([torch.nn.Conv2d(32, 16, kernel_size=1, bias=False),
                                                   common.UpSampleLayer(factor=2, mode="bicubic")])
        encoder.neck = neck(16, 16, common.LayerNorm2d)
        pe, decoder = sam_parts(mod, 16, 4, 64)
        # edge_sam/modeling/sam.py imports mmdet, mmengine and EfficientDet for its optional RPN head (not built here);
        # empty stand-ins let the module load.
        for name, attrs in {"mmdet": [], "mmdet.models": [], "mmdet.models.dense_heads": ["RPNHead", "CenterNetUpdateHead"],
                            "mmdet.models.necks": ["FPN"], "projects": [], "projects.EfficientDet": ["efficientdet"],
                            "mmengine": ["ConfigDict"]}.items():
            stub = sys.modules.setdefault(name, types.ModuleType(name))
            for attr in attrs:
                setattr(stub, attr, None)
        sam = mod("modeling.sam").Sam(image_encoder=encoder, prompt_encoder=pe, mask_decoder=decoder)
    elif model in ("slimsam", "medsam"):
        mod = package(repo, "segment_anything")
        from functools import partial
        kwargs = dict(img_size=64, patch_size=16, in_chans=3, out_chans=16, qkv_bias=True,
                      norm_layer=partial(torch.nn.LayerNorm, eps=1e-6), use_abs_pos=True, use_rel_pos=True,
                      rel_pos_zero_init=True, global_attn_indexes=(1,), mlp_ratio=4.0)
        if model == "slimsam":
            kwargs.update(embed_dim=24, depth=3, num_heads=2, window_size=4, mlp_dim=40)
        else:
            kwargs.update(embed_dim=32, depth=2, num_heads=2, window_size=3)
        encoder = mod("modeling.image_encoder").ImageEncoderViT(**kwargs)
        pe, decoder = sam_parts(mod, 16, 4, 64)
        sam = mod("modeling.sam").Sam(image_encoder=encoder, prompt_encoder=pe, mask_decoder=decoder)
        if model == "medsam":
            sam.pixel_mean.zero_()
            sam.pixel_std.fill_(1.0)
    else:
        mod = package(repo, "efficient_sam")
        for key in [k for k in sys.modules if k.startswith("efficient_sam")]:
            del sys.modules[key]
        module = types.ModuleType("efficient_sam")
        module.__path__ = [os.path.join(repo, "efficient_sam")]
        sys.modules["efficient_sam"] = module
        es = importlib.import_module("efficient_sam.efficient_sam")
        dec = importlib.import_module("efficient_sam.efficient_sam_decoder")
        enc = importlib.import_module("efficient_sam.efficient_sam_encoder")
        tw = importlib.import_module("efficient_sam.two_way_transformer")
        gelu = torch.nn.GELU
        encoder = enc.ImageEncoderViT(img_size=64, patch_size=16, in_chans=3, patch_embed_dim=16,
                                      normalization_type="layer_norm", depth=2, num_heads=2, mlp_ratio=4.0,
                                      neck_dims=[16, 16], act_layer=gelu)
        sam = es.EfficientSam(
            image_encoder=encoder,
            prompt_encoder=dec.PromptEncoder(embed_dim=16, image_embedding_size=(4, 4), input_image_size=(64, 64)),
            decoder_max_num_input_points=6,
            mask_decoder=dec.MaskDecoder(
                transformer_dim=16,
                transformer=tw.TwoWayTransformer(depth=2, embedding_dim=16, num_heads=2, mlp_dim=32, activation=gelu,
                                                 normalize_before_activation=False),
                num_multimask_outputs=3, activation=gelu, normalization_type="layer_norm",
                normalize_before_activation=False, iou_head_depth=3 - 1, iou_head_hidden_dim=16,
                upscaling_layer_dims=[4, 2]),
            pixel_mean=[0.485, 0.456, 0.406], pixel_std=[0.229, 0.224, 0.225])
    return sam.double().eval()


SAM_PROMPTS = [
    {"name": "points", "points": [[10.0, 20.0], [50.5, 33.0]], "labels": [1, 0]},
    {"name": "box", "box": [8.0, 12.0, 50.0, 60.0]},
    {"name": "box_point", "box": [8.0, 12.0, 50.0, 60.0], "points": [[30.0, 40.0]], "labels": [1]},
    {"name": "box_mask", "box": [8.0, 12.0, 50.0, 60.0], "mask": True},
]
EFFICIENT_PROMPTS = [
    {"name": "points", "points": [[10.0, 20.0], [50.5, 33.0]], "labels": [1, 0]},
    {"name": "box", "box": [8.0, 12.0, 50.0, 40.0]},
    {"name": "box_point", "box": [8.0, 12.0, 50.0, 40.0], "points": [[30.0, 25.0]], "labels": [1]},
]


def randomize(sam, g):
    import torch
    with torch.no_grad():
        for name, p in list(sam.named_parameters()) + list(sam.named_buffers()):
            # The pixel mean and std are the model's constants, not weights: kept at their float64 values, as SAM's own
            # fixture (sam_reference.py) keeps them and as the C# network holds them.
            if not p.is_floating_point() or name in ("pixel_mean", "pixel_std"):
                continue
            if "rel_pos" in name or name.endswith("pos_embed") or "attention_biases" in name:
                p.copy_(0.1 * torch.randn(p.shape, generator=g))
            elif ".bn." in name and name.endswith("running_var"):
                p.copy_(0.5 + torch.rand(p.shape, generator=g))
            elif ".bn." in name and (name.endswith("running_mean") or name.endswith("bias")):
                p.copy_(0.1 * torch.randn(p.shape, generator=g))
            elif ".bn." in name and name.endswith("weight"):
                p.copy_(1.0 + 0.2 * torch.randn(p.shape, generator=g))
            p.copy_(p.float().double())
    # TinyViT's Attention caches attention_biases[:, idxs] as `ab` when it enters eval mode, which build() did before the
    # biases above were drawn; re-entering eval mode gathers the randomized biases (as sgd() does after its step).
    sam.train()
    sam.eval()


def float64_patches():
    import torch
    torch.set_default_dtype(torch.float64)
    # The prompt encoders cast point coordinates and their position grid to float32 (.to(torch.float),
    # dtype=float32): floors for half-precision training. In this float64 run they stay float64.
    to, ones = torch.Tensor.to, torch.ones
    torch.Tensor.to = lambda self, *a, **k: self if (a and a[0] is torch.float32 and self.dtype == torch.float64) else to(self, *a, **k)
    torch.ones = lambda *a, **k: ones(*a, **{**k, "dtype": torch.float64} if k.get("dtype") is torch.float32 else k)


def sgd(sam, loss):
    import torch
    loss.backward()
    with torch.no_grad():
        for p in sam.parameters():
            if p.grad is not None:
                p -= 0.1 * p.grad
    # TinyViT caches its gathered attention biases in eval mode; refresh them from the stepped table.
    sam.train()
    sam.eval()


def compute_sam_style(sam, g):
    import torch
    state = {k: v.detach().flatten().tolist() for k, v in sam.state_dict().items() if v.is_floating_point()
             and not k.startswith(("image_encoder.head.", "image_encoder.norm_head."))}
    image = (255 * torch.rand(3, 64, 56, generator=g)).float().double()
    low_mask = torch.randn(1, 1, 16, 16, generator=g).float().double()

    def run():
        embedding = sam.image_encoder(sam.preprocess(image[None]))
        dense_pe = sam.prompt_encoder.get_dense_pe()
        results = []
        for p in SAM_PROMPTS:
            points = (torch.tensor([p["points"]]), torch.tensor([p["labels"]])) if "points" in p else None
            boxes = torch.tensor([p["box"]]) if "box" in p else None
            masks = low_mask if p.get("mask") else None
            sparse, dense = sam.prompt_encoder(points=points, boxes=boxes, masks=masks)
            for multi in (True, False):
                args = dict(image_embeddings=embedding, image_pe=dense_pe, sparse_prompt_embeddings=sparse,
                            dense_prompt_embeddings=dense)
                if "num_multimask_outputs" in inspect.signature(sam.mask_decoder.forward).parameters:
                    # EdgeSAM's decoder takes the mask count (3 or 1) and also returns its distillation targets.
                    logits, iou = sam.mask_decoder(num_multimask_outputs=3 if multi else 1, **args)[:2]
                else:
                    logits, iou = sam.mask_decoder(multimask_output=multi, **args)
                results.append((p["name"], multi, logits, iou,
                                sam.postprocess_masks(logits, input_size=(64, 56), original_size=(64, 56))))
        return embedding, results

    embedding, results = run()
    loss = sum((r[2] ** 2).mean() + (r[3] ** 2).mean() for r in results)
    sgd(sam, loss)
    with torch.no_grad():
        after = sum((r[2] ** 2).mean() + (r[3] ** 2).mean() for r in run()[1]).item()
    return {"state": state, "image": image.flatten().tolist(), "image_shape": [3, 64, 56],
            "low_res_mask": low_mask.flatten().tolist(), "prompts": SAM_PROMPTS,
            "embedding": embedding.detach().flatten().tolist(),
            "results": [{"prompt": n, "multimask": m, "logits": l.detach().flatten().tolist(),
                         "logits_shape": list(l.shape), "iou": i.detach().flatten().tolist(),
                         "masks": u.detach().flatten().tolist()} for n, m, l, i, u in results],
            "loss": loss.item(), "loss_after_sgd": after}


def compute_efficient(sam, g):
    import torch
    state = {k: v.detach().flatten().tolist() for k, v in sam.state_dict().items() if v.is_floating_point()
             and not k.startswith(("image_encoder.head.", "image_encoder.norm_head."))}
    # EfficientSam.preprocess takes a [0, 1] image; the C# model takes 0..255 pixels and scales mean and std by 255.
    image = (255 * torch.rand(3, 50, 60, generator=g)).float().double()

    def run():
        embedding = sam.get_image_embeddings(image[None] / 255)
        results = []
        for p in EFFICIENT_PROMPTS:
            pts, labels = list(p.get("points", [])), list(p.get("labels", []))
            if "box" in p:
                pts += [p["box"][:2], p["box"][2:]]
                labels += [2, 3]
            points = torch.tensor([[pts]])
            labels = torch.tensor([[labels]], dtype=torch.float64)
            for multi in (True, False):
                low, iou = sam.predict_masks(embedding, points, labels, multi, 50, 60)
                full, _ = sam.predict_masks(embedding, points, labels, multi, 50, 60, 50, 60)
                results.append((p["name"], multi, low[0], iou[0], full[0]))
        return embedding, results

    embedding, results = run()
    loss = sum((r[2] ** 2).mean() + (r[3] ** 2).mean() for r in results)
    sgd(sam, loss)
    with torch.no_grad():
        after = sum((r[2] ** 2).mean() + (r[3] ** 2).mean() for r in run()[1]).item()
    return {"state": state, "image": image.flatten().tolist(), "image_shape": [3, 50, 60],
            "prompts": EFFICIENT_PROMPTS, "embedding": embedding.detach().flatten().tolist(),
            "results": [{"prompt": n, "multimask": m, "logits": l.detach().flatten().tolist(),
                         "logits_shape": list(l.shape), "iou": i.detach().flatten().tolist(),
                         "masks": u.detach().flatten().tolist()} for n, m, l, i, u in results],
            "loss": loss.item(), "loss_after_sgd": after}


def compute_medsam(sam, g):
    import torch
    import torch.nn.functional as F
    state = {k: v.detach().flatten().tolist() for k, v in sam.state_dict().items() if v.is_floating_point()
             and not k.startswith("pixel_")}
    # A uint8 image already at the encoder size (MedSAM_Inference.py's resize is then the identity).
    image = torch.floor(256 * torch.rand(3, 64, 64, generator=g)).double()
    box = [6.0, 9.0, 47.0, 52.0]
    mask = (torch.rand(1, 1, 64, 64, generator=g) > 0.6).double()
    for p in sam.prompt_encoder.parameters():
        p.requires_grad_(False)

    def run():
        img = (image - image.min()) / torch.clip(image.max() - image.min(), min=1e-8)
        embedding = sam.image_encoder(img[None])
        box_1024 = torch.tensor([box]) / torch.tensor([64, 64, 64, 64]) * 64
        sparse, dense = sam.prompt_encoder(points=None, boxes=box_1024[:, None, :], masks=None)
        low, _ = sam.mask_decoder(image_embeddings=embedding, image_pe=sam.prompt_encoder.get_dense_pe(),
                                  sparse_prompt_embeddings=sparse, dense_prompt_embeddings=dense, multimask_output=False)
        probability = F.interpolate(torch.sigmoid(low), size=(64, 64), mode="bilinear", align_corners=False)
        logits = F.interpolate(low, size=(64, 64), mode="bilinear", align_corners=False)
        p = torch.sigmoid(logits)
        intersection = (p * mask).sum(dim=(2, 3))
        denominator = (p * p).sum(dim=(2, 3)) + (mask * mask).sum(dim=(2, 3))
        dice = (1.0 - (2.0 * intersection + 1e-5) / (denominator + 1e-5)).mean()
        bce = F.binary_cross_entropy_with_logits(logits, mask)
        return embedding, probability, logits, dice + bce

    embedding, probability, logits, loss = run()
    sgd(sam, loss)
    with torch.no_grad():
        after = run()[3].item()
    # MedSAM_Inference.py's resize of an image to the encoder square, upscaling and downscaling (anti-aliased).
    import numpy as np
    from skimage import transform
    resizes = []
    for h, w, size in ((37, 53, 64), (130, 90, 64)):
        source = np.floor(256 * torch.rand(h, w, 3, generator=g).numpy()).astype(np.uint8)
        resized = transform.resize(source, (size, size), order=3, preserve_range=True, anti_aliasing=True)
        resizes.append({"input": source.transpose(2, 0, 1).astype(np.float64).flatten().tolist(), "shape": [3, h, w],
                        "size": size, "output": resized.transpose(2, 0, 1).flatten().tolist()})
    return {"state": state, "image": image.flatten().tolist(), "box": box, "mask": mask.flatten().tolist(),
            "resizes": resizes,
            "embedding": embedding.detach().flatten().tolist(), "probability": probability.detach().flatten().tolist(),
            "logits": logits.detach().flatten().tolist(), "loss": loss.item(), "loss_after_sgd": after}


def compute(model, refs):
    import torch
    folder, _ = REPOS[model]
    repo = find_repo(refs, folder)
    float64_patches()
    sam = build(model, repo)
    g = torch.Generator().manual_seed(4)
    randomize(sam, g)
    if model == "efficientsam":
        return compute_efficient(sam, g)
    if model == "medsam":
        return compute_medsam(sam, g)
    return compute_sam_style(sam, g)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=sorted(REPOS))
    parser.add_argument("--refs", required=True)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    result = compute(args.model, args.refs)
    fixture = _fixture.fixture_path(FIXTURE.format(args.model))
    if args.write:
        os.makedirs(os.path.dirname(fixture), exist_ok=True)
        # Atomic: serialized to a temporary file beside the fixture, then os.replace; a failure leaves it unchanged.
        _fixture.write_json(fixture, result)
        print("wrote", fixture, round(result["loss"], 9), round(result["loss_after_sgd"], 9))
        return
    # The whole fixture: every key, shape and label exactly, every number within RELATIVE_TOLERANCE; a mismatch lists
    # the differing fields in fixture order (the first one first) and exits with code 1.
    _fixture.write_or_verify(fixture, result, write=False, relative_tolerance=RELATIVE_TOLERANCE)


if __name__ == "__main__":
    main()
