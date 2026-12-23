"""Reference values for Pix2Pix and CycleGAN from the authors' implementation.

Usage: python image_translation_gan_reference.py <path to junyanz/pytorch-CycleGAN-and-pix2pix> <output directory>

Runs the repository's own Pix2PixModel and CycleGANModel (BSD licence) in float64 on small random networks and images and
writes, for each configuration, the starting weights, the losses and weights of the first training steps, the generated
images in training and evaluation mode, and the learning rate of each epoch.
"""

import json
import pathlib
import sys
import types

import torch

repo, target = sys.argv[1], pathlib.Path(sys.argv[2])
sys.path.insert(0, repo)
from models import networks  # noqa: E402
from models.cycle_gan_model import CycleGANModel  # noqa: E402
from models.pix2pix_model import Pix2PixModel  # noqa: E402

torch.set_default_dtype(torch.float64)
torch.set_num_threads(2)
STEPS = 2


def options(**changes):
    values = dict(
        isTrain=True, device=torch.device("cpu"), checkpoints_dir=".", name="", preprocess="none", direction="AtoB",
        input_nc=3, output_nc=2, ngf=1, ndf=2, netG="unet", netD="n_layers", n_layers_D=2, norm="batch", no_dropout=True,
        init_type="normal", init_gain=0.02, gan_mode="vanilla", lr=0.0002, beta1=0.5, lambda_L1=100.0, pool_size=0,
        lambda_A=10.0, lambda_B=10.0, lambda_identity=0.5, lr_policy="linear", epoch_count=1, n_epochs=3, n_epochs_decay=2,
        blocks=2, downs=5, padding="reflect", height=32, width=32, batch=2)
    values.update(changes)
    return types.SimpleNamespace(**values)


def small_generator(opt):
    """define_G only offers the full sizes (6 or 9 blocks, 7 or 8 downsamplings)."""
    def define(input_nc, output_nc, ngf, net, norm="batch", use_dropout=False, init_type="normal", init_gain=0.02):
        norm_layer = networks.get_norm_layer(norm_type=norm)
        if net == "unet":
            made = networks.UnetGenerator(input_nc, output_nc, opt.downs, ngf, norm_layer=norm_layer, use_dropout=use_dropout)
        else:
            made = networks.ResnetGenerator(input_nc, output_nc, ngf, norm_layer=norm_layer, use_dropout=use_dropout,
                                            n_blocks=opt.blocks, padding_type=opt.padding)
        networks.init_weights(made, init_type, init_gain)
        return made
    return define


def flat(values):
    return [float(f"{float(v):.12g}") for v in torch.as_tensor(values).detach().reshape(-1)]


def images(*shape):
    """Images in [-1, 1] with three decimals, which keeps the files small without rounding the inputs."""
    return torch.round((torch.rand(*shape) * 2 - 1) * 1000) / 1000


def weights(module):
    return [v for p in module.parameters() for v in flat(p)]


def run(model_class, names, changes, seed):
    torch.manual_seed(seed)
    opt = options(**changes)
    networks.define_G = small_generator(opt)
    model = model_class(opt)
    nets = {name: getattr(model, "net" + name) for name in names}
    # Larger weights than the published start, so that every term of the loss matters after a few steps.
    with torch.no_grad():
        for net in nets.values():
            for p in net.parameters():
                p.copy_(torch.round((torch.randn_like(p) * 0.2 + (1.0 if p.dim() == 1 else 0.0)) * 10000) / 10000)
            net.train()
    result = {"options": {k: v for k, v in changes.items()}, "before": {n: weights(net) for n, net in nets.items()}, "steps": []}
    for _ in range(STEPS):
        a = images(opt.batch, opt.input_nc, opt.height, opt.width)
        b = images(opt.batch, opt.output_nc, opt.height, opt.width)
        model.set_input({"A": a, "B": b, "A_paths": "", "B_paths": ""})
        model.optimize_parameters()
        step = {"a": flat(a), "b": flat(b), "lossG": float(model.loss_G), "after": {n: weights(net) for n, net in nets.items()}}
        if model_class is Pix2PixModel:
            step["lossD"] = float(model.loss_D)
            step["l1"] = float(model.loss_G_L1 / opt.lambda_L1)
        else:
            step["lossD"] = float(model.loss_D_A + model.loss_D_B)
            step["cycle"] = float(model.loss_cycle_A / opt.lambda_A + model.loss_cycle_B / opt.lambda_B)
        result["steps"].append(step)
    generator = nets[names[0]]
    image = images(1, opt.input_nc, opt.height, opt.width)
    discriminated = images(1, (opt.input_nc if model_class is CycleGANModel else opt.input_nc + opt.output_nc), opt.height, opt.width)
    with torch.no_grad():
        result["image"] = flat(image)
        result["evaluation"] = flat(generator.eval()(image))
        # Batch statistics, as test.py uses without --eval. Last, because this pass moves the running statistics.
        result["training"] = flat(generator.train()(image))
        judge = nets["D" if model_class is Pix2PixModel else "D_B"].eval()
        scores = judge(discriminated)
        result["judged"], result["scores"], result["scoreShape"] = flat(discriminated), flat(scores), list(scores.shape)
    scheduler = networks.get_scheduler(model.optimizer_G, opt)
    rates = []
    for _ in range(opt.n_epochs + opt.n_epochs_decay):
        rates.append(model.optimizer_G.param_groups[0]["lr"])
        scheduler.step()
    result["rates"] = rates
    return result


PIX2PIX = {
    "published": {},
    "resnet_instance_pixel_lsgan": dict(netG="resnet", norm="instance", netD="pixel", gan_mode="lsgan", height=16, width=16),
    "resnet_batch_replicate_wasserstein": dict(netG="resnet", padding="replicate", gan_mode="wgangp", height=16, width=20, lambda_L1=7.0),
    "unet_none_three_layers": dict(norm="none", n_layers_D=3),
}
CYCLEGAN = {
    "published": dict(netG="resnet", norm="instance", gan_mode="lsgan", output_nc=3, height=16, width=16),
    "weights_no_identity": dict(netG="resnet", norm="instance", gan_mode="vanilla", height=16, width=16, lambda_A=3.0,
                                lambda_B=8.0, lambda_identity=0.0, padding="zero"),
    "identity_unet": dict(gan_mode="lsgan", output_nc=3, lambda_A=4.0, lambda_B=6.0, lambda_identity=0.3),
}

target.mkdir(parents=True, exist_ok=True)
# init_type and init_gain only shape the starting weights, which are replaced above; the C# tests check them on their own.
pix2pix = {name: run(Pix2PixModel, ["G", "D"], changes, 10 + i) for i, (name, changes) in enumerate(PIX2PIX.items())}
cyclegan = {name: run(CycleGANModel, ["G_A", "G_B", "D_A", "D_B"], changes, 20 + i) for i, (name, changes) in enumerate(CYCLEGAN.items())}
for name, data in (("pix2pix_reference.json", pix2pix), ("cyclegan_reference.json", cyclegan)):
    (target / name).write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
    print(name, (target / name).stat().st_size)
