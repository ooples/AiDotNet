"""Times AiDotNet's image diffusion networks against diffusers' under torch.compile. The two alternate (ABBA, --rounds times), so
other work on the machine meets both in the same time window; on a GPU nothing else may compute.

    python compare.py --network sd35_medium --device cuda --layers 24 --batch 1 --side 128 --output result.json

One prediction and one training step (mean squared error, gradients clipped to norm 1, AdamW) in FP32 on equal networks and
shapes. PyTorch runs with the inductor backend, fused AdamW and foreach clipping. No kernel of these networks has a hand-written
Triton version to add: attention goes through scaled_dot_product_attention. The raw times are kept in the output.

"brushnet" is Stable Diffusion 1.5 with BrushNet. Only the second network is trained, as published. It needs a clone of
https://github.com/TencentARC/BrushNet, given with --brushnet-checkout, and has no --layers.

On a GPU the run stops when another process computes on it. Build the C# side in Release first; `--layers` shrinks the network,
and the result says so.
"""
import argparse
import json
import os
import pathlib
import statistics
import subprocess
import sys
import tempfile
import time

HERE = pathlib.Path(__file__).resolve().parent
# Layers, heads, position table, query and key norms, blocks with dual attention, single-stream blocks (FLUX.1 only): the
# published transformer configurations.
NETWORKS = {
    "sd3_medium": dict(layers=24, heads=24, position_table=192, qk_norm=False, dual_layers=0, single_layers=0),
    "sd35_medium": dict(layers=24, heads=24, position_table=384, qk_norm=True, dual_layers=13, single_layers=0),
    "sd35_large": dict(layers=38, heads=38, position_table=192, qk_norm=True, dual_layers=0, single_layers=0),
    "flux1_dev": dict(layers=19, heads=24, position_table=0, qk_norm=True, dual_layers=0, single_layers=38),
    "brushnet": dict(layers=0, heads=8, position_table=0, qk_norm=False, dual_layers=0, single_layers=0),
}


def brushnet(case):
    """The official networks, and what predicts with both from (latent, timestep, text, masked latent and kept area)."""
    import torch
    sys.path.insert(0, str(HERE.parents[1] / "tools/reference-data"))
    from brushnet_reference import load
    unet_type, brushnet_type, _ = load(case["brushnet_checkout"])

    class Both(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.unet = unet_type(sample_size=64, cross_attention_dim=768, attention_head_dim=case["heads"]).requires_grad_(False)
            self.brushnet = brushnet_type.from_unet(self.unet)
            self.brushnet.conv_in_condition.bias = torch.nn.Parameter(self.brushnet.conv_in_condition.bias.detach().clone())

        def forward(self, latent, timestep, text, condition):
            down, middle, up = self.brushnet(
                latent, timestep, encoder_hidden_states=text, brushnet_cond=condition, return_dict=False)
            return self.unet(
                latent, timestep, encoder_hidden_states=text, down_block_add_samples=list(down), mid_block_add_sample=middle,
                up_block_add_samples=list(up), return_dict=False)[0]

    return Both()


def run_torch(case, output):
    import torch
    from diffusers import FluxPipeline, FluxTransformer2DModel, SD3Transformer2DModel
    device = case["device"]
    torch.manual_seed(1)
    flux = case["single_layers"] > 0
    pooled_width = 768 if flux else 2048
    painting = case["brush_net"]
    model = brushnet(case).to(device) if painting else FluxTransformer2DModel(
        num_layers=case["layers"], num_single_layers=case["single_layers"], num_attention_heads=case["heads"],
        guidance_embeds=True).to(device) if flux else SD3Transformer2DModel(
        sample_size=128, patch_size=2, in_channels=16, out_channels=16, num_layers=case["layers"], attention_head_dim=64,
        num_attention_heads=case["heads"], joint_attention_dim=4096, caption_projection_dim=64 * case["heads"],
        pooled_projection_dim=2048, pos_embed_max_size=case["position_table"], qk_norm="rms_norm" if case["qk_norm"] else None,
        dual_attention_layers=tuple(range(case["dual_layers"]))).to(device)
    count = sum(p.numel() for p in model.parameters())
    compiled = torch.compile(model, backend="inductor")
    trained = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trained, lr=1e-4, weight_decay=0.01, fused=True)

    def wave(*shape):
        return torch.sin(0.37 * torch.arange(torch.Size(shape).numel(), dtype=torch.float64)).float().reshape(shape).to(device)

    channels = 4 if painting else 16
    latent, target = (wave(case["batch"], channels, case["side"], case["side"]) for _ in range(2))
    text, pooled = wave(case["batch"], case["text_tokens"], 768 if painting else 4096), wave(case["batch"], pooled_width)
    condition = wave(case["batch"], 5, case["side"], case["side"])
    timestep = torch.full((case["batch"],), 500.0, device=device)

    if flux:
        half = case["side"] // 2
        places = FluxPipeline._prepare_latent_image_ids(case["batch"], half, half, device, torch.float32)
        no_places = torch.zeros(case["text_tokens"], 3, device=device)
        guidance = torch.full((case["batch"],), 3.5, device=device)

    def forward():
        if painting:
            return compiled(latent, timestep, text, condition)
        if flux:
            tokens = compiled(
                hidden_states=FluxPipeline._pack_latents(latent, case["batch"], 16, case["side"], case["side"]),
                encoder_hidden_states=text, pooled_projections=pooled, timestep=timestep / 1000, img_ids=places, txt_ids=no_places,
                guidance=guidance, return_dict=False)[0]
            return FluxPipeline._unpack_latents(tokens, 8 * case["side"], 8 * case["side"], 8)
        return compiled(hidden_states=latent, encoder_hidden_states=text, pooled_projections=pooled, timestep=timestep, return_dict=False)[0]

    def predict():
        with torch.no_grad():
            return forward().flatten()[0].item()

    def train():
        optimizer.zero_grad(set_to_none=True)
        loss = torch.nn.functional.mse_loss(forward(), target)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trained, 1.0, foreach=True)
        optimizer.step()
        return trained[0].flatten()[0].item()

    def measure(step):
        for _ in range(case["warmup"]):
            step()
        times = []
        for _ in range(case["steps"]):
            start = time.perf_counter()
            step()
            times.append((time.perf_counter() - start) * 1000)
        return times

    result = {"parameters": count, "predict_ms": measure(predict), "train_ms": measure(train)}
    if device != "cpu":
        result["peak_device_bytes"] = torch.cuda.max_memory_allocated()
    pathlib.Path(output).write_text(json.dumps(result), encoding="utf-8")


def other_gpu_processes():
    query = ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"]
    if os.environ.get("CUDA_VISIBLE_DEVICES"):
        query.append("--id=" + os.environ["CUDA_VISIBLE_DEVICES"])
    return subprocess.run(query, capture_output=True, text=True, check=True).stdout.split()


def summary(samples):
    quartiles = statistics.quantiles(samples, n=20)
    return {"median": statistics.median(samples), "iqr": quartiles[14] - quartiles[4], "p95": quartiles[18], "n": len(samples)}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--network", choices=NETWORKS, default="sd35_medium")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--layers", type=int, help="fewer blocks than published")
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--side", type=int, default=128, help="latent height and width")
    parser.add_argument("--text-tokens", type=int, default=333)
    parser.add_argument("--brushnet-checkout", help="a clone of TencentARC/BrushNet, for --network brushnet")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--rounds", type=int, default=2, help="how often the ABBA order is repeated")
    parser.add_argument("--output", default="result.json")
    parser.add_argument("--torch-case", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.torch_case:
        run_torch(json.loads(args.torch_case), args.output)
        return 0

    case = dict(NETWORKS[args.network], device=args.device, batch=args.batch, side=args.side, text_tokens=args.text_tokens,
                warmup=args.warmup, steps=args.steps, brush_net=args.network == "brushnet", brushnet_checkout=args.brushnet_checkout)
    if case["brush_net"] and (args.layers or not args.brushnet_checkout):
        parser.error("--network brushnet needs --brushnet-checkout and takes no --layers")
    if args.layers:
        case["layers"], case["dual_layers"] = args.layers, min(args.layers, case["dual_layers"])
        # FLUX.1 has two single-stream blocks for every joint one.
        case["single_layers"] = 2 * args.layers if case["single_layers"] else 0
    program = HERE / "bin/Release/net10.0/AiDotNet.DiffusionTransformerSpeed.dll"
    commands = {
        "aidotnet": lambda out: ["dotnet", str(program), json.dumps(case), out],
        "torch": lambda out: [sys.executable, __file__, "--torch-case", json.dumps(case), "--output", out],
    }
    runs = {name: [] for name in commands}
    with tempfile.TemporaryDirectory() as folder:
        for index, name in enumerate(["aidotnet", "torch", "torch", "aidotnet"] * args.rounds):
            if args.device == "cuda" and (busy := other_gpu_processes()):
                raise SystemExit(f"Other processes compute on this GPU: {', '.join(busy)}.")
            out = os.path.join(folder, f"{index}.json")
            subprocess.run(commands[name](out), check=True)
            runs[name].append(json.loads(pathlib.Path(out).read_text(encoding="utf-8")))
    for phase in ("predict_ms", "train_ms"):
        for name, group in runs.items():
            print(f"{phase} {name}, median of each run: " + ", ".join(f"{statistics.median(run[phase]):.2f}" for run in group))
    if len({run["parameters"] for group in runs.values() for run in group}) != 1:
        raise SystemExit("The two networks have different parameter counts.")
    report = {"network": args.network, "published_depth": not args.layers or args.layers == NETWORKS[args.network]["layers"],
              "case": case, "runs": runs}
    for phase in ("predict_ms", "train_ms"):
        report[phase] = {name: summary([t for run in group for t in run[phase]]) for name, group in runs.items()}
        ours, theirs = report[phase]["aidotnet"]["median"], report[phase]["torch"]["median"]
        print(f"{phase}: AiDotNet {ours:.2f}, PyTorch compiled {theirs:.2f}, PyTorch / AiDotNet {theirs / ours:.2f}")
    pathlib.Path(args.output).write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
