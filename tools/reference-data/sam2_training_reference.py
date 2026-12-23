"""SAM 2's own training code (facebookresearch/sam2 at commit 2b90b9f, training/), run in float64 on the CPU on a small SAM 2.

Medical SAM 2's paper trains with SAM 2's recipe. The repository's prompt simulation and tracking (SAM2Train), its loss
(MultiStepMultiMasksAndIous) and its optimizer construction (construct_optimizer, layer_decay_param_modifier,
GradientClipper) run as published, with the settings of its one training configuration except these, which the paper gives
or the size asks for: SAM 2 rather than 2.1, Hiera-S's layer decay of 0.8, two corrective clicks instead of seven, no
dropout or stochastic depth, and a cosine schedule of ten updates.

The network, its weights and the changes for a CPU run are those of medicalsam2_training_reference.py. The random draws
are answered from this file and recorded in the order and form our training makes them.

Three updates: four frames with a box and corrective clicks on two of them, the object missing on the last; four frames
with the mask given on two; and one frame with clicks.

Usage: python sam2_training_reference.py [--write], with SAM2 set to a checkout of the repository.
"""
import argparse
import importlib
import os
import sys
import tempfile
import types
import warnings

import numpy as np
import torch

import _fixture
import medicalsam2_training_reference as shared

FIXTURE = "tests/AiDotNet.Tests/ComputerVision/ReferenceData/sam2_training_reference.json"
S, STEPS, CLICKS = shared.S, 10, 2
RATE, ENCODER_RATE = 3e-4, 6e-5


class Draws:
    """Stands in for SAM2Train's generator: answers from a list and records each draw as [bound, value]; bound 0 is a
    uniform number in 0..1."""

    def __init__(self, answers):
        self.answers, self.log = iter(answers), []

    def random(self):
        self.log.append([0, next(self.answers)])
        return self.log[-1][1]

    def integers(self, low, high, endpoint):
        assert endpoint
        value = next(self.answers)
        assert low <= value <= high
        self.log.append([int(high - low + 1), int(value - low)])
        return value

    def choice(self, values, count, replace):
        assert not replace
        left, chosen = list(values), []
        for _ in range(count):
            index = next(self.answers)
            self.log.append([len(left), index])
            chosen.append(left.pop(index))
        return np.array(chosen, dtype=int)


def optimizer_of(net):
    from omegaconf import OmegaConf
    from training.optimizer import construct_optimizer, layer_decay_param_modifier

    cosine, constant = "fvcore.common.param_scheduler.CosineParamScheduler", "fvcore.common.param_scheduler.ConstantParamScheduler"
    options = OmegaConf.create({
        "lr": [{"scheduler": {"_target_": cosine, "start_value": RATE, "end_value": RATE / 10}},
               {"scheduler": {"_target_": cosine, "start_value": ENCODER_RATE, "end_value": ENCODER_RATE / 10},
                "param_names": ["image_encoder.*"]}],
        "weight_decay": [{"scheduler": {"_target_": constant, "value": 0.1}},
                         {"scheduler": {"_target_": constant, "value": 0.0}, "param_names": ["*bias*"], "module_cls_names": ["torch.nn.LayerNorm"]}]})
    modifier = OmegaConf.create({"_target_": f"{layer_decay_param_modifier.__module__}.layer_decay_param_modifier", "_partial_": True,
                                 "layer_decay_value": 0.8, "apply_to": "image_encoder.trunk",
                                 "overrides": [{"pattern": "*pos_embed*", "value": 1.0}]})
    return construct_optimizer(net, OmegaConf.create({"_target_": "torch.optim.AdamW"}), options, [modifier])


def compute():
    from training.loss_fns import MultiStepMultiMasksAndIous
    from training.model import sam2 as official
    from training.optimizer import GradientClipper

    net = shared.build("sam2", official.SAM2Train, prob_to_use_pt_input_for_train=0.5, prob_to_use_box_input_for_train=0.5,
                       prob_to_sample_from_gt_for_train=0.1, num_frames_to_correct_for_train=2, rand_frames_to_correct_for_train=True,
                       add_all_frames_to_correct_as_cond=True, num_init_cond_frames_for_train=2, rand_init_cond_frames_for_train=True,
                       num_correction_pt_per_frame=CLICKS)
    rules = shared.weights(net)
    net.train()
    objective = MultiStepMultiMasksAndIous({"loss_mask": 20, "loss_dice": 1, "loss_iou": 1, "loss_class": 1}, supervise_all_iou=True,
                                           iou_use_l1_loss=True, pred_obj_scores=True, focal_gamma_obj_score=0.0, focal_alpha_obj_score=-1.0)
    optimizer, clip = optimizer_of(net), GradientClipper(0.1, 2)
    torch.manual_seed(3)
    sample, box = official.get_next_point, official.sample_box_points

    def click(gt_masks, pred_masks, method):
        assert method == "uniform"
        points, labels = sample(gt_masks, pred_masks, method)
        truth = gt_masks.reshape(-1)
        predicted = torch.zeros_like(truth) if pred_masks is None else pred_masks.reshape(-1)
        candidates = truth != predicted if (truth != predicted).any() else ~truth
        pixel = int(points[0, 0, 1]) * S + int(points[0, 0, 0])
        assert candidates[pixel]
        net.rng.log.append([int(candidates.sum()), int(candidates[:pixel].sum())])
        return points, labels

    def corners(masks):
        noise = iter([0.8, 0.3, 0.1, 0.65])
        values = [next(noise) for _ in range(4)]
        net.rng.log.extend([0, v] for v in values)
        rand = torch.rand
        torch.rand = lambda *_, **__: torch.tensor(values).reshape(1, 1, 4)
        try:
            return box(masks)
        finally:
            torch.rand = rand

    official.get_next_point, official.sample_box_points = click, corners
    mean, std = (np.array(v).reshape(1, 3, 1, 1) for v in ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)))
    updates = [
        # clicks or box, one prompted frame, two corrected, a box, the second corrected frame; then each corrective click
        dict(seed=1, boxes=[[14 + t, 12 + 2 * t, 40 + t, 38 + t] for t in range(3)] + [None], answers=[0.2, 1, 2, 0.3, 1, 0.5, 0.05, 0.6, 0.7]),
        # the mask, two prompted frames, which one
        dict(seed=2, boxes=[[10 + 2 * t, 16, 34 + 2 * t, 44 + t] for t in range(4)], answers=[0.7, 2, 1]),
        # one frame: always clicks, a click rather than a box, two corrective clicks
        dict(seed=3, boxes=[[20, 18, 45, 40]], answers=[0.9, 0.8, 0.4, 0.3])]
    result = []
    for index, update in enumerate(updates):
        count = len(update["boxes"])
        masks = torch.from_numpy(np.stack([np.zeros((S, S)) if b is None else shared.square(*b) for b in update["boxes"]]) > 0)[:, None]
        net.rng = Draws(update["answers"])
        before = {n: p.detach().clone() for n, p in net.named_parameters()}
        outputs = net(types.SimpleNamespace(
            flat_img_batch=torch.from_numpy((shared.picture(update["seed"], count) - mean) / std), masks=masks, num_frames=count,
            flat_obj_to_img_idx=[torch.tensor([t]) for t in range(count)]))
        assert next(net.rng.answers, None) is None, "an answer was not used"
        loss = objective(outputs, masks)["core_loss"]
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        gradients = {n: p.grad.detach().clone() for n, p in net.named_parameters() if p.grad is not None}
        clip(net)
        optimizer.step_schedulers(index / STEPS, index)
        optimizer.optimizer.step()
        moved = {n: (p.detach() - before[n]) / RATE for n, p in net.named_parameters()}
        print(f"update {index}: loss {loss.item():.6f}, {len(gradients)} of {len(moved)} weights reached")
        # Our training first decides whether to play the sequence backwards, which SAM 2 leaves to its data loader.
        draws = ([[0, 0.9]] if count > 1 else []) + net.rng.log
        result.append({"seed": update["seed"], "boxes": update["boxes"], "draws": draws, "loss": loss.item(),
                       "gradients": shared.digests(gradients), "weights": shared.digests(moved)})
    return {"source": "https://github.com/facebookresearch/sam2/tree/2b90b9f5ceec907a1c18123530e92e794ad901a4", "rate": RATE, "steps": STEPS,
            "clicks": CLICKS, "weights": rules, "updates": result}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--write", action="store_true", help="rewrite the fixture (default: verify it)")
    args = parser.parse_args()
    checkout = os.environ.get("SAM2")
    if not checkout:
        raise SystemExit("set SAM2 to a checkout of facebookresearch/sam2 at 2b90b9f")
    warnings.filterwarnings("ignore")
    torch.set_default_dtype(torch.float64)
    with tempfile.TemporaryDirectory() as folder:
        shared.adapt(checkout, folder, ("sam2", "training"), "sam2", {})
        # The trainer around these parts needs a cluster; the loss only takes a name from it.
        shared.stub("training.trainer", CORE_LOSS_KEY="core_loss")
        shared.stub("tensordict", tensorclass=lambda cls: cls)
        result = compute()
    if args.write:
        _fixture.save(FIXTURE, result, __file__)
        return 0
    stored = _fixture.load(FIXTURE)
    wrong = [d for key in result for d in shared.differences(result[key], stored.get(key), key)]
    print("\n".join(wrong[:20]) or "fixture matches")
    return 1 if wrong else 0


if __name__ == "__main__":
    sys.exit(main())
