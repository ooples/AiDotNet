"""PyTorch twin of the "medical-sam2" and "medical-sam2-volume" rows (MedicalSam2Row in PilotRows.cs): Medical SAM 2 (Zhu et al.
2024) with SAM 2's published training. The networks are transformers' Sam2VideoModel; the prompts, the clicks, the memory bank,
the tracking and the loss are written here."""

import math

import torch
import torch.nn.functional as F
from torch import nn

NO_OBJECT = -1024.0


class Draws:
    """The random numbers of a step's prompts and clicks: a linear congruential generator that PilotRows.cs has too, so both
    sides prompt the same frames in the same way and a step costs the same number of clicks."""

    def __init__(self, seed: int) -> None:
        self.state = seed

    def random(self) -> float:
        self.state = (self.state * 1103515245 + 12345) % 2147483648
        return self.state / 2147483648

    def choose(self, count: int | torch.Tensor) -> int | torch.Tensor:
        value = self.random() * count
        return value.floor() if isinstance(value, torch.Tensor) else int(value)


class MedicalSam2(nn.Module):
    """One training step takes a set of images (or the slices of a volume) and simulates SAM 2's prompts: a mask, a box or
    clicks on one or two of them, and seven corrective clicks on up to two. An image set remembers through the paper's
    self-sorting bank, a volume through SAM 2's tracking. With the bank, inference segments the set from a click on its first
    image; a volume is tracked in both directions from the mask of its first slice and averaged.

    The defaults are MedicalSAM2Options': Hiera-S, 256 pixels, a bank of 16, SAM 2's losses and optimizer. The warm-up is left
    out on both sides, because during it the few updates measured here would hardly move the weights. The cosine decay over
    150,000 updates is left out here: it changes the rate by less than a millionth in a measurement. AiDotNet also fills
    small holes in the masks of an inference; the twin does not. All images are encoded in one batch."""

    RATE, ENCODER_RATE, LAYER_DECAY, WEIGHT_DECAY = 3e-4, 6e-5, 0.8, 0.1
    max_gradient_norm = 0.1
    POINTS, BOX, FROM_TRUTH, REVERSE, CLICKS, BOX_NOISE = 0.5, 0.5, 0.1, 0.5, 7, 20.0
    FOCAL, DICE, IOU, OCCLUSION, ALPHA, GAMMA = 20.0, 1.0, 1.0, 1.0, 0.25, 2.0
    CAPACITY, POINTERS = 16, 16
    PLANS, PLAN_STEP = 4, 7919  # the seeds PLAN_STEP to PLANS * PLAN_STEP: two sequences with clicks or a box, two with masks

    def __init__(self, bank: bool = True, size: int = 256, width: int = 96, heads: int = 1, blocks: tuple[int, ...] = (1, 2, 11, 2),
                 windows: tuple[int, ...] = (8, 4, 14, 7), full: tuple[int, ...] = (7, 10, 13), dim: int = 256, memory: int = 64,
                 decoder_width: int = 2048, layers: int = 4, attention_width: int = 2048, fuser: int = 1024, drop_path: float = 0.1,
                 dropout: float = 0.1) -> None:
        super().__init__()
        from transformers import Sam2VideoConfig, Sam2VideoModel

        grid = size // 16
        widths = [width * 2**i for i in range(4)]
        self.bank, self.size, self.grid, self.dim, self.memory = bank, size, grid, dim, memory
        self.net = Sam2VideoModel(Sam2VideoConfig(
            vision_config=dict(
                model_type="sam2_vision_model", fpn_hidden_size=dim, backbone_channel_list=widths[::-1],
                backbone_feature_sizes=[[grid * 4] * 2, [grid * 2] * 2, [grid] * 2],
                backbone_config=dict(
                    model_type="sam2_hiera_det_model", image_size=[size, size], hidden_size=width, num_attention_heads=heads,
                    blocks_per_stage=list(blocks), embed_dim_per_stage=widths, num_attention_heads_per_stage=[heads * 2**i for i in range(4)],
                    window_size_per_stage=list(windows), global_attention_blocks=list(full))),
            prompt_encoder_config=dict(hidden_size=dim, image_size=size),
            mask_decoder_config=dict(hidden_size=dim, mlp_dim=decoder_width),
            image_size=size, enable_occlusion_spatial_embedding=False, enable_temporal_pos_encoding_for_object_pointers=False,
            memory_attention_hidden_size=dim, memory_attention_num_layers=layers,
            memory_attention_feed_forward_hidden_size=attention_width, memory_attention_dropout=dropout,
            memory_attention_rope_dropout=dropout, memory_attention_rope_feat_sizes=[grid, grid], memory_encoder_hidden_size=dim,
            memory_encoder_output_channels=memory, mask_downsampler_embed_dim=dim, memory_fuser_embed_dim=dim,
            memory_fuser_intermediate_dim=fuser))
        self.net.no_memory_positional_encoding.requires_grad_(False)  # neither side reads it
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("deviation", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1), persistent=False)
        self._made, self._first_loss = 0, None
        trunk = self.net.vision_encoder.backbone.blocks
        for index, block in enumerate(trunk):  # transformers' encoder has no stochastic depth
            rate = drop_path * index / (len(trunk) - 1)
            if rate:
                for branch in (block.attn, block.mlp):
                    branch.register_forward_hook(lambda module, _, output, rate=rate: self.drop_branch(output, rate) if module.training else output)

    def drop_branch(self, branch: torch.Tensor, rate: float) -> torch.Tensor:
        """Drops the branch of whole images; attention hands over the windows of all images, image by image."""
        keep = (torch.rand(self._images, device=branch.device) >= rate).to(branch.dtype) / (1 - rate)
        return branch * keep.repeat_interleave(branch.shape[0] // self._images).view(-1, *[1] * (branch.dim() - 1))

    # The parts of a step. compile_parts compiles each.

    def encode(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        self._images = images.shape[0]
        fine, middle, coarse = self.net.vision_encoder((images - self.mean) / self.deviation, return_dict=True).fpn_hidden_states[-3:]
        return self.net.mask_decoder.conv_s0(fine), self.net.mask_decoder.conv_s1(middle), coarse

    def decode(self, features: torch.Tensor, fine: torch.Tensor, middle: torch.Tensor, points: torch.Tensor, labels: torch.Tensor,
               mask: torch.Tensor | None, several: bool) -> tuple[torch.Tensor, ...]:
        """All predictions of a decoder pass at the encoder's size, their predicted IoU, the object score, and the best one's
        low-resolution mask, full mask and pointer."""
        net, side = self.net, 4 * self.grid
        if mask is not None and mask.shape[-1] != side:
            mask = F.interpolate(mask, size=(side, side), mode="bilinear", antialias=True)
        sparse, dense = net.prompt_encoder(points[:, None], labels[:, None], None, mask)
        low, iou, tokens, score = net.mask_decoder(
            image_embeddings=features, image_positional_embeddings=net.get_image_wide_positional_embeddings(),
            sparse_prompt_embeddings=sparse, dense_prompt_embeddings=dense, multimask_output=several,
            high_resolution_features=[fine, middle])
        low, iou, tokens, score = low[:, 0], iou[:, 0], tokens[:, 0], score[:, 0]
        present = score > 0
        low = torch.where(present[..., None, None], low, NO_OBJECT)
        high = F.interpolate(low, size=(self.size, self.size), mode="bilinear")
        best = iou.argmax(1) if several else iou.new_zeros(1, dtype=torch.long)
        pointer = torch.where(present, net.object_pointer_proj(tokens[0, best]), net.no_object_pointer)
        return high, iou, score, low[:, best], high[:, best], pointer

    def remember(self, features: torch.Tensor, high: torch.Tensor, binary: bool) -> torch.Tensor:
        mask = (high > 0).to(high.dtype) if binary else torch.sigmoid(high)
        return self.net.memory_encoder(features, 20.0 * mask - 10.0)[0]

    def attend(self, features: torch.Tensor, memories: torch.Tensor, slots: torch.Tensor | None, pointers: torch.Tensor | None) -> torch.Tensor:
        """Memory attention over memories [n, channels, side, side], with a learned encoding of each one's slot, and pointers [n, dim]."""
        sine = self.net.memory_encoder.position_encoding(memories[:1].shape, memories.device, memories.dtype).expand_as(memories)
        if slots is not None:
            sine = sine + self.net.memory_temporal_positional_encoding[slots, 0, 0][:, :, None, None]
        sequence, position = (t.permute(0, 2, 3, 1).reshape(-1, 1, self.memory) for t in (memories, sine))
        tokens = 0
        if pointers is not None:
            split = pointers.reshape(-1, 1, self.memory)
            sequence, position, tokens = torch.cat([sequence, split]), torch.cat([position, torch.zeros_like(split)]), split.shape[0]
        own = self.net.vision_encoder.neck.position_encoding(features.shape, features.device, features.dtype)
        x = self.net.memory_attention(features.flatten(2).permute(2, 0, 1), sequence, own.flatten(2).permute(2, 0, 1), position, tokens)
        return x.reshape(1, self.grid * self.grid, self.dim).transpose(1, 2).reshape(features.shape).contiguous()

    def prediction_loss(self, high: torch.Tensor, iou: torch.Tensor, score: torch.Tensor, truth: torch.Tensor, present: bool) -> torch.Tensor:
        """SAM 2's loss of one decoder pass: focal and dice of the best mask, the error of every predicted IoU, and the object score."""
        occlusion = self.OCCLUSION * F.binary_cross_entropy_with_logits(score, torch.full_like(score, float(present)))
        if not present:
            return occlusion
        logits = high[0].flatten(1)
        target = truth.flatten().to(logits.dtype).expand_as(logits)
        probability = logits.sigmoid()
        miss = probability + target - 2 * probability * target
        weight = self.ALPHA * target + (1 - self.ALPHA) * (1 - target)
        focal = (weight * miss.pow(self.GAMMA) * F.binary_cross_entropy_with_logits(logits, target, reduction="none")).mean(1)
        dice = 1 - (2 * (probability * target).sum(1) + 1) / (probability.sum(1) + target.sum(1) + 1)
        with torch.no_grad():
            predicted, wanted = logits > 0, target > 0
            actual = (predicted & wanted).sum(1) / (predicted | wanted).sum(1).clamp(min=1)
        return occlusion + (self.FOCAL * focal + self.DICE * dice).min() + self.IOU * (iou[0] - actual).abs().mean()

    def click(self, truth: torch.Tensor, predicted: torch.Tensor, draws: Draws) -> tuple[torch.Tensor, torch.Tensor]:
        """A pixel where the prediction is wrong, or any pixel outside the object if it is right, and its label."""
        wrong = (truth != predicted).flatten()
        candidates = torch.where(wrong.any(), wrong, ~truth.flatten())
        pixel = (candidates.cumsum(0) > draws.choose(candidates.sum())).to(torch.uint8).argmax()
        return torch.stack([pixel % self.size, pixel // self.size]).to(self.mean.dtype).view(1, 1, 2), truth.flatten()[pixel].view(1, 1).long()

    def compile_parts(self, **compile_options: object) -> None:
        for part in ("encode", "remember", "prediction_loss"):
            setattr(self, part, torch.compile(getattr(self, part), **compile_options))
        # The number of clicks and of a volume's memories varies. With a graph for each, compiling would take minutes per launch.
        for part in ("decode",) if self.bank else ("decode", "attend"):
            setattr(self, part, torch.compile(getattr(self, part), **{**compile_options, "dynamic": True}))
        if self.bank:  # always CAPACITY memories
            self.attend = torch.compile(self.attend, **compile_options)

    # The prompts of a step.

    def plan(self, truths: torch.Tensor, draws: Draws) -> tuple[list[int], list[int], dict[int, tuple], set[int]]:
        """The order the images are played in, the prompted positions, their prompts, and the positions that get corrective clicks."""
        count, order = truths.shape[0], list(range(truths.shape[0]))
        if count > 1 and draws.random() < self.REVERSE:
            order.reverse()
        prompted, corrected = (1, 1) if count == 1 else (2, 2)
        clicks = draws.random() < (1.0 if count == 1 else self.POINTS)
        if prompted > 1:
            prompted = 1 + draws.choose(prompted)
        if clicks and corrected > prompted:
            corrected = prompted + draws.choose(corrected - prompted + 1)

        def some(pool: list[int], number: int) -> list[int]:
            return [pool.pop(draws.choose(len(pool))) for _ in range(min(number, len(pool)))]

        positions = [0] + some(list(range(1, count)), prompted - 1)
        prompts = {p: self.prompt(truths[order[p]], clicks, draws) for p in positions}
        extra = some([p for p in range(count) if p not in positions], corrected - prompted) if clicks else []
        return order, positions, prompts, set(positions + extra) if clicks else set()

    def prompt(self, truth: torch.Tensor, clicks: bool, draws: Draws) -> tuple:
        """(points, labels, mask) of a prompt."""
        if not clicks:
            return None, None, truth[None, None].to(self.mean.dtype)
        if draws.random() >= self.BOX:
            return *self.click(truth, torch.zeros_like(truth), draws), None
        ys, xs = truth.nonzero(as_tuple=True)
        corners = torch.stack([xs.min(), ys.min(), xs.max(), ys.max()]).to(self.mean.dtype)
        reach = ((corners[2:] - corners[:2]) * 0.1).clamp(max=self.BOX_NOISE).repeat(2)
        noise = torch.tensor([2 * draws.random() - 1 for _ in range(4)], dtype=corners.dtype, device=corners.device)
        return (corners + noise * reach).clamp(0, self.size - 1).view(1, 2, 2), torch.tensor([[2, 3]], device=corners.device), None

    # A sequence of images.

    def first_pass(self, features: tuple, conditioned: torch.Tensor, prompt: tuple | None) -> tuple[torch.Tensor, ...]:
        fine, middle, coarse = features
        points, labels, mask = prompt or (None, None, None)
        nothing = coarse.new_zeros(1, 1, 2), torch.full((1, 1), -1, device=coarse.device)
        if mask is None:
            several = not self.bank and (labels is None or labels.shape[1] <= 1)
            return self.decode(conditioned, fine, middle, *(nothing if points is None else (points, labels)), None, several)
        # A given mask is the output; the decoder only makes its pointer.
        high = 20.0 * mask - 10.0
        low = F.interpolate(high, size=(4 * self.grid,) * 2, mode="bilinear", antialias=True)
        present = mask.flatten().any().to(high.dtype)
        pointer = self.decode(coarse, fine, middle, *nothing, self.net.mask_downsample(mask), False)[5]
        pointer = present * pointer + (1 - present) * self.net.no_object_pointer
        return high, high.new_ones(1, 1), (20.0 * present - 10.0).view(1, 1), low, high, pointer

    def condition(self, position: int, prompted: bool, coarse: torch.Tensor, state: "State", count: int) -> torch.Tensor:
        if self.bank:
            drawn = state.draw(coarse, self.CAPACITY)
            return coarse if drawn is None else self.attend(coarse, drawn, None, None)
        if prompted:
            return coarse + self.net.no_memory_embedding.view(1, -1, 1, 1)
        slots = self.net.num_maskmem
        kept = [(slots - 1, state.given[p]) for p in sorted(state.given)]
        kept += [(slots - p - 1, state.tracked[position - slots + p]) for p in range(1, slots) if position - slots + p in state.tracked]
        pointers = [state.given[p] for p in sorted(state.given) if self.training or p <= position]
        pointers += [state.tracked[position - d] for d in range(1, min(count, self.POINTERS)) if position - d in state.tracked]
        return self.attend(coarse, torch.cat([m for _, (m, _) in kept]), torch.tensor([s for s, _ in kept], device=coarse.device),
                           torch.cat([p for _, p in pointers]))

    def loss(self, images: torch.Tensor, truths: torch.Tensor, present: list[bool], draws: Draws) -> torch.Tensor:
        """The objective of one set or volume: the sum over every prediction made on it. truths [n, h, w] are booleans."""
        order, prompted, prompts, corrected = self.plan(truths, draws)
        features, count, state, total = self.encode(images), len(order), State(), []
        for position in prompted + [p for p in range(count) if p not in prompted]:
            frame, prompt = order[position], prompts.get(position)
            maps, truth = tuple(f[frame:frame + 1] for f in features), truths[frame]
            whole = prompt is not None and prompt[2] is not None
            conditioned = maps[2] if whole else self.condition(position, prompt is not None, maps[2], state, count)
            heads = self.first_pass(maps, conditioned, prompt)
            total.append(self.prediction_loss(*heads[:3], truth, present[frame]))
            points, labels = (prompt or (None, None))[:2]
            for _ in range(self.CLICKS if position in corrected else 0):
                guess = torch.zeros_like(truth) if draws.random() < self.FROM_TRUTH else heads[4][0, 0] > 0
                point, label = self.click(truth, guess, draws)
                points, labels = (point, label) if points is None else (torch.cat([points, point], 1), torch.cat([labels, label], 1))
                heads = self.decode(conditioned, *maps[:2], points, labels, heads[3], not self.bank and labels.shape[1] <= 1)
                total.append(self.prediction_loss(*heads[:3], truth, present[frame]))
            memory = self.remember(maps[2], heads[4], False)
            if self.bank:
                state.add(memory, conditioned, self.CAPACITY)
            else:
                (state.given if prompt is not None or position in corrected else state.tracked)[position] = memory, heads[5]
        return torch.stack(total).sum()

    def track(self, images: torch.Tensor, prompt: tuple) -> torch.Tensor:
        """The probabilities of every image, from a prompt on the first."""
        features, state, output = self.encode(images), State(), []
        for position in range(images.shape[0]):
            maps, given = tuple(f[position:position + 1] for f in features), prompt if position == 0 else None
            whole = given is not None and given[2] is not None
            conditioned = maps[2] if whole else self.condition(position, given is not None, maps[2], state, images.shape[0])
            heads = self.first_pass(maps, conditioned, given)
            memory = self.remember(maps[2], heads[4], given is not None and not whole)
            if self.bank:
                state.add(memory, conditioned, self.CAPACITY)
            else:
                (state.tracked if given is None else state.given)[position] = memory, heads[5]
            output.append(heads[4][:, 0].sigmoid())
        return torch.cat(output)

    # What benchmark.py calls.

    def make_optimizer(self) -> torch.optim.Optimizer:
        """SAM 2's AdamW: a lower rate for the image encoder, decaying towards its first block, and no weight decay for biases
        and layer norms (the norms over channels have it)."""
        blocks, groups = len(self.net.vision_encoder.backbone.blocks), {}
        norms = {f"{name}.weight" for name, module in self.net.named_modules() if type(module) is nn.LayerNorm}
        for name, parameter in self.net.named_parameters():
            if not parameter.requires_grad:
                continue
            rate = self.ENCODER_RATE if name.startswith("vision_encoder.") else self.RATE
            if name.startswith("vision_encoder.backbone.patch_embed"):
                rate *= self.LAYER_DECAY ** (blocks + 1)
            elif name.startswith("vision_encoder.backbone.blocks."):
                rate *= self.LAYER_DECAY ** (blocks - int(name.split(".")[3]))
            groups.setdefault((rate, 0.0 if "bias" in name or name in norms else self.WEIGHT_DECAY), []).append(parameter)
        return torch.optim.AdamW([{"params": p, "lr": rate, "weight_decay": decay} for (rate, decay), p in groups.items()],
                                 fused=self.mean.is_cuda)

    def training_loss(self, images: torch.Tensor, target: tuple[torch.Tensor, int]) -> torch.Tensor:
        truths, seed = target
        loss = self.loss(images, truths, [True] * images.shape[0], Draws(seed))
        if seed == self.PLAN_STEP:
            self._first_loss = loss.detach().clone()
        return loss

    def final_loss(self) -> torch.Tensor:
        """The last loss of the first batch. The batches have different numbers of clicks, so their losses do not compare."""
        return self._first_loss

    def inference_input(self, batch: tuple[torch.Tensor, tuple[torch.Tensor, int]]) -> tuple[torch.Tensor, tuple]:
        images, (truths, _) = batch
        if not self.bank:
            return images, (None, None, truths[:1, None].to(images.dtype))
        middle = truths[0].nonzero().to(images.dtype).mean(0).round().flip(0).view(1, 1, 2)
        return images, (middle, torch.ones(1, 1, dtype=torch.long, device=images.device), None)

    @torch.no_grad()
    def forward(self, batch: tuple[torch.Tensor, tuple]) -> torch.Tensor:
        images, prompt = batch
        if self.bank:
            return self.track(images, prompt)
        # Tracking the reversed volume from its last slice backwards sees the same slices in the same order.
        return (self.track(images, prompt) + self.track(images, prompt)) / 2

    def make_batch(self, batch_size: int, device: torch.device) -> tuple[torch.Tensor, tuple[torch.Tensor, int]]:
        """Noisy images with a brighter ellipse that moves and grows from one to the next, its masks, and the seed of the
        step's prompts. The seeds repeat after PLANS batches."""
        self._made += 1
        y, x = torch.meshgrid(torch.arange(self.size), torch.arange(self.size), indexing="ij")
        masks = torch.stack([((x - (0.4 + 0.02 * t) * self.size) / ((0.15 + 0.01 * t) * self.size)).square()
                             + ((y - (0.55 - 0.02 * t) * self.size) / (0.2 * self.size)).square() <= 1 for t in range(batch_size)])
        images = (0.3 + 0.4 * masks[:, None] + 0.1 * torch.randn(batch_size, 3, self.size, self.size)).clamp(0, 1)
        return images.to(device), (masks.to(device), (1 + (self._made - 1) % self.PLANS) * self.PLAN_STEP)


class State:
    """What a sequence remembers: a volume's (memory, pointer) by position, for prompted and tracked slices, or an image set's bank
    of (memory, its direction, its image's direction)."""

    def __init__(self) -> None:
        self.given: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        self.tracked: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        self.bank: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []

    def add(self, memory: torch.Tensor, conditioned: torch.Tensor, capacity: int) -> None:
        """Keeps the memories that differ most from the others (the paper's equations 1 to 3)."""
        memory = memory.detach()
        self.bank.append((memory, F.normalize(memory.flatten(), dim=0), F.normalize(conditioned.detach().flatten(), dim=0)))
        if len(self.bank) > capacity:
            keys = torch.stack([key for _, key, _ in self.bank])
            difference = (1 - keys @ keys.T).fill_diagonal_(0).sum(1)
            self.bank = [self.bank[i] for i in sorted(difference.argsort(descending=True, stable=True)[:capacity].tolist())]

    def draw(self, features: torch.Tensor, count: int) -> torch.Tensor | None:
        """count memories, each drawn with a probability proportional to its image's similarity (equation 4)."""
        if not self.bank:
            return None
        weights = (torch.stack([key for _, _, key in self.bank]) @ F.normalize(features.detach().flatten(), dim=0)).clamp(min=0)
        weights = torch.where(weights.sum() > 0, weights, 1.0)
        return torch.cat([memory for memory, _, _ in self.bank])[torch.multinomial(weights, count, replacement=True)]
