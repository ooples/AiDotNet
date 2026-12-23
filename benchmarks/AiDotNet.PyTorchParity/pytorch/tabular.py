"""PyTorch twins of the tabular networks (../TabularRows.cs), on a table shaped like the Adult data set: six numeric columns,
then eight categorical ones, two classes.

Each twin takes the table as one [rows, columns] tensor, as AiDotNet does, and in evaluation mode returns probabilities,
as AiDotNet's Predict does. They are written for speed (one embedding table for all columns where the model allows it,
scaled_dot_product_attention) and compute what the authors' code computes: test_tabular_twins.py checks the output, the
losses and three updates against the reference values the C# tests use.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Iterator, Sequence

import torch
from torch import nn
from torch.nn import functional as F

ADULT_NUMERIC = 6
ADULT_CATEGORIES = (9, 16, 7, 15, 6, 5, 2, 42)


class TableModel(nn.Module):
    """What the twins share: splitting the table, and the batch the C# rows build."""

    def __init__(self, columns: int, categorical: Sequence[int], cardinalities: Sequence[int]) -> None:
        super().__init__()
        self.cardinalities = tuple(cardinalities)
        numeric = [column for column in range(columns) if column not in categorical]
        offsets = [0, *itertools.accumulate(self.cardinalities)][:-1]
        self.register_buffer("numeric", torch.tensor(numeric, dtype=torch.long), persistent=False)
        self.register_buffer("categorical", torch.tensor(list(categorical), dtype=torch.long), persistent=False)
        self.register_buffer("offsets", torch.tensor(offsets, dtype=torch.long), persistent=False)

    def split(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return x[:, self.numeric], x[:, self.categorical].long()

    def scores(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def library_order(self) -> Iterator[torch.Tensor]:
        """The weights in AiDotNet's order. Its linear layers store [inputs, outputs], so those come transposed."""
        raise NotImplementedError

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scores = self.scores(x)
        return scores if self.training else scores.softmax(-1)

    @staticmethod
    def make_batch(batch_size: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        """Standard-normal numbers and uniform categories; the class is the sign of the first two columns' sum."""
        numbers = torch.randn(batch_size, ADULT_NUMERIC)
        codes = torch.stack([torch.randint(0, count, (batch_size,)) for count in ADULT_CATEGORIES], dim=1)
        return torch.cat([numbers, codes.float()], dim=1).to(device), (numbers[:, 0] + numbers[:, 1] > 0).long().to(device)


def heads(x: torch.Tensor, count: int) -> torch.Tensor:
    return x.reshape(x.shape[0], x.shape[1], count, -1).transpose(1, 2)


def linear_weights(*layers: nn.Linear) -> Iterator[torch.Tensor]:
    for layer in layers:
        yield layer.weight.T
        yield layer.bias


class FTTransformer(TableModel):
    """FT-Transformer (Gorishniy et al. 2021) with the defaults of the authors' package: width 192, 3 blocks, 8 heads."""

    def __init__(self, columns=14, categorical=tuple(range(6, 14)), cardinalities=ADULT_CATEGORIES, outputs=2, width=192,
                 blocks=3, head_count=8, multiplier=4 / 3, attention_dropout=0.2, feed_forward_dropout=0.1) -> None:
        super().__init__(columns, categorical, cardinalities)
        self.heads, self.attention_dropout = head_count, attention_dropout
        bound = 1 / math.sqrt(width)

        def uniform(*shape: int) -> nn.Parameter:
            return nn.Parameter(torch.empty(*shape).uniform_(-bound, bound))

        self.cls = uniform(width)
        self.weight, self.bias = uniform(self.numeric.numel(), width), uniform(self.numeric.numel(), width)
        self.table, self.column_bias = uniform(sum(self.cardinalities), width), uniform(len(self.cardinalities), width)
        hidden = int(width * multiplier)
        self.blocks = nn.ModuleList()
        for block in range(blocks):
            self.blocks.append(nn.ModuleDict({
                **({"attention_norm": nn.LayerNorm(width)} if block else {}),
                "query": nn.Linear(width, width), "key": nn.Linear(width, width), "value": nn.Linear(width, width),
                **({"mix": nn.Linear(width, width)} if head_count > 1 else {}),
                "norm": nn.LayerNorm(width), "expand": nn.Linear(width, 2 * hidden), "contract": nn.Linear(hidden, width)}))
        for block in self.blocks:
            for name in ("query", "key", "value", "mix"):
                if name in block:
                    nn.init.zeros_(block[name].bias)
        self.dropout = nn.Dropout(feed_forward_dropout)
        self.norm, self.head = nn.LayerNorm(width), nn.Linear(width, outputs)

    def scores(self, x: torch.Tensor) -> torch.Tensor:
        numbers, codes = self.split(x)
        tokens = [self.cls.expand(x.shape[0], 1, -1)]
        if self.numeric.numel():
            tokens.append(numbers[..., None] * self.weight + self.bias)
        if self.cardinalities:
            tokens.append(F.embedding(codes + self.offsets, self.table) + self.column_bias)
        h = torch.cat(tokens, dim=1)
        for i, block in enumerate(self.blocks):
            normed = block["attention_norm"](h) if "attention_norm" in block else h
            # Only the [CLS] token is read at the end, so the last block computes no other.
            last = i + 1 == len(self.blocks)
            query, h = (normed[:, :1], h[:, :1]) if last else (normed, h)
            mixed = F.scaled_dot_product_attention(
                heads(block["query"](query), self.heads), heads(block["key"](normed), self.heads),
                heads(block["value"](normed), self.heads), dropout_p=self.attention_dropout if self.training else 0.0)
            mixed = mixed.transpose(1, 2).flatten(2)
            h = h + (block["mix"](mixed) if "mix" in block else mixed)
            left, right = block["expand"](block["norm"](h)).chunk(2, dim=-1)
            h = h + block["contract"](self.dropout(left * F.relu(right)))
        return self.head(F.relu(self.norm(h[:, 0])))

    def library_order(self):
        yield self.cls
        if self.numeric.numel():
            yield from (self.weight, self.bias)
        if self.cardinalities:
            yield from (self.table, self.column_bias)
        for block in self.blocks:
            if "attention_norm" in block:
                yield from block["attention_norm"].parameters()
            yield from linear_weights(*(block[name] for name in ("query", "key", "value", "mix") if name in block))
            yield from block["norm"].parameters()
            yield from linear_weights(block["expand"], block["contract"])
        yield from self.norm.parameters()
        yield from linear_weights(self.head)


class AutoInt(TableModel):
    """AutoInt (Song et al. 2019) with the paper's settings: embedding 16, three interacting layers, two heads of 32."""

    def __init__(self, columns=14, categorical=tuple(range(6, 14)), cardinalities=ADULT_CATEGORIES, outputs=2, embedding=16,
                 blocks=3, head_count=2, width=32, residual=True) -> None:
        super().__init__(columns, categorical, cardinalities)
        self.heads, self.residual = head_count, residual
        # One vector per numeric column, scaled by its value, then one per category.
        self.table = nn.Parameter(torch.randn(self.numeric.numel() + sum(self.cardinalities), embedding) * 0.01)
        total = head_count * width
        self.projections = nn.ModuleList()
        self.norms = nn.ModuleList()
        for block in range(blocks):
            projection = nn.Linear(embedding if block == 0 else total, (4 if residual else 3) * total)
            for part in projection.weight.chunk(4 if residual else 3):
                nn.init.xavier_uniform_(part)
            nn.init.zeros_(projection.bias)
            self.projections.append(projection)
            self.norms.append(nn.LayerNorm(total, eps=1e-8))
        self.head = nn.Linear(columns * total, outputs)
        nn.init.xavier_normal_(self.head.weight)
        nn.init.normal_(self.head.bias)

    def scores(self, x: torch.Tensor) -> torch.Tensor:
        numbers, codes = self.split(x)
        count = self.numeric.numel()
        parts = []
        if count:
            parts.append(numbers[..., None] * self.table[:count])
        if self.cardinalities:
            parts.append(F.embedding(codes + self.offsets + count, self.table))
        h = torch.cat(parts, dim=1)
        for projection, norm in zip(self.projections, self.norms):
            query, key, value, *skip = F.relu(projection(h)).chunk(4 if self.residual else 3, dim=-1)
            mixed = F.scaled_dot_product_attention(*(heads(part, self.heads) for part in (query, key, value)))
            mixed = mixed.transpose(1, 2).flatten(2)
            h = norm(F.relu(mixed + skip[0] if skip else mixed))
        return self.head(h.flatten(1))

    def library_order(self):
        yield self.table
        for projection, norm in zip(self.projections, self.norms):
            count = 4 if self.residual else 3
            for weight, bias in zip(projection.weight.chunk(count), projection.bias.chunk(count)):
                yield weight.T
                yield bias
            yield from norm.parameters()
        yield from linear_weights(self.head)


class Gandalf(TableModel):
    """GANDALF (Joseph and Raj 2022) with the defaults of pytorch_tabular: six stages, batch norm on the numeric columns."""

    def __init__(self, columns=14, categorical=tuple(range(6, 14)), cardinalities=ADULT_CATEGORIES, outputs=2, stages=6,
                 widths: Sequence[int] | None = None, norm=True) -> None:
        super().__init__(columns, categorical, cardinalities)
        widths = [min(50, (count + 1) // 2) for count in self.cardinalities] if widths is None else widths
        self.tables = nn.ModuleList(nn.Embedding(count, width) for count, width in zip(self.cardinalities, widths))
        self.norm = nn.BatchNorm1d(self.numeric.numel()) if norm and self.numeric.numel() else None
        features = self.features = self.numeric.numel() + sum(widths)
        shape = torch.distributions.Beta(0.5 + 9.5 * torch.rand(stages, 1), 0.5 + 9.5 * torch.rand(stages, 1))
        masks = shape.sample((features,)).squeeze(-1).T.contiguous()
        self.masks = nn.Parameter(masks)
        shifted = masks - masks.amax(dim=1, keepdim=True)
        self.sparsity = nn.Parameter(1e-8 - torch.quantile(shifted, 0.3, dim=1, keepdim=True))
        self.gates = nn.ModuleList(nn.Linear(2 * features, 2 * features) for _ in range(stages))
        self.candidates = nn.ModuleList(nn.Linear(2 * features, features) for _ in range(stages))
        self.head = nn.Linear(features, outputs)
        nn.init.kaiming_normal_(self.head.weight, nonlinearity="relu")
        self.offset = nn.Parameter(torch.rand(outputs))

    def scores(self, x: torch.Tensor) -> torch.Tensor:
        numbers, codes = self.split(x)
        parts = [] if not self.numeric.numel() else [numbers if self.norm is None else self.norm(numbers)]
        parts += [table(codes[:, i]) for i, table in enumerate(self.tables)]
        x = h = torch.cat(parts, dim=1)
        shifted = self.masks - self.masks.amax(dim=1, keepdim=True)
        masks = F.softmax(shifted + torch.log(F.relu(shifted + F.relu(self.sparsity)) + 1e-8), dim=1)
        for i, (gate, candidate) in enumerate(zip(self.gates, self.candidates)):
            update, reset = torch.sigmoid(gate(torch.cat([masks[i] * x, h], dim=1))).chunk(2, dim=1)
            h = (1 - update) * h + update * torch.tanh(candidate(torch.cat([reset * h, x], dim=1)))
        return self.head(h) + self.offset

    def library_order(self):
        yield from (table.weight for table in self.tables)
        if self.norm is not None:
            yield from self.norm.parameters()
        yield from (self.masks, self.sparsity)
        for pair in zip(self.gates, self.candidates):
            yield from linear_weights(*pair)
        yield from linear_weights(self.head)
        yield self.offset


class TabTransformer(TableModel):
    """TabTransformer (Huang et al. 2020) at the paper's settings: width 32, 6 blocks after which the norm comes, 8 heads, an
    eighth of each category's vector shared by its column, one more category per column for missing values."""

    def __init__(self, columns=14, categorical=tuple(range(6, 14)), cardinalities=ADULT_CATEGORIES, outputs=2, width=32,
                 blocks=6, head_count=8, multipliers: Sequence[int] = (4, 2), dropout=0.1) -> None:
        super().__init__(columns, categorical, [count + 1 for count in cardinalities])
        self.heads, self.dropout = head_count, dropout
        shared = width // 8
        self.vectors = nn.Parameter(torch.randn(sum(self.cardinalities), width - shared))
        self.shared = nn.Parameter(torch.randn(len(self.cardinalities), shared) * 0.02)
        self.blocks = nn.ModuleList(nn.ModuleDict(dict(
            attention_norm=nn.LayerNorm(width), projection=nn.Linear(width, 3 * width), out=nn.Linear(width, width),
            feed_forward_norm=nn.LayerNorm(width), widen=nn.Linear(width, 4 * width), narrow=nn.Linear(4 * width, width)))
            for _ in range(blocks))
        numbers = self.numeric.numel()
        self.number_norm = nn.LayerNorm(numbers) if numbers > 1 else None
        size = len(self.cardinalities) * width + numbers
        self.hidden = nn.ModuleList()
        inputs = size
        for multiplier in multipliers:
            self.hidden.append(nn.Sequential(nn.Linear(inputs, multiplier * size), nn.SELU(), nn.BatchNorm1d(multiplier * size)))
            inputs = multiplier * size
        self.head = nn.Linear(inputs, outputs)

    def scores(self, x: torch.Tensor) -> torch.Tensor:
        numbers, codes = self.split(x)
        dropout = self.dropout if self.training else 0.0
        x = torch.cat([F.embedding(codes + self.offsets, self.vectors), self.shared.expand(codes.shape[0], -1, -1)], dim=2)
        for block in self.blocks:
            query, key, value = (heads(part, self.heads) for part in block["projection"](x).chunk(3, dim=2))
            attended = F.scaled_dot_product_attention(query, key, value, dropout_p=dropout).transpose(1, 2).flatten(2)
            x = block["attention_norm"](x + F.dropout(block["out"](attended), dropout))
            hidden = F.dropout(F.relu(block["widen"](x)), dropout)
            x = block["feed_forward_norm"](x + F.dropout(block["narrow"](hidden), dropout))
        x = torch.cat([x.flatten(1), numbers if self.number_norm is None else self.number_norm(numbers)], dim=1)
        for layer in self.hidden:
            x = layer(x)
        return self.head(x)

    def library_order(self):
        yield from (self.vectors, self.shared)
        for block in self.blocks:
            yield from block["attention_norm"].parameters()
            for weight, bias in zip(block["projection"].weight.chunk(3), block["projection"].bias.chunk(3)):
                yield weight.T
                yield bias
            yield from linear_weights(block["out"])
            yield from block["feed_forward_norm"].parameters()
            yield from linear_weights(block["widen"], block["narrow"])
        if self.number_norm is not None:
            yield from self.number_norm.parameters()
        for linear, _, norm in self.hidden:
            yield from linear_weights(linear)
            yield from norm.parameters()
        yield from linear_weights(self.head)



class Saint(TableModel):
    """SAINT (Somepalli et al. 2021) as the authors' code builds it with attention between columns and rows: one stage, width
    32, 8 heads. Dropout on the attention weights, which their code accepts and doesn't apply, is that of the paper."""

    def __init__(self, columns=14, categorical=tuple(range(6, 14)), cardinalities=ADULT_CATEGORIES, outputs=2, width=32,
                 stages=1, head_count=8, attention="colrow", attention_dropout=0.1, feed_forward_dropout=0.8) -> None:
        super().__init__(columns, categorical, [count + 1 for count in cardinalities])
        self.heads, self.attention_dropout, self.feed_forward_dropout = head_count, attention_dropout, feed_forward_dropout
        numbers, hidden = self.numeric.numel(), 100
        self.token = nn.Parameter(torch.randn(1, width))
        self.vectors = nn.Parameter(torch.randn(sum(self.cardinalities), width)) if self.cardinalities else None
        self.number_weights = nn.ParameterList()
        if numbers:
            bound = 1 / math.sqrt(hidden)
            self.number_weights.extend([
                torch.randn(numbers, width), torch.rand(numbers, hidden) * 2 - 1, torch.rand(numbers, hidden) * 2 - 1,
                (torch.rand(numbers, hidden, width) * 2 - 1) * bound, (torch.rand(numbers, width) * 2 - 1) * bound])
        row = (columns + 1) * width
        self.blocks = nn.ModuleList()
        for _ in range(stages):
            for between_rows, size, head_width in ((False, width, 16), (True, row, 64)):
                if attention != ("col" if between_rows else "row"):
                    inner = head_width * head_count
                    block = nn.ModuleDict(dict(
                        attention_norm=nn.LayerNorm(size), projection=nn.Linear(size, 3 * inner, bias=False), out=nn.Linear(inner, size),
                        feed_forward_norm=nn.LayerNorm(size), widen=nn.Linear(size, 8 * size), narrow=nn.Linear(4 * size, size)))
                    block.between_rows = between_rows
                    self.blocks.append(block)
        self.hidden, self.head = nn.Linear(width, 1000), nn.Linear(1000, outputs)

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        numbers, codes = self.split(x)
        tokens = [self.token.expand(x.shape[0], 1, -1)]
        if self.vectors is not None:
            tokens.append(F.embedding(codes + self.offsets, self.vectors))
        if len(self.number_weights):
            missing, weight1, bias1, weight2, bias2 = self.number_weights
            hidden = F.relu(numbers.nan_to_num(0.0).unsqueeze(2) * weight1 + bias1)
            embedded = torch.bmm(hidden.transpose(0, 1), weight2).transpose(0, 1) + bias2
            tokens.append(torch.where(numbers.isnan().unsqueeze(2), missing, embedded))
        return torch.cat(tokens, dim=1)

    def scores(self, x: torch.Tensor) -> torch.Tensor:
        x = self.embed(x)
        shape = x.shape
        attention_dropout = self.attention_dropout if self.training else 0.0
        for block in self.blocks:
            x = x.reshape(1, shape[0], -1) if block.between_rows else x.reshape(shape)
            x = block["attention_norm"](x)
            query, key, value = (heads(part, self.heads) for part in block["projection"](x).chunk(3, dim=2))
            attended = F.scaled_dot_product_attention(query, key, value, dropout_p=attention_dropout).transpose(1, 2).flatten(2)
            x = block["feed_forward_norm"](x + block["out"](attended))
            values, gates = block["widen"](x).chunk(2, dim=2)
            x = x + block["narrow"](F.dropout(values * F.gelu(gates), self.feed_forward_dropout, self.training))
        return self.head(F.relu(self.hidden(x.reshape(shape)[:, 0])))

    def library_order(self):
        yield self.token
        if self.vectors is not None:
            yield self.vectors
        yield from self.number_weights
        for block in self.blocks:
            yield from block["attention_norm"].parameters()
            yield from (weight.T for weight in block["projection"].weight.chunk(3))
            yield from linear_weights(block["out"])
            yield from block["feed_forward_norm"].parameters()
            yield from linear_weights(block["widen"], block["narrow"])
        yield from linear_weights(self.hidden, self.head)


def sparsemax(scores: torch.Tensor) -> torch.Tensor:
    """Martins and Astudillo 2016. Autograd through the threshold gives the published gradient."""
    ordered = scores.sort(dim=1, descending=True).values
    excess = ordered.cumsum(1) - 1
    ranks = torch.arange(1, scores.shape[1] + 1, device=scores.device, dtype=scores.dtype)
    size = (ranks * ordered > excess).sum(1, keepdim=True)
    return F.relu(scores - excess.gather(1, size - 1) / size.to(scores.dtype))


class GhostBatchNorm(nn.BatchNorm1d):
    """Batch norm over chunks of at most `rows` rows, as pytorch-tabnet's GBN; 0 is the whole batch."""

    def __init__(self, width: int, rows: int, momentum: float) -> None:
        super().__init__(width, momentum=momentum)
        self.rows = rows

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or not 0 < self.rows < x.shape[0]:
            return super().forward(x)
        return torch.cat([super(GhostBatchNorm, self).forward(chunk) for chunk in x.chunk(math.ceil(x.shape[0] / self.rows))])


class TabNet(TableModel):
    """TabNet (Arik and Pfister 2021) with the settings of the paper's Forest Cover Type experiment: 5 steps, widths 64, two
    shared and two own layers per feature transformer, ghost batches of 512 rows."""

    def __init__(self, columns=14, categorical=tuple(range(6, 14)), cardinalities=ADULT_CATEGORIES, outputs=2, decision=64,
                 attention=64, steps=5, shared=2, own=2, relaxation=1.5, ghost=512, momentum=0.3, epsilon=1e-5, sparsity=1e-4,
                 bias=False) -> None:
        super().__init__(columns, categorical, cardinalities)
        self.decision, self.relaxation, self.epsilon, self.sparsity, self.own = decision, relaxation, epsilon, sparsity, own
        self.vectors = nn.Parameter(torch.randn(sum(self.cardinalities), 1)) if self.cardinalities else None
        width = decision + attention

        def linear(inputs: int, count: int) -> nn.ModuleList:
            return nn.ModuleList(nn.Linear(inputs if i == 0 else width, 2 * width, bias=False) for i in range(count))

        self.input_norm = GhostBatchNorm(columns, 0, momentum)
        self.shared = linear(columns, shared)
        self.layers = nn.ModuleList(layer for _ in range(steps + 1) for layer in linear(width if shared else columns, own))
        self.norms = nn.ModuleList(GhostBatchNorm(2 * width, ghost, momentum) for _ in range((steps + 1) * (shared + own)))
        self.masks = nn.ModuleList(nn.Linear(attention, columns, bias=False) for _ in range(steps))
        self.mask_norms = nn.ModuleList(GhostBatchNorm(columns, ghost, momentum) for _ in range(steps))
        self.head = nn.Linear(decision, outputs, bias=bias)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
        self.entropy = None

    def transform(self, index: int, x: torch.Tensor) -> torch.Tensor:
        layers = [*self.shared, *self.layers[index * self.own:(index + 1) * self.own]]
        norms = self.norms[index * len(layers):(index + 1) * len(layers)]
        for i, (layer, norm) in enumerate(zip(layers, norms)):
            gated = F.glu(norm(layer(x)), dim=1)
            x = gated if i == 0 else (x + gated) * math.sqrt(0.5)
        return x

    def scores(self, x: torch.Tensor) -> torch.Tensor:
        numbers, codes = self.split(x)
        features = numbers if self.vectors is None else torch.cat([numbers, F.embedding(codes + self.offsets, self.vectors)[:, :, 0]], 1)
        features = self.input_norm(features)
        state, prior, total, entropy = self.transform(0, features)[:, self.decision:], 1.0, 0.0, 0.0
        for step, (layer, norm) in enumerate(zip(self.masks, self.mask_norms)):
            mask = sparsemax(norm(layer(state)) * prior)
            if self.training:
                entropy = entropy - (mask * (mask + self.epsilon).log()).sum(1).mean()
            prior = prior * (self.relaxation - mask)
            result = self.transform(step + 1, mask * features)
            total = total + F.relu(result[:, :self.decision])
            state = result[:, self.decision:]
        self.entropy = entropy / len(self.masks)
        return self.head(total)

    def training_loss(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return F.cross_entropy(self.scores(x), y) + self.sparsity * self.entropy

    def library_order(self):
        if self.vectors is not None:
            yield self.vectors
        for layers in (self.shared, self.layers, self.masks):
            yield from (layer.weight.T for layer in layers)
        for norm in (self.input_norm, *self.norms, *self.mask_norms):
            yield from norm.parameters()
        yield self.head.weight.T
        if self.head.bias is not None:
            yield self.head.bias



class Entmax15(torch.autograd.Function):
    """1.5-entmax over the last dimension (Peters et al. 2019) with its published gradient."""

    @staticmethod
    def forward(ctx, scores):
        z = (scores - scores.amax(-1, keepdim=True)) / 2
        ordered = z.sort(dim=-1, descending=True).values
        ranks = torch.arange(1, z.shape[-1] + 1, device=z.device, dtype=z.dtype)
        mean = ordered.cumsum(-1) / ranks
        spread = ranks * (ordered.square().cumsum(-1) / ranks - mean.square())
        threshold = mean - ((1 - spread) / ranks).clamp(min=0).sqrt()
        size = (threshold <= ordered).sum(-1, keepdim=True)
        root = (z - threshold.gather(-1, size - 1)).clamp(min=0)
        ctx.save_for_backward(root)
        return root.square()

    @staticmethod
    def backward(ctx, gradient):
        root, = ctx.saved_tensors
        scaled = gradient * root
        return scaled - root * scaled.sum(-1, keepdim=True) / root.sum(-1, keepdim=True)


class Node(TableModel):
    """NODE (Popov et al. 2019) with the paper's default architecture: one layer of 2048 trees of depth six. The authors' own
    layer writes the leaf shares as one product over all levels; this doubles them level by level, which is less work."""

    def __init__(self, columns=14, categorical=tuple(range(6, 14)), cardinalities=ADULT_CATEGORIES, outputs=2, trees=2048, depth=6,
                 channels=3, layers=1, max_features=None, widths=None) -> None:
        super().__init__(columns, categorical, cardinalities)
        widths = widths if widths is not None else [min(50, (count + 1) // 2) for count in self.cardinalities]
        self.tables = nn.ModuleList(nn.Embedding(count, width) for count, width in zip(self.cardinalities, widths))
        self.own = columns - len(self.cardinalities) + sum(widths)
        self.outputs, self.trees, self.depth, self.channels = outputs, trees, depth, channels
        self.inputs = [min(self.own + i * trees * channels, max_features or 1 << 60) for i in range(layers)]
        self.choices = nn.ParameterList(torch.rand(trees * depth, count) for count in self.inputs)
        self.thresholds = nn.ParameterList(torch.zeros(1, trees * depth) for _ in self.inputs)
        self.temperatures = nn.ParameterList(torch.zeros(1, trees * depth) for _ in self.inputs)
        self.leaves = nn.ParameterList(torch.randn(trees, 1 << depth, channels) for _ in self.inputs)

    def scores(self, x: torch.Tensor) -> torch.Tensor:
        numbers, codes = self.split(x)
        rows = torch.cat([numbers, *(table(codes[:, i]) for i, table in enumerate(self.tables))], 1)
        earlier, total = rows[:, :0], 0.0
        for count, choice, threshold, temperature, leaves in zip(self.inputs, self.choices, self.thresholds, self.temperatures, self.leaves):
            features = torch.cat([rows, earlier[:, earlier.shape[1] - (count - self.own):]], 1)
            distance = ((features @ Entmax15.apply(choice).T - threshold) * (-temperature).exp()).clamp(-2, 2)
            over = (0.5 + distance * (8 - distance.square()).sqrt() / 8).view(-1, self.trees, self.depth).transpose(0, 1)
            shares = torch.stack([over[..., 0], 1 - over[..., 0]], -1)
            for level in range(1, self.depth):
                upper = shares * over[..., level:level + 1]
                shares = torch.cat([upper, shares - upper], -1)
            trees = shares @ leaves
            total = total + trees[..., :self.outputs].sum(0)
            earlier = torch.cat([earlier, trees.transpose(0, 1).flatten(1)], 1)
        return total / (self.trees * len(self.inputs))

    def library_order(self):
        yield from (table.weight for table in self.tables)
        for parts in zip(self.choices, self.thresholds, self.temperatures, self.leaves):
            yield from parts



class TabR(TableModel):
    """TabR-S (Gorishniy et al. 2024) with the authors' default settings: width 265, one block after the lookup, 96 neighbours. The
    known rows are as many as the training rows of the Adult data set. As in the authors' code, the keys of all known rows are
    computed for every batch, and the search compares every pair; theirs calls faiss for the same."""

    def __init__(self, columns=14, categorical=tuple(range(6, 14)), cardinalities=ADULT_CATEGORIES, outputs=2, width=265, multiplier=2.0,
                 blocks=1, neighbors=96, dropout=0.38852797479169876, context_dropout=0.38920071545944357, known=26_048) -> None:
        super().__init__(columns, categorical, cardinalities)
        hidden, self.neighbors = int(width * multiplier), neighbors
        self.categories = sum(self.cardinalities)
        self.targets = nn.Embedding(outputs, width)
        nn.init.uniform_(self.targets.weight, -1.0, 1.0)
        self.encoder = nn.Linear(self.numeric.numel() + self.categories, width)
        self.key = nn.Linear(width, width)
        self.value = nn.Sequential(nn.Linear(width, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, width, bias=False))
        self.context_dropout = nn.Dropout(context_dropout)
        self.blocks = nn.ModuleList(
            nn.Sequential(nn.LayerNorm(width), nn.Linear(width, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, width))
            for _ in range(blocks))
        self.head = nn.Sequential(nn.LayerNorm(width), nn.ReLU(), nn.Linear(width, outputs))
        if known:
            rows, classes = self.make_batch(known, torch.device("cpu"))
            self.register_buffer("known", rows, persistent=False)
            self.register_buffer("known_classes", classes, persistent=False)

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        numbers, codes = self.split(x)
        marks = F.one_hot(codes + self.offsets, self.categories).sum(1) if self.categories else codes
        encoded = self.encoder(torch.cat([numbers, marks.to(x.dtype)], 1))
        return encoded, self.key(encoded)

    def look_up(self, x: torch.Tensor, classes: torch.Tensor | None, known: torch.Tensor, known_classes: torch.Tensor) -> torch.Tensor:
        """classes are those of x when it is a training batch, whose rows look at each other but not at themselves."""
        keys = self.encode(known)[1]
        encoded, query = self.encode(x)
        if classes is not None:
            keys, known_classes = torch.cat([query, keys]), torch.cat([classes, known_classes])
        with torch.no_grad():
            distances = keys.square().sum(1) - 2 * query @ keys.T
            if classes is not None:
                distances.fill_diagonal_(torch.inf)
            nearest = distances.topk(self.neighbors, largest=False).indices
        difference = query[:, None] - keys[nearest]
        weights = self.context_dropout(F.softmax(-difference.square().sum(-1), dim=-1))
        values = self.targets(known_classes[nearest]) + self.value(difference)
        encoded = encoded + (weights[:, None] @ values).squeeze(1)
        for block in self.blocks:
            encoded = encoded + block(encoded)
        return self.head(encoded)

    def scores(self, x: torch.Tensor) -> torch.Tensor:
        return self.look_up(x, None, self.known, self.known_classes)

    def training_loss(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return F.cross_entropy(self.look_up(x, y, self.known, self.known_classes), y)

    def library_order(self):
        yield self.targets.weight
        for module in self.modules():
            if isinstance(module, nn.Linear):
                yield module.weight.T
                if module.bias is not None:
                    yield module.bias
            elif isinstance(module, nn.LayerNorm):
                yield from module.parameters()


TABULAR_MODELS = {"ft-transformer": FTTransformer, "autoint": AutoInt, "gandalf": Gandalf, "tab-transformer": TabTransformer, "saint": Saint,
                  "tabnet": TabNet, "node": Node, "tabr": TabR}
