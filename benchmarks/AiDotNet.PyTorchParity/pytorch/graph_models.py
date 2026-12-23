"""The graph rows' twins: the authors' GCN, GAT, GraphSAGE and GIN at their published settings, on PyTorch Geometric.

The node rows train on one Cora-sized graph (2,708 nodes, 1,433 features, 7 classes) and score the first LABELLED
nodes. The graph is a ring plus a chord i -> i+7 from every node, undirected: 5,416 edges against Cora's 5,429. The GIN
row classifies batches of 18-node graphs, the average size of MUTAG's.

Every twin takes its settings from the authors' training program, as AiDotNet's network does by default: Adam (AdamW
without weight decay is the same update and has PyTorch's fused kernel), the L2 term as part of the loss, and no
gradient clipping, except for GraphSAGE's clipping by value.

Needs: python -m pip install torch_geometric==2.8.1
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, GINConv, SimpleConv, global_add_pool
from torch_geometric.nn.conv.gcn_conv import gcn_norm
from torch_geometric.utils import add_self_loops, softmax

NODES, FEATURES, CLASSES, WORDS = 2708, 1433, 7, 18
GIN_NODES, GIN_FEATURES, GIN_CLASSES = 18, 7, 2


def ring_with_chords(nodes: int, chord: int, graphs: int = 1) -> torch.Tensor:
    """[2, edges]: `graphs` separate copies of a ring with a chord i -> i+chord from every node, in both directions."""
    index = torch.arange(nodes)
    pairs = [torch.stack([index, (index + step) % nodes]) for step in (1, chord)]
    edges = torch.cat(pairs + [pair.flip(0) for pair in pairs], dim=1)
    return torch.cat([edges + graph * nodes for graph in range(graphs)], dim=1)


def l2(parameters) -> torch.Tensor:
    """tf.nn.l2_loss, summed."""
    return 0.5 * sum(parameter.square().sum() for parameter in parameters)


def reset_like_authors(module: nn.Module) -> None:
    """Glorot-uniform weights and zero biases, the initialization of all four training programs' dense weights."""
    for name, parameter in module.named_parameters():
        if parameter.dim() > 1:
            nn.init.xavier_uniform_(parameter)
        elif "bias" in name:
            nn.init.zeros_(parameter)


class NodeClassifier(nn.Module):
    """One sample is the whole graph, so these rows run at batch size 1. Input [nodes, features]."""

    labelled = 140
    gradient_clipping = None

    @classmethod
    def make_batch(cls, batch_size: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        """Cora-like features: 18 of the 1,433 words per node, scaled to sum to one as the programs do. Half of a node's
        words, on average, come from the 1/7 of the vocabulary that belongs to its class, so the loss can fall."""
        if batch_size != 1:
            raise ValueError("The node rows run on one whole graph: use --batch-size 1 --inference-batches 1.")
        classes = torch.randint(CLASSES, (NODES,))
        words = torch.randint(FEATURES, (NODES, WORDS))
        own = torch.randint(FEATURES // CLASSES, (NODES, WORDS)) * CLASSES + classes[:, None]
        x = torch.zeros(NODES, FEATURES).scatter_(1, torch.where(torch.rand(NODES, WORDS) < 0.5, own, words), 1.0)
        return (x / x.sum(dim=1, keepdim=True)).to(device), classes[:cls.labelled].to(device)

    def regularization(self) -> torch.Tensor | float:
        return 0.0

    def training_loss(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return F.cross_entropy(self(x)[:self.labelled], y) + self.regularization()


class CoraGCN(NodeClassifier):
    """github.com/tkipf/gcn: 1,433 -> 16 (ReLU) -> 7 without biases, dropout 0.5 on both inputs, Adam 0.01, L2 5e-4 on
    the first layer. The normalized edge weights are computed once."""

    optimizer_settings = {"lr": 0.01, "weight_decay": 0.0}

    def __init__(self) -> None:
        super().__init__()
        edges, weights = gcn_norm(ring_with_chords(NODES, 7), num_nodes=NODES)
        self.register_buffer("edges", edges)
        self.register_buffer("edge_weights", weights)
        self.first = GCNConv(FEATURES, 16, bias=False, normalize=False)
        self.second = GCNConv(16, CLASSES, bias=False, normalize=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.first(F.dropout(x, 0.5, self.training), self.edges, self.edge_weights))
        return self.second(F.dropout(h, 0.5, self.training), self.edges, self.edge_weights)

    def regularization(self) -> torch.Tensor:
        return 5e-4 * l2(self.first.parameters())


class AuthorsGATHeads(nn.Module):
    """One layer of github.com/PetarV-/GAT (utils/layers.py, sp_attn_head) for all heads at once. PyTorch Geometric's
    GATConv leaves out two parts of it: the dropout on the projected features and the biases of the two score terms."""

    def __init__(self, inputs: int, outputs: int, heads: int, dropout: float) -> None:
        super().__init__()
        self.outputs, self.heads, self.dropout = outputs, heads, dropout
        self.project = nn.Linear(inputs, heads * outputs, bias=False)
        self.target = nn.Parameter(torch.empty(heads, outputs))
        self.source = nn.Parameter(torch.empty(heads, outputs))
        self.target_bias = nn.Parameter(torch.zeros(heads))
        self.source_bias = nn.Parameter(torch.zeros(heads))
        self.bias = nn.Parameter(torch.zeros(heads * outputs))
        reset_like_authors(self)

    def forward(self, x: torch.Tensor, edges: torch.Tensor) -> torch.Tensor:
        source, target = edges[0], edges[1]
        nodes = x.shape[0]
        h = self.project(F.dropout(x, self.dropout, self.training)).view(nodes, self.heads, self.outputs)
        scores = F.leaky_relu(
            ((h * self.target).sum(-1) + self.target_bias)[target] + ((h * self.source).sum(-1) + self.source_bias)[source], 0.2)
        coefficients = F.dropout(softmax(scores, target, num_nodes=nodes), self.dropout, self.training)
        h = F.dropout(h, self.dropout, self.training)
        out = torch.zeros_like(h).index_add(0, target, coefficients[..., None] * h[source])
        return out.flatten(1) + self.bias


class CoraGAT(NodeClassifier):
    """github.com/PetarV-/GAT, execute_cora.py: 8 heads x 8 (ELU) -> 1 head x 7, both dropouts 0.6, Adam 0.005, L2 5e-4
    on all parameters."""

    optimizer_settings = {"lr": 0.005, "weight_decay": 0.0}

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("edges", add_self_loops(ring_with_chords(NODES, 7), num_nodes=NODES)[0])
        self.first = AuthorsGATHeads(FEATURES, 8, 8, dropout=0.6)
        self.second = AuthorsGATHeads(64, CLASSES, 1, dropout=0.6)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.second(F.elu(self.first(x, self.edges)), self.edges)

    def regularization(self) -> torch.Tensor:
        return 5e-4 * l2(self.parameters())


class CoraGraphSAGE(NodeClassifier):
    """github.com/williamleif/GraphSAGE, supervised_models.py with the mean aggregator: two layers of 128 for the node
    and 128 for its neighbours, L2-normalized embeddings, a dense class layer, Adam 0.01 with every gradient value
    clipped to [-5, 5]. Both sides aggregate over all neighbours; the graph has four per node, fewer than the program's
    samples of 25 and 10. 512 labelled nodes, its batch size."""

    labelled = 512
    optimizer_settings = {"lr": 0.01, "weight_decay": 0.0}
    gradient_clipping = "value"

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("edges", ring_with_chords(NODES, 7))
        self.mean = SimpleConv(aggr="mean")
        self.node = nn.ModuleList([nn.Linear(width, 128, bias=False) for width in (FEATURES, 256)])
        self.neighbors = nn.ModuleList([nn.Linear(width, 128, bias=False) for width in (FEATURES, 256)])
        self.head = nn.Linear(256, CLASSES)
        reset_like_authors(self)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for index, (node, neighbors) in enumerate(zip(self.node, self.neighbors)):
            x = torch.cat([node(x), neighbors(self.mean(x, self.edges))], dim=-1)
            if index == 0:
                x = F.relu(x)
        return self.head(F.normalize(x, dim=-1))


class GraphGIN(nn.Module):
    """github.com/weihua916/powerful-gnns with its defaults (GIN-0): four convolutions of width 64 with two-layer MLPs
    and batch normalization, sum pooling, one class layer with dropout 0.5 for the input and for every convolution, Adam
    0.01. Batches of 18-node graphs joined into one, as the program does. Input [graphs * 18, 7]."""

    optimizer_settings = {"lr": 0.01, "weight_decay": 0.0}
    gradient_clipping = None

    def __init__(self) -> None:
        super().__init__()
        self.graphs: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

        def mlp(inputs: int) -> nn.Module:
            return nn.Sequential(nn.Linear(inputs, 64), nn.BatchNorm1d(64), nn.ReLU(), nn.Linear(64, 64))

        self.convolutions = nn.ModuleList([GINConv(mlp(width)) for width in (GIN_FEATURES, 64, 64, 64)])
        self.norms = nn.ModuleList([nn.BatchNorm1d(64) for _ in self.convolutions])
        self.heads = nn.ModuleList([nn.Linear(width, GIN_CLASSES) for width in (GIN_FEATURES, 64, 64, 64, 64)])

    def make_batch(self, batch_size: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        """Standard-normal features; a graph's class is whichever of the first two features has the larger sum."""
        x = torch.randn(batch_size * GIN_NODES, GIN_FEATURES)
        self.graphs[batch_size] = (
            ring_with_chords(GIN_NODES, 5, batch_size).to(device),
            torch.arange(batch_size, device=device).repeat_interleave(GIN_NODES))
        y = x.view(batch_size, GIN_NODES, GIN_FEATURES)[..., :GIN_CLASSES].sum(dim=1).argmax(dim=-1)
        return x.to(device), y.to(device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        size = x.shape[0] // GIN_NODES
        edges, graph = self.graphs[size]
        total = F.dropout(self.heads[0](global_add_pool(x, graph, size)), 0.5, self.training)
        for convolution, norm, head in zip(self.convolutions, self.norms, self.heads[1:]):
            x = F.relu(norm(convolution(x, edges)))
            total = total + F.dropout(head(global_add_pool(x, graph, size)), 0.5, self.training)
        return total


ROWS = {
    "gcn-cora": (CoraGCN, (NODES, FEATURES)),
    "gat": (CoraGAT, (NODES, FEATURES)),
    "graphsage": (CoraGraphSAGE, (NODES, FEATURES)),
    "gin": (GraphGIN, (GIN_NODES, GIN_FEATURES)),
}
