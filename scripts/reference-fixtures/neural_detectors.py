"""PyTorch versions of Deep SVDD and DAGMM, written from the papers, for offered_models_reference.json.

Deep SVDD: Ruff et al. (2018), Section 4.1. Bias-free network, batch normalization without affine parameters, leaky ReLU
(0.1), uniform Glorot weights, Adam at 1e-4 then 1e-5, weight decay 1e-6, batches of 200, 250 + 100 epochs for the
autoencoder and 150 + 100 for the one-class objective. Batch-norm eps and the lifted center follow the authors' code.

DAGMM: Zong et al. (2018), Section 4.3, the Arrhythmia network (one hidden layer): FC(d,10,tanh)-FC(10,2)-FC(2,10,tanh)-
FC(10,d) and FC(4,10,tanh)-Drop(0.5)-FC(10,2,softmax), Adam at 1e-4, 10000 epochs, batches of 128, lambda 0.1 and 0.005.

Both networks read z-scored columns, as the detectors do. Pinned: torch 2.x (CPU).
"""
import math

import numpy as np
import torch
from torch import nn


def scaled(train, *others):
    mean, sd = train.mean(0), train.std(0)
    sd = np.where(sd < 1e-10, 1, sd)
    return [torch.tensor((x - mean) / sd, dtype=torch.float32) for x in (train, *others)]


def batches(n, size):
    order = torch.randperm(n)
    return [order[i:i + size] for i in range(0, n, size)]


def mlp(dims):
    layers = []
    for i, (a, b) in enumerate(zip(dims, dims[1:])):
        linear = nn.Linear(a, b, bias=False)
        nn.init.xavier_uniform_(linear.weight)
        layers.append(linear)
        if i < len(dims) - 2:
            layers += [nn.BatchNorm1d(b, eps=1e-4, affine=False), nn.LeakyReLU(0.1)]
    return nn.Sequential(*layers)


def deep_svdd(train, query, seed, hidden=64, code=32, epochs=250):
    torch.manual_seed(seed)
    x, q = scaled(train, query)
    d = x.shape[1]
    encoder, decoder = mlp([d, hidden, hidden, code]), mlp([code, hidden, hidden, d])

    def fit(parameters, count, first, loss):
        optimizer = torch.optim.Adam(parameters, lr=1e-4, weight_decay=1e-6)
        for epoch in range(count):
            if epoch == first:
                optimizer.param_groups[0]["lr"] = 1e-5
            for rows in batches(len(x), 200):
                optimizer.zero_grad()
                loss(x[rows]).backward()
                optimizer.step()

    pretraining = epochs * 7 // 5
    fit([*encoder.parameters(), *decoder.parameters()], pretraining, pretraining * 5 // 7,
        lambda b: ((decoder(encoder(b)) - b) ** 2).sum(1).mean())
    encoder.eval()
    with torch.no_grad():
        center = encoder(x).mean(0)
    center[(center.abs() < 0.1) & (center < 0)] = -0.1
    center[(center.abs() < 0.1) & (center >= 0)] = 0.1
    encoder.train()
    fit(encoder.parameters(), epochs, epochs * 3 // 5, lambda b: ((encoder(b) - center) ** 2).sum(1).mean())
    encoder.eval()
    with torch.no_grad():
        return [((encoder(b) - center) ** 2).sum(1).numpy() for b in (x, q)]


def dagmm(train, query, seed, latent=2, hidden=10, mixtures=2, epochs=10000):
    torch.manual_seed(seed)
    x, q = scaled(train, query)
    d = x.shape[1]
    encoder = nn.Sequential(nn.Linear(d, hidden), nn.Tanh(), nn.Linear(hidden, latent))
    decoder = nn.Sequential(nn.Linear(latent, hidden), nn.Tanh(), nn.Linear(hidden, d))
    estimation = nn.Sequential(nn.Linear(latent + 2, hidden), nn.Tanh(), nn.Dropout(0.5), nn.Linear(hidden, mixtures),
                               nn.Softmax(1))
    networks = nn.ModuleList([encoder, decoder, estimation])
    for module in networks.modules():
        if isinstance(module, nn.Linear):
            nn.init.xavier_normal_(module.weight)
            nn.init.zeros_(module.bias)

    def represent(b):
        code = encoder(b)
        back = decoder(code)
        size = b.norm(dim=1).clamp_min(1e-10)
        error = ((b - back) ** 2).sum(1)
        distance = (error + 1e-20).sqrt() / size
        cosine = (b * back).sum(1) / (size * back.norm(dim=1).clamp_min(1e-10))
        return torch.cat([code, distance[:, None], cosine[:, None]], 1), error

    def mixture(z, gamma):
        total = gamma.sum(0)
        mean = gamma.T @ z / total[:, None]
        diff = z[:, None] - mean
        covariance = torch.einsum("nk,nki,nkj->kij", gamma, diff, diff) / total[:, None, None]
        return total / len(z), mean, covariance + 1e-6 * torch.eye(z.shape[1])

    def energy(z, weight, mean, covariance):
        factor = torch.linalg.cholesky(covariance)
        diff = (z[:, None] - mean).permute(1, 2, 0)
        distance = (torch.linalg.solve_triangular(factor, diff, upper=False) ** 2).sum(1).T
        log_det = 2 * factor.diagonal(dim1=1, dim2=2).log().sum(1)
        return -torch.logsumexp(weight.log() - 0.5 * (distance + log_det + z.shape[1] * math.log(2 * math.pi)), 1)

    optimizer = torch.optim.Adam(networks.parameters(), lr=1e-4)
    for _ in range(epochs):
        for rows in batches(len(x), 128):
            z, error = represent(x[rows])
            parameters = mixture(z, estimation(z))
            penalty = (1 / parameters[2].diagonal(dim1=1, dim2=2)).sum()
            loss = error.mean() + 0.1 * energy(z, *parameters).mean() + 0.005 * penalty
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    networks.eval()
    with torch.no_grad():
        z = represent(x)[0]
        parameters = mixture(z, estimation(z))
        return [energy(represent(b)[0], *parameters).numpy() for b in (x, q)]
