"""Reference values for the neural anomaly detectors, from PyTorch and PyOD on the CPU.

network: a small network's weights, statistics and outputs before and after ten Adam steps on given batches, in double
precision and without dropout, so that every number is reproducible.
variational: the same for PyOD's VAE model and loss, with given normal draws.
mixture: the same for DAGMM. There is no official code, so the reference is the paper's equations with PyTorch's gradients.
adversarial: the same for PyOD's AnoGAN networks and training, and the paper's search for a row's code.
reencoding: the same for GANomaly after the authors' program, with linear layers.
sphere: the same for PyOD's DeepSVDD network and loss, and for the soft boundary after the authors' formula.
detectors: over 40 random seeds, PyOD's scores and threshold, with its defaults and with other
options. Random numbers differ between the programs, so the tests compare these distributions.

Usage: python -I anomaly_neural.py   (torch, pyod; versions are recorded in the file)
"""
import contextlib
import io
import json
import multiprocessing
import os

import numpy as np
import pyod
import torch
from pyod.models.anogan import Discriminator, Generator
from pyod.models.auto_encoder import AutoEncoder
from pyod.models.deep_svdd import DeepSVDD, InnerDeepSVDD
from pyod.models.vae import VAE, VAEModel, vae_loss
from pyod.utils.torch_utility import LinearBlock

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
FIXTURE = os.path.join(ROOT, "tests", "AiDotNet.Tests", "UnitTests", "AnomalyDetection", "ReferenceData",
                       "anomaly_neural_reference.json")
SEEDS = 40


def numbers(values):
    return [float(v) for v in np.asarray(values, dtype=float).ravel()]


def weights(blocks):
    """The order of DenseNetwork: per block weights by input then output, biases, scales, shifts."""
    parts = []
    for block in blocks:
        linear = block.linear if isinstance(block, LinearBlock) else block
        parts += [linear.weight.T, linear.bias]
        if isinstance(block, LinearBlock) and block.batch_norm:
            parts += [block.bn.weight, block.bn.bias]
    return numbers(torch.cat([p.detach().reshape(-1) for p in parts]))


def statistics(blocks):
    parts = [t for b in blocks if isinstance(b, LinearBlock) and b.batch_norm for t in (b.bn.running_mean, b.bn.running_var)]
    return numbers(torch.cat(parts)) if parts else []


def network_case(activation, decay):
    torch.manual_seed(3)
    blocks = [LinearBlock(4, 6, activation_name=activation, batch_norm=True), LinearBlock(6, 3, activation_name=activation),
              torch.nn.Linear(3, 4)]
    model = torch.nn.Sequential(*blocks).double()
    x = torch.from_numpy(np.random.default_rng(5).normal(size=(16, 4)).round(6))
    case = {"activation": activation, "weightDecay": decay, "rows": numbers(x), "weights": weights(blocks)}
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=decay)
    losses = []
    for step in range(10):
        batch = x[8 * (step % 2):8 * (step % 2) + 8].clone().requires_grad_(True)
        optimizer.zero_grad()
        loss = torch.nn.functional.mse_loss(model(batch), batch.detach())
        loss.backward()
        if step == 0:
            case["inputGradient"] = numbers(batch.grad)
        optimizer.step()
        losses.append(loss.item())
    model.eval()
    case.update(losses=losses, trainedWeights=weights(blocks), statistics=statistics(blocks), output=numbers(model(x).detach()))
    return case


def variational_blocks(model):
    return [*model.encoder, model.encoder_mu, model.encoder_logvar, *model.decoder]


def variational_case(beta, capacity, logvar_shift=0.0):
    """Ten Adam steps on two batches in turn. The shift moves log variances beyond the limits of -30 and 20."""
    torch.manual_seed(4)
    model = VAEModel(4, [6, 5], [5, 6], 2, "tanh", "identity", batch_norm=True, dropout_rate=0.0).double()
    with torch.no_grad():
        model.encoder_logvar.bias[0] += logvar_shift
    rng = np.random.default_rng(6)
    x = torch.from_numpy(rng.normal(size=(16, 4)).round(6))
    draws = torch.from_numpy(rng.normal(size=(10, 8, 2)).round(6))
    case = {"beta": beta, "capacity": capacity, "rows": numbers(x), "draws": numbers(draws),
            "weights": weights(variational_blocks(model))}
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=1e-3)
    losses = []
    for step in range(10):
        batch = x[8 * (step % 2):][:8]
        mean, logvar = model.encode(batch)
        code = mean + draws[step] * torch.exp(0.5 * torch.clamp(logvar, -30.0, 20.0))
        loss = vae_loss(batch, model.decode(code), mean, logvar, beta, float("inf") if capacity is None else capacity,
                        (-30.0, 20.0))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    model.eval()
    with torch.no_grad():
        output = model.decode(model.encode(x)[0])
    return {**case, "losses": losses, "trainedWeights": weights(variational_blocks(model)),
            "statistics": statistics(variational_blocks(model)), "output": numbers(output)}


def sphere_case(use_ae, nu):
    """Twelve steps in PyOD's training loop. With nu, the radius follows from the batch after the first four steps."""
    torch.manual_seed(8)
    model = InnerDeepSVDD(4, use_ae, [6, 5, 3], "tanh", "sigmoid", 0.0, 5e-7).double()
    layers = [m for m in model.model if isinstance(m, torch.nn.Linear)]
    flat = lambda: numbers(torch.cat([m.weight.detach().T.reshape(-1) for m in layers]))
    x = torch.from_numpy(np.random.default_rng(9).normal(size=(20, 4)).round(6))
    case = {"useAutoencoder": use_ae, "nu": nu, "rows": numbers(x), "weights": flat()}
    center = model._init_c(x)
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=1e-3)
    radius, losses = 0.0, []
    for step in range(12):
        batch = x[10 * (step % 2):][:10]
        output = model(batch)
        squared = ((output - center) ** 2).sum(1)
        loss = squared.mean() if nu is None else radius ** 2 + torch.clamp(squared - radius ** 2, min=0).mean() / nu
        if use_ae:
            loss = loss + ((output - batch) ** 2).mean()
        losses.append(loss.item())
        optimizer.zero_grad()
        (loss + 1e-6 * sum(torch.linalg.norm(p) for p in model.parameters())).backward()
        optimizer.step()
        if nu is not None and step >= 4:
            radius = float(np.quantile(np.sqrt(squared.detach().numpy()), 1 - nu))
    return {**case, "center": numbers(center), "losses": losses, "trainedWeights": flat(), "radius": radius}


class Dagmm:
    """Zong et al. 2018 (ICLR), equations 1 to 7, with PyTorch's layers, starting weights and Adam. The paper fixes neither
    the starting weights nor how a covariance stays invertible; `ridge` is added to its diagonal."""

    def __init__(self, columns, hidden, latent, estimation, mixtures, dropout=0.0, ridge=1e-6):
        def chain(sizes, rate):
            layers = []
            for i, (a, b) in enumerate(zip(sizes, sizes[1:])):
                layers.append(torch.nn.Linear(a, b))
                if i < len(sizes) - 2:
                    layers += [torch.nn.Tanh(), torch.nn.Dropout(rate)]
            return torch.nn.Sequential(*layers).double()

        encoder = [columns, *hidden, latent]
        self.parts = torch.nn.ModuleList([chain(encoder, 0.0), chain(encoder[::-1], 0.0),
                                          chain([latent + 2, *estimation, mixtures], dropout)])
        self.ridge = ridge

    def linear(self):
        return [m for part in self.parts for m in part if isinstance(m, torch.nn.Linear)]

    def features(self, x):
        code = self.parts[0](x)
        output = self.parts[1](code)
        distance = (x - output).norm(dim=1, keepdim=True) / x.norm(dim=1, keepdim=True)
        similarity = torch.nn.functional.cosine_similarity(x, output, dim=1)[:, None]
        return torch.cat([code, distance, similarity], 1), output

    def mixture(self, z):
        members = torch.softmax(self.parts[2](z), 1)
        totals = members.sum(0)
        means = members.T @ z / totals[:, None]
        centred = z[:, None] - means
        covariances = torch.einsum("nk,nka,nkb->kab", members, centred, centred) / totals[:, None, None]
        return totals / len(z), means, covariances + self.ridge * torch.eye(z.shape[1], dtype=z.dtype)

    @staticmethod
    def energy(z, mixture):
        shares, means, covariances = mixture
        logs = torch.distributions.MultivariateNormal(means, covariances).log_prob(z[:, None])
        return -torch.logsumexp(shares.log() + logs, 1)

    def objective(self, x, energy_weight, penalty):
        z, output = self.features(x)
        mixture = self.mixture(z)
        return ((x - output) ** 2).sum(1).mean() + energy_weight * self.energy(z, mixture).mean() \
            + penalty * (1.0 / torch.diagonal(mixture[2], dim1=1, dim2=2)).sum()

    def train(self, batches, energy_weight, penalty, rate, decay):
        optimizer = torch.optim.Adam(self.parts.parameters(), lr=rate, weight_decay=decay)
        self.parts.train()
        losses = []
        for batch in batches:
            loss = self.objective(batch, energy_weight, penalty)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        self.parts.eval()
        return losses


def mixture_case(energy_weight, penalty, mixtures, ridge):
    torch.manual_seed(5)
    model = Dagmm(5, [6, 4], 2, [7], mixtures, ridge=ridge)
    x = torch.from_numpy(np.random.default_rng(7).normal(size=(24, 5)).round(6))
    case = {"energyWeight": energy_weight, "penalty": penalty, "mixtures": mixtures, "ridge": ridge, "rows": numbers(x),
            "weights": weights(model.linear())}
    losses = model.train([x[12 * (i % 2):][:12] for i in range(10)], energy_weight, penalty, 0.01, 1e-3)
    with torch.no_grad():
        z, _ = model.features(x)
        energies = model.energy(z, model.mixture(z))
    return {**case, "losses": losses, "trainedWeights": weights(model.linear()), "energies": numbers(energies)}


class DagmmDetector:
    """The detector around it: standardized columns, shuffled batches, and the training rows' mixture for scoring."""

    def __init__(self, seed, hidden=(60, 30, 10), latent=1, estimation=(10,), mixtures=4, epochs=200, rate=1e-4, batch=1024,
                 contamination=0.1, energy_weight=0.1, penalty=0.005, dropout=0.5, decay=0.0, ridge=1e-6):
        torch.manual_seed(seed)
        self.__dict__.update({k: v for k, v in locals().items() if k != "self"})

    def fit(self, x):
        self.mean, self.std = x.mean(0), x.std(0) + 1e-8
        x = torch.from_numpy((x - self.mean) / self.std)
        self.model = Dagmm(x.shape[1], self.hidden, self.latent, self.estimation, self.mixtures, self.dropout, self.ridge)
        size = min(self.batch, len(x))
        batches = (x[order[i:i + size]] for order in (torch.randperm(len(x)) for _ in range(self.epochs))
                   for i in range(0, len(x) - size + 1, size))
        self.model.train(batches, self.energy_weight, self.penalty, self.rate, self.decay)
        with torch.no_grad():
            z, _ = self.model.features(x)
            self.fitted = self.model.mixture(z)
            self.threshold_ = np.quantile(self.model.energy(z, self.fitted).numpy(), 1 - self.contamination)
        return self

    def decision_function(self, x):
        with torch.no_grad():
            z, _ = self.model.features(torch.from_numpy((x - self.mean) / self.std))
            return self.model.energy(z, self.fitted).numpy()


def adversarial_step(generator, discriminator, g, d, rows, codes, label):
    """One batch of PyOD's AnoGAN.fit, which cannot be called on its own."""
    bce = torch.nn.functional.binary_cross_entropy
    made = generator(codes)
    real, fake = discriminator(rows), discriminator(made.detach())
    loss_d = bce(real, torch.full_like(real, label)) + bce(fake, torch.zeros_like(fake))
    d.zero_grad()
    loss_d.backward()
    d.step()
    answer = discriminator(made)
    loss_g = bce(answer, torch.ones_like(answer))
    g.zero_grad()
    loss_g.backward()
    g.step()
    return loss_d.item(), loss_g.item()


def search_codes(generator, discriminator, rows, starts, steps, rate, weight, layer):
    """The paper's equations 3 to 6: only the codes move, and the best of the starting codes counts."""
    linear = [i for i, m in enumerate(discriminator.model) if isinstance(m, torch.nn.Linear)]
    describe = discriminator.model[:linear[layer - 1] + 2]
    generator.eval()
    discriminator.eval()

    def losses(z):
        made = generator(z.reshape(-1, z.shape[2])).reshape(len(rows), len(starts), -1)
        residual = (rows[:, None] - made).abs().sum(2)
        return (1 - weight) * residual + weight * (describe(rows)[:, None] - describe(made)).abs().sum(2)

    codes = starts.repeat(len(rows), 1, 1).clone().requires_grad_(True)
    optimizer = torch.optim.Adam([codes], lr=rate)
    for _ in range(steps):
        optimizer.zero_grad()
        losses(codes).sum().backward()
        optimizer.step()
    return losses(codes).min(1).values.detach().numpy()


def linear_layers(network):
    return [m for m in network.model if isinstance(m, torch.nn.Linear)]


def adversarial_case(weight, layer, label, first_decay):
    torch.manual_seed(13)
    generator = Generator(2, 4, [6, 5], 0.0, "tanh", None).double()
    discriminator = Discriminator(4, [6, 3], 0.0, "tanh").double()
    layers = linear_layers(generator) + linear_layers(discriminator)
    random = np.random.default_rng(17)
    x = torch.from_numpy(random.normal(size=(16, 4)).round(6))
    codes = torch.from_numpy(random.uniform(size=(6, 8, 2)).round(6))
    starts = torch.from_numpy(random.uniform(size=(3, 2)).round(6))
    case = {"discriminationWeight": weight, "featureLayer": layer, "realLabel": label, "firstDecay": first_decay, "rows": numbers(x),
            "codes": numbers(codes), "starts": numbers(starts), "weights": weights(layers)}
    g = torch.optim.Adam(generator.parameters(), lr=0.01, betas=(first_decay, 0.999))
    d = torch.optim.Adam(discriminator.parameters(), lr=0.01, betas=(first_decay, 0.999))
    losses = [adversarial_step(generator, discriminator, g, d, x[8 * (i % 2):8 * (i % 2) + 8], codes[i], label) for i in range(6)]
    case.update(losses=numbers(losses), trainedWeights=weights(layers),
                scores=numbers(search_codes(generator, discriminator, x, starts, 12, 0.05, weight, layer)))
    return case


class AdversarialDetector:
    """PyOD's networks and training with the paper's score."""

    def __init__(self, seed, latent=2, generator=(20, 10, 3, 10, 20), discriminator=(20, 10, 5), epochs=500, rate=1e-3, steps=500,
                 contamination=0.1, weight=0.1, batch=32, query_rate=0.01, dropout=0.2, activation="tanh", label=0.9,
                 first_decay=0.9, layer=3, restarts=8):
        torch.manual_seed(seed)
        self.__dict__.update({k: v for k, v in locals().items() if k != "self"})

    def fit(self, x):
        self.mean, self.std = x.mean(0), x.std(0)
        x = torch.from_numpy((x - self.mean) / self.std)
        self.g = Generator(self.latent, x.shape[1], list(self.generator), self.dropout, self.activation, None).double()
        self.d = Discriminator(x.shape[1], list(self.discriminator), self.dropout, self.activation).double()
        g, d = (torch.optim.Adam(n.parameters(), lr=self.rate, betas=(self.first_decay, 0.999)) for n in (self.g, self.d))
        for _ in range(self.epochs):
            for rows in x[torch.randperm(len(x))].split(self.batch):
                adversarial_step(self.g, self.d, g, d, rows, torch.rand(len(rows), self.latent, dtype=torch.float64), self.label)
        self.starts = torch.rand(self.restarts, self.latent, dtype=torch.float64)
        self.threshold_ = np.quantile(self.score(x), 1 - self.contamination)
        return self

    def score(self, x):
        return search_codes(self.g, self.d, x, self.starts, self.steps, self.query_rate, self.weight, self.layer)

    def decision_function(self, x):
        return self.score(torch.from_numpy((x - self.mean) / self.std))


class Ganomaly:
    """The networks of github.com/samet-akcay/ganomaly with linear layers in place of convolutions, and its training step."""

    def __init__(self, columns, hidden, latent, rate, weights=(1, 50, 1), first_decay=0.5, norm=True, restart=False):
        def chain(sizes, decoder):
            layers = []
            for i, (a, b) in enumerate(zip(sizes, sizes[1:])):
                layers.append(torch.nn.Linear(a, b))
                if i < len(sizes) - 2:
                    if norm and (decoder or i > 0):
                        layers.append(torch.nn.BatchNorm1d(b))
                    layers.append(torch.nn.ReLU() if decoder else torch.nn.LeakyReLU(0.2))
            return torch.nn.Sequential(*layers).double()

        encoder = [columns, *hidden, latent]
        self.parts = torch.nn.ModuleList([chain(encoder, False), chain(encoder[::-1], True), chain(encoder, False),
                                          chain([columns, *hidden, 1], False)])
        self.weights, self.restart = weights, restart
        self.g = torch.optim.Adam(self.parts[:3].parameters(), lr=rate, betas=(first_decay, 0.999))
        self.d = torch.optim.Adam(self.parts[3].parameters(), lr=rate, betas=(first_decay, 0.999))

    def flat(self):
        """The weights in the order of DenseNetwork, and the running statistics."""
        weight, statistic = [], []
        for part in self.parts:
            for m in part:
                if isinstance(m, torch.nn.Linear):
                    weight += [m.weight.detach().T, m.bias.detach()]
                elif isinstance(m, torch.nn.BatchNorm1d):
                    weight += [m.weight.detach(), m.bias.detach()]
                    statistic += [m.running_mean, m.running_var]
        return [numbers(torch.cat([t.reshape(-1) for t in ts])) if ts else [] for ts in (weight, statistic)]

    def step(self, x):
        mse, bce = torch.nn.functional.mse_loss, torch.nn.functional.binary_cross_entropy_with_logits
        features = self.parts[3][:-1]
        z = self.parts[0](x)
        made = self.parts[1](z)
        again = self.parts[2](made)
        f_real, f_fake = features(x), features(made)
        loss_g = self.weights[0] * mse(f_fake, f_real) + self.weights[1] * (made - x).abs().mean() + self.weights[2] * mse(again, z)
        # Before the generator's step, whose losses no longer reach the discriminator
        for m in self.parts[3]:
            if isinstance(m, torch.nn.BatchNorm1d):
                m.momentum = 0.0
        real, fake = self.parts[3](x), self.parts[3](made.detach())
        for m in self.parts[3]:
            if isinstance(m, torch.nn.BatchNorm1d):
                m.momentum = 0.1
        loss_d = 0.5 * (bce(real, torch.ones_like(real)) + bce(fake, torch.zeros_like(fake)))
        self.g.zero_grad()
        loss_g.backward(retain_graph=True)
        self.g.step()
        self.d.zero_grad()
        loss_d.backward()
        self.d.step()
        if self.restart and loss_d.item() < 1e-5:
            for m in self.parts[3]:
                if hasattr(m, "reset_parameters"):
                    m.reset_parameters()
        return loss_g.item(), loss_d.item()

    def differences(self, x):
        self.parts.eval()
        with torch.no_grad():
            z = self.parts[0](x)
            return (z - self.parts[2](self.parts[1](z))).numpy()


def reencoding_case(norm, loss_weights, first_decay, rate):
    """With normalization the settings are gentle: Adam amplifies rounding in the biases before it, whose gradient is 0. A change of
    1e-15 in the starting weights moves these results by 2e-9 at most, but by 1e-7 with the weights (1, 50, 1) and rate 0.01."""
    torch.manual_seed(19)
    model = Ganomaly(4, [6, 5], 3, rate, loss_weights, first_decay, norm)
    x = torch.from_numpy(np.random.default_rng(23).normal(size=(16, 4)).round(6))
    case = {"batchNormalization": norm, "lossWeights": numbers(loss_weights), "firstDecay": first_decay, "learningRate": rate,
            "rows": numbers(x), "weights": model.flat()[0]}
    losses = [model.step(x[8 * (i % 2):8 * (i % 2) + 8]) for i in range(6)]
    weight, statistic = model.flat()
    return {**case, "losses": numbers(losses), "trainedWeights": weight, "statistics": statistic, "differences": numbers(model.differences(x))}


class GanomalyDetector:
    """Standardized columns, shuffled whole batches, and the score of the paper's equation 5 or of the authors' program."""

    def __init__(self, seed, hidden=(64,), latent=32, epochs=100, rate=2e-3, code=False, loss_weights=(1, 50, 1), batch=64,
                 contamination=0.1, first_decay=0.5, norm=True):
        torch.manual_seed(seed)
        self.__dict__.update({k: v for k, v in locals().items() if k != "self"})

    def fit(self, x):
        self.mean, self.std = x.mean(0), x.std(0)
        x = torch.from_numpy((x - self.mean) / self.std)
        self.model = Ganomaly(x.shape[1], self.hidden, self.latent, self.rate, self.loss_weights, self.first_decay, self.norm, self.code)
        size = min(self.batch, len(x))
        for _ in range(self.epochs):
            order = torch.randperm(len(x))
            for i in range(0, len(x) - size + 1, size):
                self.model.step(x[order[i:i + size]])
        self.threshold_ = np.quantile(self.score(x), 1 - self.contamination)
        return self

    def score(self, x):
        differences = self.model.differences(x)
        return (differences ** 2).mean(1) if self.code else np.abs(differences).sum(1)

    def decision_function(self, x):
        return self.score(torch.from_numpy((x - self.mean) / self.std))


class CodeSamples:
    """PyOD draws one code per row when scoring; this scores from the mean code (0) or averages several draws instead."""

    def __init__(self, samples):
        self.samples = samples

    def __call__(self, **options):
        samples = self.samples

        class Sampled(VAE):
            def build_model(self):
                super().build_model()
                draw = self.model.reparameterize
                self.model.reparameterize = lambda mean, logvar: \
                    mean if samples == 0 and not self.model.training else draw(mean, logvar)

            def evaluating_forward(self, batch_data):
                return np.mean([super(Sampled, self).evaluating_forward(batch_data) for _ in range(max(samples, 1))], axis=0)

        return Sampled(**options)


def dataset():
    rng = np.random.default_rng(11)
    factors = rng.normal(size=(300, 2))
    x = factors @ rng.normal(size=(2, 6)) + 0.1 * rng.normal(size=(300, 6))
    x = (x * np.array([1, 10, 0.1, 1, 5, 2]) + np.array([0, 100, 0, -3, 0, 1])).round(6)
    q = x[:4].copy()
    q[1, 1] += 30
    q[2, 2] -= 0.5
    q[3] = x.mean(0)
    return x, q.round(6)


def detector_case(name, create, x, q):
    scores, cuts = [], []
    for seed in range(SEEDS):
        model = create(seed).fit(x)
        scores.append(model.decision_function(q))
        cuts.append(model.threshold_)
    # One row of numbers per query row, and one for the threshold, over the seeds
    return {"detector": name[0], "option": name[1],
            "scores": [numbers(np.round(r, 9)) for r in np.array(scores, dtype=float).T], "thresholds": numbers(np.round(cuts, 9))}


def detector_cases(x):
    common = {"verbose": 0, "device": "cpu"}
    return [
        (("AutoencoderDetector", "default"), lambda s: AutoEncoder(random_state=s, **common)),
        (("AutoencoderDetector", "options"), lambda s: AutoEncoder(
            random_state=s, hidden_neuron_list=[16, 2], epoch_num=20, lr=0.005, batch_size=50, batch_norm=False,
            hidden_activation_name="tanh", dropout_rate=0.0, optimizer_params={"weight_decay": 1e-3},
            contamination=0.05, **common)),
        # The paper's loss, half the squared error plus the KL divergence, is this one times half the column count
        (("VAEDetector", "default"), lambda s: CodeSamples(0)(
            random_state=s, beta=2.0 / x.shape[1], capacity=float("inf"), **common)),
        (("VAEDetector", "pyod"), lambda s: VAE(random_state=s, **common)),
        (("VAEDetector", "draw"), lambda s: VAE(
            random_state=s, beta=2.0 / x.shape[1], capacity=float("inf"), **common)),
        (("VAEDetector", "options"), lambda s: CodeSamples(3)(
            random_state=s, latent_dim=3, encoder_neuron_list=[16, 8], decoder_neuron_list=[12], epoch_num=20, lr=0.005,
            batch_size=50, contamination=0.05, beta=0.2, capacity=1.5, hidden_activation_name="tanh", batch_norm=True,
            dropout_rate=0.1, optimizer_params={"weight_decay": 1e-3}, **common)),
        (("DAGMMDetector", "default"), DagmmDetector),
        (("DAGMMDetector", "options"), lambda s: DagmmDetector(
            s, (16,), 2, (8, 6), 2, 60, 0.002, 64, 0.05, 0.05, 0.01, 0.2, 1e-3, 1e-4)),
        (("DeepSVDDDetector", "default"), lambda s: DeepSVDD(x.shape[1], random_state=s, verbose=0)),
        (("DeepSVDDDetector", "options"), lambda s: DeepSVDD(
            x.shape[1], random_state=s, use_ae=True, hidden_neurons=[8, 6, 4], hidden_activation="tanh",
            output_activation="identity", epochs=20, batch_size=50, dropout_rate=0.1, l2_regularizer=1e-3,
            contamination=0.05, learning_rate=0.005, verbose=0)),
        (("AnoGANDetector", "short"), lambda s: AdversarialDetector(s, epochs=100, steps=100)),
        (("AnoGANDetector", "options"), lambda s: AdversarialDetector(
            s, 3, (12, 8), (10, 6), 60, 0.002, 40, 0.05, 0.3, 50, 0.05, 0.1, "relu", 1.0, 0.5, 1, 4)),
        (("GANomalyDetector", "default"), GanomalyDetector),
        (("GANomalyDetector", "code"), lambda s: GanomalyDetector(s, rate=2e-4, code=True)),
        (("GANomalyDetector", "options"), lambda s: GanomalyDetector(
            s, (12, 8), 3, 30, 0.005, False, (2, 20, 3), 40, 0.05, 0.9, False)),
    ]


def run_detector_case(index):
    torch.set_num_threads(1)
    x, q = dataset()
    return detector_case(*detector_cases(x)[index], x, q)


def build(detectors):
    x, q = dataset()
    return {
        "versions": {"torch": torch.__version__, "pyod": pyod.version.__version__},
        "network": [network_case(a, d) for a, d in (("relu", 0.0), ("tanh", 0.05), ("elu", 1e-5), ("leaky_relu", 0.0))],
        "variational": [variational_case(0.5, None), variational_case(1.0, 0.0), variational_case(2.0, 0.6),
                        variational_case(0.001, None, 25.0)],
        "mixture": [mixture_case(0.1, 0.005, 3, 1e-6), mixture_case(2.0, 0.0, 1, 1e-3), mixture_case(0.0, 0.05, 4, 1e-2)],
        "sphere": [sphere_case(False, None), sphere_case(True, None), sphere_case(False, 0.3)],
        "adversarial": [adversarial_case(0.0, 1, 0.9, 0.9), adversarial_case(0.4, 2, 1.0, 0.5)],
        "reencoding": [reencoding_case(True, (1, 5, 1), 0.5, 0.001), reencoding_case(False, (3, 5, 2), 0.9, 0.01)],
        "columns": x.shape[1], "train": numbers(x), "query": numbers(q),
        "detectors": detectors,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    with multiprocessing.Pool(4) as pool:
        detectors = pool.map(run_detector_case, range(len(detector_cases(dataset()[0]))), chunksize=1)
    with open(FIXTURE + ".new", "w", encoding="utf-8", newline="\n") as file:
        json.dump(build(detectors), file, separators=(",", ":"))
        file.write("\n")
    os.replace(FIXTURE + ".new", FIXTURE)
    print("written", FIXTURE)
