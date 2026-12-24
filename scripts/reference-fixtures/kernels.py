"""Generate the reference values of the kernels.

    python -I scripts/reference-fixtures/kernels.py

Writes tests/AiDotNet.Tests/IntegrationTests/Kernels/ReferenceData/kernels.json: two sets of points and, for each kernel, its
values between them by GPyTorch, scikit-learn or SciPy. A kernel that none of them has is computed from its definition, with
another method than the C# code uses. The script refuses to run against other versions.
"""

import itertools
import json
import math
import os
import sys

import gpytorch
import numpy as np
import scipy
import sklearn
import torch
from gpytorch import kernels as gk
from gpytorch.utils.interpolation import Interpolation
from scipy import integrate, interpolate, special
from sklearn.gaussian_process import kernels as sk
from sklearn.metrics import pairwise

PINNED = {"gpytorch": "1.15.2", "torch": "2.16.0", "scikit-learn": "1.10.0", "scipy": "1.18.1", "numpy": "2.5.5"}
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tests", "AiDotNet.Tests", "IntegrationTests", "Kernels",
                   "ReferenceData", "kernels.json")

torch.set_default_dtype(torch.float64)


def of_distance(function):
    return lambda a, b: np.vectorize(function, otypes=[float])(np.sqrt(((a[:, None] - b[None]) ** 2).sum(-1)))


def of_pairs(function):
    return lambda a, b: np.array([[function(p, q) for q in b] for p in a])


def torch_kernel(kernel, **settings):
    for name, value in settings.items():
        setattr(kernel, name, torch.as_tensor(value))
    return lambda a, b: kernel(torch.tensor(a), torch.tensor(b)).to_dense().detach().numpy()


def spectral_mixture(weights, means, scales):
    """Wilson and Adams (2013), equation 12: a weighted sum over the mixtures of products over the features.

    With several features GPyTorch multiplies the sums instead, so each mixture is a GPyTorch kernel of its own here.
    """
    def value(a, b):
        parts = [torch_kernel(gk.SpectralMixtureKernel(num_mixtures=1, ard_num_dims=3), mixture_weights=[1.0], mixture_means=[[np.broadcast_to(m, 3).tolist()]],
                              mixture_scales=[[np.broadcast_to(s, 3).tolist()]])(a, b) for m, s in zip(means, scales)]
        return sum(weight * part for weight, part in zip(weights, parts))
    return value


def arc_cosine(order, weight=1.0, bias=0.0):
    """Cho and Saul (2009), equation 1: twice the mean of step(u) step(v) (u v)^n over the normal pair (u, v)."""
    def value(p, q):
        a, b, c = bias + weight * p @ p, bias + weight * q @ q, bias + weight * p @ q
        angle = math.acos(max(-1.0, min(1.0, c / math.sqrt(a * b))))
        # In polar coordinates the radial part is 2^n n!, and the angle runs over the directions where both are positive.
        part = integrate.quad(lambda t: (math.cos(t) * math.cos(t - angle)) ** order, angle - math.pi / 2, math.pi / 2, epsabs=1e-13, epsrel=1e-13)[0]
        return math.sqrt(a * b) ** order * 2.0 ** order * math.factorial(order) * part / math.pi
    return of_pairs(value)


def deep_arc_cosine(order, weight, bias, layers):
    def value(p, q):
        a, b, c = bias + weight * p @ p, bias + weight * q @ q, bias + weight * p @ q
        for _ in range(layers):
            def step(u, v, w):
                # Two vectors of the plane with these lengths and this product.
                share = max(-1.0, min(1.0, w / math.sqrt(u * v)))
                second = math.sqrt(v) * np.array([[share, math.sqrt(1.0 - share * share)]])
                return bias + weight * arc_cosine(order)(np.array([[math.sqrt(u), 0.0]]), second)[0, 0]
            a, b, c = step(a, a, a), step(b, b, b), step(a, b, c)
        return c
    return of_pairs(value)


def spline(p, q):
    # The covariance of 1 + u0 x + integral of (x - t)+ dW(t) for each feature.
    return math.prod(1 + a * b + integrate.quad(lambda t: (a - t) * (b - t), 0, min(a, b), epsabs=1e-13)[0] for a, b in zip(p, q))


def b_spline(degree, spacing):
    basis = interpolate.BSpline.basis_element(np.arange(degree + 2) - (degree + 1) / 2, extrapolate=False)
    return of_pairs(lambda p, q: float(np.prod(np.nan_to_num(basis((p - q) / spacing)))))


def wendland(q, length):
    """(1 - r)^(floor(D / 2) + q + 1) with the operator f -> integral of s f(s) from r to 1 applied q times, divided by its value at 0.

    GPyTorch 1.15.2 has j + 4 j + 3 for j^2 + 4 j + 3 in its polynomial for q = 2, so that one comes from here.
    """
    def value(a, b):
        f = np.polynomial.Polynomial([1, -1]) ** (len(a) // 2 + q + 1)
        for _ in range(q):
            f = -(np.polynomial.Polynomial([0, 1]) * f).integ(lbnd=1)
        r = np.linalg.norm(a - b) / length
        return float(f(r) / f(0)) if r < 1 else 0.0
    return of_pairs(value)


def gibbs(p, q):
    a, b = 0.3 + 0.2 * np.linalg.norm(p), 0.3 + 0.2 * np.linalg.norm(q)
    return 1.7 * (2 * a * b / (a * a + b * b)) ** (len(p) / 2) * math.exp(-((p - q) ** 2).sum() / (a * a + b * b))


def wave(r):
    return float(np.sinc(r / 1.3 / math.pi))


def subsequences(first, second, length, decay):
    """Lodhi et al. (2002) by listing every subsequence."""
    def feature(text):
        weights = {}
        for places in itertools.combinations(range(len(text)), length):
            word = "".join(text[i] for i in places)
            weights[word] = weights.get(word, 0.0) + decay ** (places[-1] - places[0] + 1)
        return weights

    def product(a, b):
        return sum(value * b.get(word, 0.0) for word, value in a.items())

    a, b = feature(first), feature(second)
    return product(a, b) / math.sqrt(product(a, a) * product(b, b))


def gradient(kind, points, others, length, scale):
    """Values and derivatives for the rows (point, d): d = -1 is the value, d the derivative with respect to feature d."""
    size = points.shape[1]
    if kind == "Matern32":
        base = gk.MaternKernel(nu=1.5)
        base.lengthscale = length

        def value(z):
            return base(z[None, :size], z[None, size:]).to_dense()[0, 0]

        full = np.zeros((len(points) * (size + 1), len(others) * (size + 1)))
        for i, p in enumerate(points):
            for j, q in enumerate(others):
                z = torch.tensor(np.r_[p, q])
                block = np.zeros((size + 1, size + 1))
                block[0, 0] = value(z).item()
                first = torch.autograd.functional.jacobian(value, z).numpy()
                block[1:, 0], block[0, 1:] = first[:size], first[size:]
                # At distance 0 automatic differentiation loses the curvature 3 / length^2 of the kernel.
                block[1:, 1:] = torch.autograd.functional.hessian(value, z).numpy()[:size, size:] if (p != q).any() else 3 / length ** 2 * np.eye(size)
                full[i * (size + 1): (i + 1) * (size + 1), j * (size + 1): (j + 1) * (size + 1)] = block
    else:
        kernel = gk.RBFKernelGrad() if kind == "RBF" else gk.Matern52KernelGrad()
        kernel.lengthscale = length
        full = kernel(torch.tensor(points), torch.tensor(others)).to_dense().detach().numpy()
    return {"kind": kind, "lengthScale": length, "outputScale": scale, "values": (scale * full).tolist()}


def inducing(a, b):
    points, jitter = np.array([[-1.0, 0.0, 0.5], [0.4, 0.3, -0.2], [1.1, -0.9, 0.0], [0.0, 1.2, 1.0]]), 1e-6
    kernel = torch_kernel(gk.RBFKernel(), lengthscale=0.8)
    return kernel(a, points) @ np.linalg.solve(kernel(points, points) + jitter * np.eye(4), kernel(points, b))


def grid_interpolation(a, b):
    """The kernel between the points of a grid, interpolated with GPyTorch's cubic convolution."""
    axis = torch.linspace(-4.0, 4.0, 17)
    kernel = torch_kernel(gk.RBFKernel(), lengthscale=0.8)
    grid = np.array(list(itertools.product(axis.tolist(), repeat=3)))

    def weights(points):
        places, values = Interpolation().interpolate([axis] * 3, torch.tensor(points))
        full = np.zeros((len(points), len(grid)))
        for row in range(len(points)):
            np.add.at(full[row], places[row].numpy(), values[row].numpy())
        return full

    return weights(a) @ kernel(grid, grid) @ weights(b).T


def coregionalization(a, b):
    """The last column of each point is the output: 0 for even rows, 1 for odd ones."""
    first, second = np.arange(len(a)) % 2, np.arange(len(b)) % 2
    parts = ((torch_kernel(gk.RBFKernel(), lengthscale=0.8), [[1.0, 0.5], [0.5, 2.0]]),
             (torch_kernel(gk.MaternKernel(nu=1.5), lengthscale=1.5), [[0.7, -0.2], [-0.2, 0.4]]))
    return sum(np.array(shares)[np.ix_(first, second)] * kernel(a, b) for kernel, shares in parts)


# The kernel, scikit-learn's kernel, and for each of its parameters the place among the parameters of the C# kernel.
PARAMETERS = [
    ("Gaussian", sk.RBF(0.8), [0]),
    *((f"Matern {nu}", sk.Matern(0.8, nu=nu), [0]) for nu in (0.5, 1.5, 2.5)),
    ("RationalQuadratic", sk.RationalQuadratic(length_scale=0.8, alpha=1.5), [1, 0]),
    ("ExpSineSquared", sk.ExpSineSquared(length_scale=0.8, periodicity=1.9), [1, 0]),
    ("Constant", sk.ConstantKernel(2.5), [0]),
    ("Mixed", sk.ConstantKernel(1.4) * sk.RBF(0.8) + sk.WhiteKernel(0.3), [0, 1, 2]),
]


def parameter_gradient(points, name, kernel, places):
    return {"kernel": name, "places": places, "values": kernel(points, eval_gradient=True)[1].tolist()}


def main():
    found = {"gpytorch": gpytorch.__version__, "torch": torch.__version__.split("+")[0], "scikit-learn": sklearn.__version__,
             "scipy": scipy.__version__, "numpy": np.__version__}
    if found != PINNED:
        sys.exit(f"needs {PINNED}, found {found}")
    r = np.random.default_rng(20261223)
    x, z = np.round(r.normal(0, 1, (6, 3)), 4), np.round(r.normal(0, 1.2, (5, 3)), 4)
    z[1] = x[2]  # a pair at distance 0
    counts, others = np.round(np.abs(x), 3), np.round(np.abs(z), 3)
    counts[0, 1] = others[0, 1] = 0.0  # an empty bin in both

    signed = {
        "Gaussian": torch_kernel(gk.RBFKernel(), lengthscale=0.8),
        "ARD": torch_kernel(gk.ScaleKernel(torch_ard([0.5, 1.0, 2.0])), outputscale=1.7),
        "Matern 0.5": torch_kernel(gk.MaternKernel(nu=0.5), lengthscale=0.8),
        "Matern 1.5": torch_kernel(gk.MaternKernel(nu=1.5), lengthscale=0.8),
        "Matern 2.5": torch_kernel(gk.MaternKernel(nu=2.5), lengthscale=0.8),
        "Matern 1.2": sk.Matern(length_scale=0.8, nu=1.2),
        "RationalQuadratic": torch_kernel(gk.RQKernel(), lengthscale=0.8, alpha=1.5),
        "ExpSineSquared": sk.ExpSineSquared(length_scale=0.8, periodicity=1.9),
        "Cosine": pairwise.cosine_similarity,
        "Linear": pairwise.linear_kernel,
        "DotProduct": sk.DotProduct(sigma_0=1.5),
        "Constant": sk.ConstantKernel(2.5),
        "SpectralMixture": spectral_mixture([0.6, 1.1], [0.2, 0.7], [0.1, 0.3]),
        "SpectralMixture features": spectral_mixture([0.6, 1.1], [[0.2, 0.7, 0.4], [0.5, 0.1, 0.3]], [[0.1, 0.3, 0.2], [0.25, 0.15, 0.05]]),
        "SpectralDelta": torch_kernel(gk.SpectralDeltaKernel(num_dims=3, num_deltas=2), Z=[[0.2, 0.7, 0.4], [0.5, 0.1, 0.3]], lengthscale=0.8),
        "LocallyPeriodic": 1.3 ** 2 * sk.ExpSineSquared(length_scale=0.8, periodicity=1.9) * sk.RBF(1.5),
        "Polynomial defaults": pairwise.polynomial_kernel,
        "Sigmoid defaults": pairwise.sigmoid_kernel,
        **{f"PiecewisePolynomial {q}": torch_kernel(gk.PiecewisePolynomialKernel(q=q), lengthscale=4.0) for q in (0, 1, 3)},
        "PiecewisePolynomial 2": wendland(2, 4.0),
        "Wavelet": of_pairs(lambda p, q: float(np.prod(2 / (math.sqrt(3) * math.pi ** 0.25) * (1 - ((p - q) / 1.3) ** 2) * np.exp(-((p - q) / 1.3) ** 2 / 2)))),
        "ArcCosine 0": arc_cosine(0),
        "ArcCosine 1": arc_cosine(1),
        "ArcCosine 2": arc_cosine(2),
        "NeuralNetwork": arc_cosine(1, 1.4, 0.3),
        "DeepNeuralNetwork": deep_arc_cosine(1, 1.4, 0.3, 2),
        "Laplacian": lambda a, b: pairwise.laplacian_kernel(a, b, gamma=1 / 1.3),
        "Exponential": of_distance(lambda d: math.exp(-d / 1.3)),
        "Polynomial": lambda a, b: pairwise.polynomial_kernel(a, b, degree=3, gamma=1.0, coef0=0.7),
        "Sigmoid": lambda a, b: pairwise.sigmoid_kernel(a, b, gamma=0.4, coef0=0.2),
        "ANOVA": of_pairs(lambda p, q: float(np.exp(-1.3 * (p - q) ** 2).sum()) ** 2),
        "Bessel 0": of_distance(lambda d: special.jv(0, d / 0.07)),
        "Bessel 1.5": of_distance(lambda d: special.jv(1.5, d / 0.3) / (d / 0.3) ** 1.5 if d else 1 / (2 ** 1.5 * special.gamma(2.5))),
        "BSpline 3": b_spline(3, 1.3),
        "Cauchy": of_distance(lambda d: 1 / (1 + (d / 1.3) ** 2)),
        # What two discs, or balls, of diameter 2.5 share: the integral over the cap from half the distance on.
        "Circular": of_distance(lambda d: 4 / math.pi * integrate.quad(lambda u: math.sqrt(1 - u * u), d / 2.5, 1, epsabs=1e-13)[0] if d < 2.5 else 0),
        "Spherical": of_distance(lambda d: 1.5 * integrate.quad(lambda u: 1 - u * u, d / 2.5, 1, epsabs=1e-13)[0] if d < 2.5 else 0),
        "GeneralizedTStudent": of_distance(lambda d: 1 / (1 + d ** 3)),
        "Log": of_distance(lambda d: -math.log1p(d ** 3)),
        "Power": of_distance(lambda d: -(d ** 3)),
        "Multiquadric": of_distance(lambda d: math.hypot(d, 1.3)),
        "InverseMultiquadric": of_distance(lambda d: 1 / math.hypot(d, 1.3)),
        "Wave": of_distance(wave),
        "Gibbs": of_pairs(gibbs),
        "InducingPoint": inducing,
        "GridInterpolation": grid_interpolation,
        "LCM": coregionalization,
    }
    positive = {
        "AdditiveChiSquared": pairwise.additive_chi2_kernel,
        "ChiSquare": lambda a, b: pairwise.chi2_kernel(a, b, gamma=0.7),
        "ProbabilityProduct": of_pairs(lambda p, q: float(((p * q) ** 0.8).sum())),
        "HistogramIntersection": of_pairs(lambda p, q: float(np.minimum(p, q).sum())),
        "GeneralizedHistogramIntersection": of_pairs(lambda p, q: float((np.minimum(p, q) ** 0.6).sum())),
        "Hellinger": of_pairs(lambda p, q: float(np.sqrt(p * q).sum())),
        "Spline": of_pairs(spline),
        "Tanimoto": of_pairs(lambda p, q: float(p @ q / (p @ p + q @ q - p @ q))),
    }
    words = ["cat", "cart", "chart", "ab", "banana", "bandana", "xyz"]
    result = {
        "libraries": PINNED,
        "x": x.tolist(), "z": z.tolist(), "counts": counts.tolist(), "others": others.tolist(),
        "signed": {name: np.asarray(kernel(x, z)).tolist() for name, kernel in signed.items()},
        "positive": {name: np.asarray(kernel(counts, others)).tolist() for name, kernel in positive.items()},
        "gradients": [gradient(kind, x[:3, :2], z[:3, :2], length, scale) for kind in ("RBF", "Matern52", "Matern32")
                      for length, scale in ((1.0, 1.0), (0.7, 2.5))],
        "parameterGradients": [parameter_gradient(x, *test) for test in PARAMETERS],
        "subsequences": [{"first": a, "second": b, "length": n, "decay": decay, "value": subsequences(a, b, n, decay)}
                         for a, b in itertools.combinations_with_replacement(words, 2) for n in (1, 2, 3) for decay in (0.5, 0.9)
                         if min(len(a), len(b)) >= n],
    }
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        json.dump(result, f, separators=(",", ":"))
        f.write("\n")


def torch_ard(lengths):
    kernel = gk.RBFKernel(ard_num_dims=len(lengths))
    kernel.lengthscale = torch.tensor([lengths])
    return kernel


if __name__ == "__main__":
    main()
