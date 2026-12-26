"""Reference values for the BGe score and the particle repulsion of DiBS (Lorch et al. 2021) from the authors' code.

git clone https://github.com/larslorch/dibs
pip install jax igraph numpy scikit-learn tqdm matplotlib imageio
python causal_dibs.py <clone> <commit> tests/AiDotNet.Tests/IntegrationTests/CausalDiscovery/ReferenceData/causal_dibs_reference.json
"""
import sys
sys.path.insert(0, sys.argv[1])
import json
import jax
import jax.numpy as jnp
import numpy as np
jax.config.update("jax_enable_x64", True)
from dibs.inference import MarginalDiBS
from dibs.models import BGe, ErdosReniDAGDistribution

r = np.random.default_rng(7)
d, n = 4, 30
x = r.normal(size=(n, 1)) @ np.array([[1., -.8, .5, 0]]) + r.normal(size=(n, d)) + np.array([.3, 0, -1, 2])
x = np.round(x, 6)
# DiBSAlgorithm scores standardized columns, so that the units of the data do not matter.
standardized = jnp.array((x - x.mean(0)) / x.std(0))
bge = BGe(n_vars=d)
prior = ErdosReniDAGDistribution(d)
graphs = np.triu((r.uniform(size=(12, d, d)) < .5).astype(int), 1)
for g in graphs:
    order = r.permutation(d)
    g[:] = g[order][:, order]
graphs[0] = 0
scores = [float(bge.log_marginal_likelihood(g=jnp.array(g), x=standardized, interv_targets=jnp.zeros((n, d), dtype=bool))) for g in graphs]

dibs = MarginalDiBS(x=standardized, graph_model=prior, likelihood_model=bge)
particles = np.round(r.normal(size=(3, d, d, 2)) * .5, 6)
kernel = dibs._f_kernel_mat(jnp.array(particles), jnp.array(particles))
# Without a gradient of the density only the repulsion is left; the authors return the descent direction, averaged.
repulsion = -len(particles) * np.array(dibs._parallel_update_z(jnp.array(particles), kernel, jnp.array(particles), jnp.zeros_like(particles)))
flat = lambda a: np.asarray(a).ravel().tolist()
json.dump(dict(source="larslorch/dibs " + sys.argv[2], variables=d, samples=n, data=flat(x), graphs=[flat(g) for g in graphs],
               logMarginalLikelihood=scores, bandwidth=float(dibs.kernel.h), scale=float(dibs.kernel.scale),
               particles=flat(particles), kernel=flat(kernel), repulsion=flat(repulsion)), open(sys.argv[3], "w"))
