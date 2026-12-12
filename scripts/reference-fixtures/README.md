# Reference fixtures

Pinned Python generators that write the reference answers the model-family tests compare against
(issue #2809). The tests read only the committed JSON; nothing is downloaded or run at test time.

## Clustering

`clustering.py` writes
`tests/AiDotNet.Tests/ModelFamilyTests/Clustering/ReferenceData/clustering_reference.json`: for each
clustering model, the reference library's labels on the standardized Seeds data, plus the library
versions used. For a randomized algorithm the labels are the seed-0 run's (the anchor), and `perSeed`
holds one value per reference seed 1-50: the rows that seed's run differs from the anchor by. The test
fits AiDotNet with seeds 0-9 and requires its median mismatch to lie within the 5th-95th percentile of
`perSeed` (`ModelFamilyTests/Base/Reference/SeedDistribution.cs`, shared by every family; each case's
`statistic` field states the rule).

Regenerate:

```sh
python -m venv .venv-ref
.venv-ref/Scripts/pip install scikit-learn==1.10.0 scipy==1.18.1 numpy==2.5.5 river==0.27.0
.venv-ref/Scripts/pip install --no-deps pyclustering==0.10.1.2 kmedoids==0.5.5 scikit-fuzzy==0.5.0 \
    MiniSom==2.3.6 active-semi-supervised-clustering==0.0.1
.venv-ref/Scripts/python -I scripts/reference-fixtures/clustering.py
```

The script exits if any installed version differs from its `PINNED` table. Notes:

- The `--no-deps` packages pin old dependency ranges that would downgrade numpy and scikit-learn.
- `active-semi-supervised-clustering` imports `metric_learn`, which does not work with scikit-learn
  1.10; the script stubs that module (only the unused metric-learning classes need it), so do not
  install `metric-learn`.
- pyclustering still reads `numpy.warnings`; the script restores that alias.

Each case's reference string must equal the `Reference` property of its `{Model}Tests` class;
`ClusteringModelTestBase.Labels_MatchReferenceLibrary` checks this.
