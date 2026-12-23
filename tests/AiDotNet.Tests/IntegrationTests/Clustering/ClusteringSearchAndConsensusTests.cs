using System;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.Clustering.AutoML;
using AiDotNet.Clustering.Ensemble;
using AiDotNet.Clustering.Evaluation;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using static AiDotNet.Tests.IntegrationTests.Clustering.ClassicalUnsupervisedReference;
using static AiDotNet.Tests.IntegrationTests.Clustering.ClusteringEvaluationReferenceTests;

namespace AiDotNet.Tests.IntegrationTests.Clustering;

/// <summary>What the search over algorithms and the consensus of many clusterings must do whatever the data.</summary>
public class ClusteringSearchAndConsensusTests
{
    [Fact(Timeout = 120000)]
    public async Task AutoML_ReportsFailures_AndKeepsItsLimit()
    {
        await Task.Yield();
        var data = Groups();
        var automl = new ClusteringAutoML<double>(new() { KRange = new[] { 2, 3, 1000 }, RandomSeed = 3 }) { MaxTrials = 20 };
        var fitted = automl.Fit(data);
        Assert.Equal(20, fitted.TotalTrials);
        Assert.Contains(fitted.Warnings, warning => warning.StartsWith("KMeans (K=1000): ", StringComparison.Ordinal));
        Assert.Equal(3, fitted.BestResult?.Evaluation.NumClusters);
    }

    [Fact(Timeout = 120000)]
    public async Task AutoML_DoesNotPreferAClusteringThatIsMostlyNoise()
    {
        await Task.Yield();
        // Three groups, and two pairs of equal rows: a small radius finds only the pairs, which then score perfectly.
        var groups = Groups();
        var data = new Matrix<double>(groups.Rows + 20, 2);
        for (int i = 0; i < data.Rows; i++)
        {
            data[i, 0] = i < groups.Rows ? groups[i, 0] : i % 2 * 40;
            data[i, 1] = i < groups.Rows ? groups[i, 1] : 40;
        }

        var result = new ClusteringAutoML<double>(new() { TryGaussianMixture = false, TryFuzzyCMeans = false, RandomSeed = 3 }).Fit(data);
        var best = result.BestResult ?? throw new InvalidOperationException("no result");
        Assert.True(Labels(best.Labels).Count(label => label < 0) < data.Rows / 4, best.AlgorithmName);
    }

    [Fact(Timeout = 120000)]
    public async Task Consensus_FindsTheGroups_AndRepeatsWithItsSeed()
    {
        await Task.Yield();
        var data = Groups();
        foreach (var method in new[] { ConsensusMethod.CoAssociation, ConsensusMethod.EvidenceAccumulation })
        {
            foreach (var final in new[] { FinalClusteringAlgorithm.Hierarchical, FinalClusteringAlgorithm.Spectral })
            {
                var model = new ConsensusClustering<double>(new() { Method = method, FinalAlgorithm = final, NumBaseClusterings = 100 });
                model.Train(data);
                Assert.Equal(3, model.NumClusters);
                Assert.Equal(1, new AdjustedRandIndex<double>().Compute(Truth(data.Rows), model.Labels ?? new Vector<double>(0)), 12);
                var again = new ConsensusClustering<double>(new()
                {
                    Method = method, FinalAlgorithm = final, NumBaseClusterings = 100, Seed = model.UsedSeed
                });
                again.Train(data);
                Assert.Equal(model.CoAssociationMatrix?.ToArray(), again.CoAssociationMatrix?.ToArray());
            }
        }

        Assert.Throws<ArgumentException>(() => new ConsensusClustering<double>(new() { NumBaseClusterings = 0 }).Train(data));
        Assert.Throws<ArgumentException>(() => new ConsensusClustering<double>(new() { NumClusters = 1000 }).Train(data));
    }

    private static Vector<double> Truth(int rows) => new(Enumerable.Range(0, rows).Select(i => (double)(i % 3)).ToArray());
}
