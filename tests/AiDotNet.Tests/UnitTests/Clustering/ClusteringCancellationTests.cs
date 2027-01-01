using System;
using System.Diagnostics;
using System.Threading;
using AiDotNet.Clustering.AutoK;
using AiDotNet.Clustering.Base;
using AiDotNet.Clustering.Density;
using AiDotNet.Clustering.Ensemble;
using AiDotNet.Clustering.Hierarchical;
using AiDotNet.Clustering.Neural;
using AiDotNet.Clustering.Options;
using AiDotNet.Clustering.Partitioning;
using AiDotNet.Clustering.Probabilistic;
using AiDotNet.Clustering.Spectral;
using AiDotNet.Clustering.Subspace;
using AiDotNet.Helpers;
using AiDotNet.SurvivalAnalysis;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Clustering;

/// <summary>
/// Verifies that clustering algorithms honor cooperative <see cref="BuildCancellation"/> promptly.
/// </summary>
public class ClusteringCancellationTests
{
    private static Matrix<double> SampleData(int rows = 24)
    {
        var data = new Matrix<double>(rows, 2);
        for (int i = 0; i < rows; i++)
        {
            double clusterOffset = (i % 3) * 10.0;
            data[i, 0] = clusterOffset + (i % 5) * 0.2;
            data[i, 1] = clusterOffset + ((i / 3) % 5) * 0.2;
        }

        return data;
    }

    private static void AssertCancelsPromptly(ClusteringBase<double> model)
    {
        var x = SampleData();
        var y = new Vector<double>(x.Rows);
        using var cts = new CancellationTokenSource();
        cts.Cancel();

        var sw = Stopwatch.StartNew();
        using (BuildCancellation.Enter(cts.Token))
        {
            Assert.Throws<OperationCanceledException>(() => model.Train(x, y));
        }

        sw.Stop();
        Assert.True(sw.Elapsed < TimeSpan.FromSeconds(2),
            $"{model.GetType().Name} took {sw.Elapsed.TotalMilliseconds:F0} ms to cancel (expected < 2000 ms).");
    }

    [Fact]
    public void AffinityPropagation_HonorsBuildCancellationPromptly()
        => AssertCancelsPromptly(new AffinityPropagation<double>(new AffinityPropagationOptions<double> { MaxIterations = 200 }));

    [Fact]
    public void OPTICS_HonorsBuildCancellationPromptly()
        => AssertCancelsPromptly(new OPTICS<double>(new OPTICSOptions<double> { MinSamples = 3 }));

    [Fact]
    public void HDBSCAN_HonorsBuildCancellationPromptly()
        => AssertCancelsPromptly(new HDBSCAN<double>(new HDBSCANOptions<double> { MinClusterSize = 3 }));

    [Fact]
    public void DBSCAN_HonorsBuildCancellationPromptly()
        => AssertCancelsPromptly(new DBSCAN<double>(new DBSCANOptions<double> { Epsilon = 1.5, MinPoints = 3 }));

    [Fact]
    public void CLARANS_HonorsBuildCancellationPromptly()
        => AssertCancelsPromptly(new CLARANS<double>(new CLARANSOptions<double> { NumClusters = 3, NumLocal = 2, MaxNeighbor = 20, Seed = 42 }));

    [Fact]
    public void KMedoids_HonorsBuildCancellationPromptly()
        => AssertCancelsPromptly(new KMedoids<double>(new KMedoidsOptions<double> { NumClusters = 3, MaxIterations = 50, Seed = 42 }));

    [Fact]
    public void FuzzyCMeans_HonorsBuildCancellationPromptly()
        => AssertCancelsPromptly(new FuzzyCMeans<double>(new FuzzyCMeansOptions<double> { NumClusters = 3, MaxIterations = 50, Seed = 42 }));

    [Fact]
    public void GaussianMixtureModel_HonorsBuildCancellationPromptly()
        => AssertCancelsPromptly(new GaussianMixtureModel<double>(new GMMOptions<double> { NumComponents = 3, MaxIterations = 50, Seed = 42 }));

    [Fact]
    public void BisectingKMeans_HonorsBuildCancellationPromptly()
        => AssertCancelsPromptly(new BisectingKMeans<double>(new BisectingKMeansOptions<double> { NumClusters = 3, MaxIterations = 50, Seed = 42 }));

    [Fact]
    public void XMeans_HonorsBuildCancellationPromptly()
        => AssertCancelsPromptly(new XMeans<double>(new XMeansOptions<double> { MinClusters = 1, MaxClusters = 5, MaxIterations = 50, Seed = 42 }));

    [Fact]
    public void GMeans_HonorsBuildCancellationPromptly()
        => AssertCancelsPromptly(new GMeans<double>(new GMeansOptions<double> { MinClusters = 1, MaxClusters = 5, MaxIterations = 50, Seed = 42 }));

    [Fact]
    public void SelfOrganizingMap_HonorsBuildCancellationPromptly()
        => AssertCancelsPromptly(new SelfOrganizingMap<double>(new SOMOptions<double> { GridWidth = 3, GridHeight = 3, MaxIterations = 200, Seed = 42 }));

    [Fact]
    public void MeanShift_HonorsBuildCancellationPromptly()
        => AssertCancelsPromptly(new MeanShift<double>(new MeanShiftOptions<double> { Bandwidth = 2.0, MaxIterations = 100 }));

    [Fact]
    public void KMeans_HonorsBuildCancellationPromptly()
        => AssertCancelsPromptly(new KMeans<double>(new KMeansOptions<double> { NumClusters = 3, MaxIterations = 50, Seed = 42 }));

    [Fact]
    public void AgglomerativeClustering_HonorsBuildCancellationPromptly()
        => AssertCancelsPromptly(new AgglomerativeClustering<double>(new HierarchicalOptions<double> { NumClusters = 3 }));

    [Fact]
    public void BIRCH_HonorsBuildCancellationPromptly()
        => AssertCancelsPromptly(new BIRCH<double>(new BIRCHOptions<double> { NumClusters = 3, Threshold = 0.5 }));

    [Fact]
    public void ConsensusClustering_HonorsBuildCancellationPromptly()
        => AssertCancelsPromptly(new ConsensusClustering<double>(new ConsensusClusteringOptions<double> { NumClusters = 3, NumBaseClusterings = 5, Seed = 42 }));

    [Fact]
    public void SpectralClustering_HonorsBuildCancellationPromptly()
        => AssertCancelsPromptly(new SpectralClustering<double>(new SpectralOptions<double> { NumClusters = 3, Seed = 42 }));

    [Fact]
    public void SUBCLU_HonorsBuildCancellationPromptly()
        => AssertCancelsPromptly(new SUBCLU<double>(new SUBCLUOptions<double> { Epsilon = 1.0, MinPoints = 3 }));

    [Fact]
    public void Denclue_HonorsBuildCancellationPromptly()
        => AssertCancelsPromptly(new Denclue<double>(new DenclueOptions<double> { Bandwidth = 1.0, MinDensity = 0.001, MaxIterations = 50 }));

    [Fact]
    public void Denclue_ReloadPreservesIsTrainedAndGetDensity()
    {
        var x = SampleData(18);
        var y = new Vector<double>(x.Rows);
        var model = new Denclue<double>(new DenclueOptions<double> { Bandwidth = 1.0, MinDensity = 0.0001 });
        model.Train(x, y);
        Assert.True(model.IsTrained);

        var expectedLabels = model.Predict(x);
        var probe = x.GetRow(0);
        double expectedDensity = model.GetDensity(probe);

        byte[] payload = model.Serialize();
        var reloaded = new Denclue<double>(new DenclueOptions<double> { Bandwidth = 1.0, MinDensity = 0.0001 });
        reloaded.Deserialize(payload);

        Assert.True(reloaded.IsTrained);
        var actualLabels = reloaded.Predict(x);
        for (int i = 0; i < x.Rows; i++)
        {
            Assert.Equal(expectedLabels[i], actualLabels[i]);
        }

        Assert.Equal(expectedDensity, reloaded.GetDensity(probe), 10);
    }

    [Fact]
    public void Denclue_AllNoiseReloadPreservesEmptyAttractorsAndZeroDensity()
    {
        var x = SampleData(12);
        var y = new Vector<double>(x.Rows);
        var options = new DenclueOptions<double> { Bandwidth = 1.0, MinDensity = 1e9 };
        var model = new Denclue<double>(options);
        model.Train(x, y);
        Assert.True(model.IsTrained);
        Assert.NotNull(model.Attractors);
        Assert.Empty(model.Attractors);

        var probe = x.GetRow(0);
        Assert.Equal(0.0, model.GetDensity(probe), 10);

        byte[] payload = model.Serialize();
        var reloaded = new Denclue<double>(new DenclueOptions<double> { Bandwidth = 1.0, MinDensity = 1e9 });
        reloaded.Deserialize(payload);

        Assert.True(reloaded.IsTrained);
        Assert.NotNull(reloaded.Attractors);
        Assert.Empty(reloaded.Attractors);
        Assert.Equal(0.0, reloaded.GetDensity(probe), 10);
    }

    [Fact]
    public void ReloadPreservesTrainingRowLabels_ForAgglomerativeConsensusAndSpectral()
    {
        var x = SampleData(18);
        var y = new Vector<double>(x.Rows);

        ClusteringBase<double>[] models =
        {
            new AgglomerativeClustering<double>(new HierarchicalOptions<double> { NumClusters = 3 }),
            new ConsensusClustering<double>(new ConsensusClusteringOptions<double> { NumClusters = 3, NumBaseClusterings = 5, Seed = 42 }),
            new SpectralClustering<double>(new SpectralOptions<double> { NumClusters = 3, Seed = 42 }),
        };

        ClusteringBase<double>[] fresh =
        {
            new AgglomerativeClustering<double>(new HierarchicalOptions<double> { NumClusters = 3 }),
            new ConsensusClustering<double>(new ConsensusClusteringOptions<double> { NumClusters = 3, NumBaseClusterings = 5, Seed = 42 }),
            new SpectralClustering<double>(new SpectralOptions<double> { NumClusters = 3, Seed = 42 }),
        };

        for (int m = 0; m < models.Length; m++)
        {
            models[m].Train(x, y);
            Assert.True(models[m].IsTrained);
            var expected = models[m].Predict(x);

            fresh[m].Deserialize(models[m].Serialize());
            Assert.True(fresh[m].IsTrained);
            var actual = fresh[m].Predict(x);
            for (int i = 0; i < x.Rows; i++)
            {
                Assert.Equal(expected[i], actual[i]);
            }
        }
    }

    [Fact]
    public void KaplanMeierAndNelsonAalen_ReloadPreservesIsTrainedAndPredictions()
    {
        var x = new Matrix<double>(new double[,] { { 1.0 }, { 2.0 }, { 3.0 }, { 4.0 }, { 5.0 }, { 6.0 } });
        var times = new Vector<double>(new[] { 2.0, 4.0, 6.0, 8.0, 10.0, 12.0 });
        var events = new Vector<int>(new[] { 1, 0, 1, 1, 0, 1 });
        var queryTimes = new Vector<double>(new[] { 1.0, 5.0, 9.0 });

        var km = new KaplanMeierEstimator<double>();
        km.FitSurvival(x, times, events);
        Assert.True(km.IsTrained);
        var kmExpected = km.PredictSurvivalProbability(x, queryTimes);

        var kmReloaded = new KaplanMeierEstimator<double>();
        kmReloaded.Deserialize(km.Serialize());
        Assert.True(kmReloaded.IsTrained);
        var kmActual = kmReloaded.PredictSurvivalProbability(x, queryTimes);
        for (int r = 0; r < x.Rows; r++)
            for (int c = 0; c < queryTimes.Length; c++)
                Assert.Equal(kmExpected[r, c], kmActual[r, c], 10);

        var unfittedNa = new NelsonAalenEstimator<double>();
        Assert.Throws<InvalidOperationException>(() => unfittedNa.PredictHazardRatio(x));

        var na = new NelsonAalenEstimator<double>();
        na.FitSurvival(x, times, events);
        Assert.True(na.IsTrained);
        var naExpected = na.PredictSurvivalProbability(x, queryTimes);

        var naReloaded = new NelsonAalenEstimator<double>();
        naReloaded.Deserialize(na.Serialize());
        Assert.True(naReloaded.IsTrained);
        var naActual = naReloaded.PredictSurvivalProbability(x, queryTimes);
        for (int r = 0; r < x.Rows; r++)
            for (int c = 0; c < queryTimes.Length; c++)
                Assert.Equal(naExpected[r, c], naActual[r, c], 10);
    }
}
