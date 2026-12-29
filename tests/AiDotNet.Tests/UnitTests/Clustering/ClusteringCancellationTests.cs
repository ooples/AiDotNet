using System;
using System.Diagnostics;
using System.Threading;
using AiDotNet.Clustering.AutoK;
using AiDotNet.Clustering.Base;
using AiDotNet.Clustering.Density;
using AiDotNet.Clustering.Hierarchical;
using AiDotNet.Clustering.Neural;
using AiDotNet.Clustering.Options;
using AiDotNet.Clustering.Partitioning;
using AiDotNet.Clustering.Probabilistic;
using AiDotNet.Helpers;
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
}
