using System;
using AiDotNet.CausalDiscovery.ContinuousOptimization;
using AiDotNet.LinearAlgebra;
using AiDotNet.Models.Options;
using Xunit;
using System.Threading.Tasks;

namespace AiDotNet.Tests.IntegrationTests.CausalDiscovery;

/// <summary>
/// Integration tests for continuous optimization causal discovery algorithms.
/// Verifies each algorithm finds meaningful causal structure in strongly correlated data.
/// </summary>
public class ContinuousOptimizationCausalDiscoveryTests
{
    private static double Gaussian(Random rng)
        => Math.Sqrt(-2 * Math.Log(1 - rng.NextDouble())) * Math.Cos(2 * Math.PI * rng.NextDouble());

    /// <summary>X0 -&gt; X1 -&gt; X2 with noise. Exactly collinear columns, used here before, determine no graph.</summary>
    private static Matrix<double> CreateSyntheticData()
    {
        var rng = new Random(3);
        var data = new Matrix<double>(200, 3);
        for (int i = 0; i < data.Rows; i++)
        {
            data[i, 0] = Gaussian(rng);
            data[i, 1] = 1.5 * data[i, 0] + Gaussian(rng);
            data[i, 2] = 1.5 * data[i, 1] + Gaussian(rng);
        }

        return data;
    }

    private static readonly string[] FeatureNames = ["X0", "X1", "X2"];

    [Fact(Timeout = 120000)]
    public async Task NOTEARSLinear_FindsCausalStructure()
    {
        var algo = new NOTEARSLinear<double>();
        var graph = algo.DiscoverStructure(CreateSyntheticData(), FeatureNames);
        CausalDiscoveryTestHelper.AssertMeaningfulGraph(graph);
        CausalDiscoveryTestHelper.AssertGraphAPIConsistency(graph);
    }

    [Fact(Timeout = 120000)]
    public async Task NOTEARSNonlinear_FindsCausalStructure()
    {
        var algo = new NOTEARSNonlinear<double>();
        var graph = algo.DiscoverStructure(CreateSyntheticData(), FeatureNames);
        CausalDiscoveryTestHelper.AssertMeaningfulGraph(graph);
        CausalDiscoveryTestHelper.AssertGraphAPIConsistency(graph);
    }

    [Fact(Timeout = 120000)]
    public async Task NOTEARSLowRank_FindsCausalStructure()
    {
        var algo = new NOTEARSLowRank<double>();
        var graph = algo.DiscoverStructure(CreateSyntheticData(), FeatureNames);
        CausalDiscoveryTestHelper.AssertMeaningfulGraph(graph);
        CausalDiscoveryTestHelper.AssertGraphAPIConsistency(graph);
    }

    [Fact(Timeout = 120000)]
    public async Task NOTEARSSobolev_FindsCausalStructure()
    {
        var algo = new NOTEARSSobolev<double>();
        var graph = algo.DiscoverStructure(CreateSyntheticData(), FeatureNames);
        CausalDiscoveryTestHelper.AssertMeaningfulGraph(graph);
        CausalDiscoveryTestHelper.AssertGraphAPIConsistency(graph);
    }

    [Theory(Timeout = 30000)]
    [InlineData(double.NaN)]
    [InlineData(double.PositiveInfinity)]
    [InlineData(double.NegativeInfinity)]
    public async Task DAGMA_RejectsNonFinitePenalties(double penalty)
    {
        await Task.Yield();
        var options = new CausalDiscoveryOptions { SparsityPenalty = penalty };
        Assert.Throws<ArgumentOutOfRangeException>(() => new DAGMALinear<double>(options));
        Assert.Throws<ArgumentOutOfRangeException>(() => new DAGMANonlinear<double>(options));
    }

    [Fact(Timeout = 30000)]
    public async Task DAGMALinear_StopsOnCovarianceOverflow()
    {
        await Task.Yield();
        var data = new Matrix<double>(new double[,] { { 1e200, 1 }, { -1e200, -1 }, { 0, 2 } });
        var algorithm = new DAGMALinear<double>(new CausalDiscoveryOptions { MaxIterations = 1 });
        Assert.Throws<InvalidOperationException>(() => algorithm.DiscoverStructure(data, new[] { "x", "y" }));
    }

    [Fact(Timeout = 30000)]
    public async Task DAGMANonlinear_ExhaustedStageDoesNotReturnAGraph()
    {
        await Task.Yield();
        // No reduction of the learning rate can produce a finite loss for this data.
        var data = new Matrix<double>(new double[,] { { 1e200, 1 }, { -1e200, -1 }, { 0, 2 } });
        var algorithm = new DAGMANonlinear<double>(new CausalDiscoveryOptions { LearningRate = 1e-10, MaxIterations = 1 });
        var error = Assert.Throws<InvalidOperationException>(() => algorithm.DiscoverStructure(data, new[] { "x", "y" }));
        Assert.Contains("stage 1", error.Message);
        Assert.Contains("LearningRate", error.Message);
    }

    [Fact(Timeout = 30000)]
    public async Task DAGMANonlinear_ValidatesTheLastUpdateOfASingleStepStage()
    {
        await Task.Yield();
        var algorithm = new DAGMANonlinear<double>(new CausalDiscoveryOptions
        {
            LearningRate = 1, MaxIterations = 1, Seed = 7
        });
        algorithm.DiscoverStructure(CreateSyntheticData(), FeatureNames);
        var info = algorithm.GetLastRunInfo();
        // The first large step leaves the domain. Four accepted stages require at least one retry.
        Assert.True(info.Iterations > 4);
        Assert.InRange(info.FinalH, 0.0, double.MaxValue);
    }

    /// <summary>In single precision a graph without cycles can give a slightly negative h, which is no failure.</summary>
    [Fact(Timeout = 120000)]
    public async Task DAGMANonlinear_InSinglePrecision_FindsTheGraphOfDoublePrecision()
    {
        await Task.Yield();
        var data = CreateSyntheticData();
        var single = new Matrix<float>(data.Rows, data.Columns);
        for (int i = 0; i < data.Rows; i++)
            for (int j = 0; j < data.Columns; j++) single[i, j] = (float)data[i, j];
        var options = new CausalDiscoveryOptions { LearningRate = 0.005, MaxIterations = 1000 };
        var expected = new DAGMANonlinear<double>(options).DiscoverStructure(data).AdjacencyMatrix;
        var found = new DAGMANonlinear<float>(options).DiscoverStructure(single).AdjacencyMatrix;
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++) Assert.Equal(expected[i, j] != 0, found[i, j] != 0);
    }

    [Fact(Timeout = 120000)]
    public async Task DAGMALinear_FindsCausalStructure()
    {
        var algo = new DAGMALinear<double>();
        var graph = algo.DiscoverStructure(CreateSyntheticData(), FeatureNames);
        CausalDiscoveryTestHelper.AssertMeaningfulGraph(graph);
        CausalDiscoveryTestHelper.AssertGraphAPIConsistency(graph);
    }

    [Fact(Timeout = 120000)]
    public async Task DAGMANonlinear_FindsCausalStructure()
    {
        var algo = new DAGMANonlinear<double>(new CausalDiscoveryOptions { MaxIterations = 3000 });
        var graph = algo.DiscoverStructure(CreateSyntheticData(), FeatureNames);
        CausalDiscoveryTestHelper.AssertMeaningfulGraph(graph);
        CausalDiscoveryTestHelper.AssertGraphAPIConsistency(graph);
    }

    [Fact(Timeout = 120000)]
    public async Task GOLEM_FindsCausalStructure()
    {
        var algo = new GOLEMAlgorithm<double>();
        var graph = algo.DiscoverStructure(CreateSyntheticData(), FeatureNames);
        CausalDiscoveryTestHelper.AssertMeaningfulGraph(graph);
        CausalDiscoveryTestHelper.AssertGraphAPIConsistency(graph);
    }

    [Fact(Timeout = 120000)]
    public async Task MCSL_FindsCausalStructure()
    {
        var algo = new MCSLAlgorithm<double>();
        var graph = algo.DiscoverStructure(CreateSyntheticData(), FeatureNames);
        CausalDiscoveryTestHelper.AssertMeaningfulGraph(graph);
        CausalDiscoveryTestHelper.AssertGraphAPIConsistency(graph);
    }

    [Fact(Timeout = 120000)]
    public async Task NoCurl_FindsCausalStructure()
    {
        var algo = new NoCurlAlgorithm<double>();
        var graph = algo.DiscoverStructure(CreateSyntheticData(), FeatureNames);
        CausalDiscoveryTestHelper.AssertMeaningfulGraph(graph);
        CausalDiscoveryTestHelper.AssertGraphAPIConsistency(graph);
    }

    [Fact(Timeout = 120000)]
    public async Task CORL_FindsCausalStructure()
    {
        var algo = new CORLAlgorithm<double>();
        var graph = algo.DiscoverStructure(CreateSyntheticData(), FeatureNames);
        CausalDiscoveryTestHelper.AssertMeaningfulGraph(graph);
        CausalDiscoveryTestHelper.AssertGraphAPIConsistency(graph);
    }
}
