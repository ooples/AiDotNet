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

    private static Matrix<double> IdenticalCenteredColumns() =>
        new(new double[,] { { -1, -1 }, { 0, 0 }, { 1, 1 } });

    [Theory(Timeout = 30000)]
    [InlineData(1.0, 0.0, "_W2")]
    [InlineData(0.0, 1.0, "_b2")]
    public async Task DAGMANonlinear_RejectsOverflowingSecondMoment(double weight, double bias, string parameter)
    {
        await Task.Yield();
        // L2 is applied to Adam's gradient only. Its square can overflow while the loss and parameters stay finite.
        var algorithm = new DAGMANonlinear<double>(new CausalDiscoveryOptions
        {
            HiddenUnits = 1, MaxIterations = 1, WeightDecay = 1e200,
        })
        {
            InitialOutputLayer = [weight, weight, bias, bias],
        };
        var error = Assert.Throws<InvalidOperationException>(() => algorithm.DiscoverStructure(IdenticalCenteredColumns()));
        Assert.Contains("Adam", error.Message);
        Assert.Contains("stage 1", error.Message);
        Assert.Contains(parameter, error.Message);
    }

    [Fact(Timeout = 30000)]
    public async Task DAGMANonlinear_RetriesNegativeDeterminantEvenWhenLogMagnitudeLooksValid()
    {
        await Task.Yield();
        static (int Iterations, double FinalH, double FinalLoss) Run(double rate)
        {
            var algorithm = new DAGMANonlinear<double>(new CausalDiscoveryOptions
            {
                LearningRate = rate, HiddenUnits = 1, MaxIterations = 1,
            })
            {
                InitialOutputLayer = [1, 1, 0, 0],
            };
            algorithm.DiscoverStructure(IdenticalCenteredColumns());
            return algorithm.GetLastRunInfo();
        }

        // A is approximately 0.64 everywhere after the first 0.8 step. det(I - A) is -0.28,
        // so -log|det| is positive despite the invalid step. Retry from the same start at 0.4.
        var direct = Run(0.4);
        var retried = Run(0.8);
        Assert.Equal(4, direct.Iterations);
        Assert.Equal(direct.Iterations + 1, retried.Iterations);
        Assert.Equal(direct.FinalH, retried.FinalH, 12);
        Assert.Equal(direct.FinalLoss, retried.FinalLoss, 12);
    }

    [Fact(Timeout = 30000)]
    public async Task DAGMANonlinear_AcceptsPositiveDeterminantAfterPivoting()
    {
        await Task.Yield();
        // Only the first output's input weights move. The first column of I - A is about [0.36, -0.64].
        // Pivoting swaps the rows, so the sign of U alone would reject this positive determinant.
        var algorithm = new DAGMANonlinear<double>(new CausalDiscoveryOptions
        {
            LearningRate = 0.8, HiddenUnits = 1, MaxIterations = 1,
        })
        {
            InitialOutputLayer = [1, 0, 0, 0],
        };
        algorithm.DiscoverStructure(IdenticalCenteredColumns());
        Assert.Equal(4, algorithm.GetLastRunInfo().Iterations);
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

    [Fact]
    public void CORL_UniformRescalingPreservesFloatEdges()
    {
        static bool[] Discover(double scale)
        {
            var rng = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(42);
            var data = new Matrix<float>(200, 4);
            for (int i = 0; i < data.Rows; i++)
            {
                double a = 2 * rng.NextDouble() - 1;
                double b = 0.8 * a + 0.2 * rng.NextDouble() - 0.1;
                double c = 0.6 * b + 0.2 * rng.NextDouble() - 0.1;
                double d = -0.7 * a + 0.2 * rng.NextDouble() - 0.1;
                data[i, 0] = (float)(a * scale);
                data[i, 1] = (float)(b * scale);
                data[i, 2] = (float)(c * scale);
                data[i, 3] = (float)(d * scale);
            }

            var algo = new CORLAlgorithm<float>(new AiDotNet.Models.Options.CausalDiscoveryOptions { Seed = 42 });
            var weights = algo.DiscoverStructure(data).AdjacencyMatrix;
            var edges = new bool[16];
            for (int i = 0; i < 4; i++)
                for (int j = 0; j < 4; j++)
                    edges[4 * i + j] = weights[i, j] != 0;
            return edges;
        }

        bool[] expected = Discover(1);
        Assert.Contains(true, expected);
        foreach (double scale in new[] { 0.1, 10.0, 1000.0 })
            Assert.Equal(expected, Discover(scale));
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
