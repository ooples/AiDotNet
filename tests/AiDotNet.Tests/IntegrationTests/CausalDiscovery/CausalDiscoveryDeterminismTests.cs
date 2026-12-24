#nullable disable
using AiDotNet.CausalDiscovery.ContinuousOptimization;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.CausalDiscovery;

/// <summary>
/// Verifies that the continuous-optimization causal-discovery algorithms are reproducible.
/// </summary>
/// <remarks>
/// These algorithms previously fell back to an unseeded secure RNG when no seed was configured,
/// which made two runs on identical data return different graphs. Beyond making results
/// irreproducible for users, it made their generated model-family tests flaky, so those suites
/// could not be used to detect regressions.
/// </remarks>
public class CausalDiscoveryDeterminismTests
{
    /// <summary>
    /// Builds a small dataset with a clear chain structure x0 → x1 → x2.
    /// </summary>
    private static Matrix<double> BuildChainData(int rows = 60)
    {
        var data = new Matrix<double>(rows, 3);
        for (int i = 0; i < rows; i++)
        {
            // Deterministic pseudo-noise so the data itself is not a source of variation.
            double n0 = Math.Sin(i * 1.7);
            double n1 = Math.Sin(i * 2.3) * 0.3;
            double n2 = Math.Sin(i * 3.1) * 0.3;

            double x0 = n0;
            double x1 = 0.8 * x0 + n1;
            double x2 = 0.8 * x1 + n2;

            data[i, 0] = x0;
            data[i, 1] = x1;
            data[i, 2] = x2;
        }

        return data;
    }

    private static void AssertIdentical(Matrix<double> first, Matrix<double> second, string algorithm)
    {
        Assert.Equal(first.Rows, second.Rows);
        Assert.Equal(first.Columns, second.Columns);

        for (int i = 0; i < first.Rows; i++)
        {
            for (int j = 0; j < first.Columns; j++)
            {
                Assert.True(
                    Math.Abs(first[i, j] - second[i, j]) < 1e-12,
                    $"{algorithm}: entry [{i},{j}] differs between runs ({first[i, j]} vs {second[i, j]}). " +
                    "The algorithm is not reproducible with default options.");
            }
        }
    }

    [Fact]
    public void NOTEARSLowRank_FloatRecoversTheChainFromNearlyCollinearObservations()
    {
        // X0 -> X1 -> X2 and X0 -> X3. Compare against the same samples at double precision
        // so that neither differing observations nor a changed rank can explain a different graph.
        var rng = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(42);
        var data = new Matrix<float>(200, 4);
        var widened = new Matrix<double>(data.Rows, data.Columns);
        for (int i = 0; i < data.Rows; i++)
        {
            double root = 2 * rng.NextDouble() - 1;
            double first = 0.8 * root + (0.2 * rng.NextDouble() - 0.1);
            data[i, 0] = (float)root;
            data[i, 1] = (float)first;
            data[i, 2] = (float)(0.6 * first + (0.2 * rng.NextDouble() - 0.1));
            data[i, 3] = (float)(-0.7 * root + (0.2 * rng.NextDouble() - 0.1));
            for (int j = 0; j < data.Columns; j++) widened[i, j] = data[i, j];
        }

        var options = new CausalDiscoveryOptions { MaxRank = 2 };
        var expected = new NOTEARSLowRank<double>(options).DiscoverStructure(widened).AdjacencyMatrix;
        var actual = new NOTEARSLowRank<float>(options).DiscoverStructure(data).AdjacencyMatrix;
        Assert.Equal(0f, actual[0, 2]);
        Assert.Equal(0f, actual[2, 0]);
        Assert.True(actual[0, 1] > 0 && actual[1, 2] > 0 && actual[0, 3] < 0);
        for (int i = 0; i < data.Columns; i++)
            for (int j = 0; j < data.Columns; j++)
                Assert.Equal((float)expected[i, j], actual[i, j]);
    }

    /// <summary>
    /// Two runs with default options must produce identical graphs.
    /// </summary>
    [Fact]
    public void NOTEARSLowRank_WithDefaultOptions_IsReproducible()
    {
        var data = BuildChainData();

        var first = new NOTEARSLowRank<double>().DiscoverStructure(data).AdjacencyMatrix;
        var second = new NOTEARSLowRank<double>().DiscoverStructure(data).AdjacencyMatrix;

        AssertIdentical(first, second, nameof(NOTEARSLowRank<double>));
    }

    /// <summary>
    /// An explicitly supplied seed must still be honoured, and must still be reproducible.
    /// </summary>
    [Fact]
    public void NOTEARSLowRank_WithExplicitSeed_IsReproducible()
    {
        var data = BuildChainData();
        var options = new CausalDiscoveryOptions { Seed = 1234 };

        var first = new NOTEARSLowRank<double>(options).DiscoverStructure(data).AdjacencyMatrix;
        var second = new NOTEARSLowRank<double>(options).DiscoverStructure(data).AdjacencyMatrix;

        AssertIdentical(first, second, nameof(NOTEARSLowRank<double>));
    }

    /// <summary>
    /// Each explicit seed must reproduce its own randomized initialization exactly. Different seeds
    /// may still converge to the same optimum, so cross-seed inequality is not a valid requirement.
    /// </summary>
    [Fact]
    public async Task NOTEARSLowRank_EachExplicitSeed_IsReproducible()
    {
        await Task.Yield();
        var data = BuildChainData();

        var seedOne = new CausalDiscoveryOptions { Seed = 1, MaxRank = 8, InitScale = 0.01 };
        var seedTwo = new CausalDiscoveryOptions { Seed = 2, MaxRank = 8, InitScale = 0.01 };

        var seedOneFirst = new NOTEARSLowRank<double>(seedOne).DiscoverStructure(data).AdjacencyMatrix;
        var seedOneSecond = new NOTEARSLowRank<double>(seedOne).DiscoverStructure(data).AdjacencyMatrix;
        var seedTwoFirst = new NOTEARSLowRank<double>(seedTwo).DiscoverStructure(data).AdjacencyMatrix;
        var seedTwoSecond = new NOTEARSLowRank<double>(seedTwo).DiscoverStructure(data).AdjacencyMatrix;

        AssertIdentical(seedOneFirst, seedOneSecond, "NOTEARSLowRank seed 1");
        AssertIdentical(seedTwoFirst, seedTwoSecond, "NOTEARSLowRank seed 2");
    }

    [Fact]
    public void NOTEARSSobolev_WithDefaultOptions_IsReproducible()
    {
        var data = BuildChainData();

        var first = new NOTEARSSobolev<double>().DiscoverStructure(data).AdjacencyMatrix;
        var second = new NOTEARSSobolev<double>().DiscoverStructure(data).AdjacencyMatrix;

        AssertIdentical(first, second, nameof(NOTEARSSobolev<double>));
    }
}
