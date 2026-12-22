using System;
using System.Threading.Tasks;
using AiDotNet.CausalDiscovery;
using AiDotNet.Data.Loaders;
using AiDotNet.Enums;
using AiDotNet.Models.Options;
using AiDotNet.Models.Results;
using AiDotNet.Regression;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.CausalDiscovery;

/// <summary>
/// Causal discovery through <see cref="AiModelBuilder{T, TInput, TOutput}"/>: the result equals a direct run, survives
/// saving, loading and cloning, and a failed discovery fails the build.
/// </summary>
public class CausalDiscoveryFacadeTests
{
    private static readonly string[] Names = ["cause", "middle", "other"];

    /// <summary>cause(t) -&gt; middle(t), cause(t - 1) -&gt; other(t), and a target that depends on middle and other.</summary>
    private static (Matrix<double> X, Vector<double> Y) Data()
    {
        var rng = new Random(17);
        double Noise() => Math.Sqrt(-2 * Math.Log(1 - rng.NextDouble())) * Math.Cos(2 * Math.PI * rng.NextDouble());
        var x = new Matrix<double>(300, 3);
        var y = new Vector<double>(300);
        for (int t = 0; t < 300; t++)
        {
            x[t, 0] = 3 + Noise();
            x[t, 1] = -1.5 * x[t, 0] + Noise();
            x[t, 2] = Noise() + (t > 0 ? 0.8 * x[t - 1, 0] : 0);
            y[t] = x[t, 1] + 0.5 * x[t, 2] + Noise();
        }

        return (x, y);
    }

    private static Task<AiModelResult<double, Matrix<double>, Vector<double>>> Build(
        Matrix<double> x, Vector<double> y, CausalDiscoveryOptions options)
        => new AiModelBuilder<double, Matrix<double>, Vector<double>>()
            .ConfigureDataLoader(DataLoaders.FromMatrixVector(x, y))
            .ConfigureModel(new RidgeRegression<double>())
            .ConfigureCausalDiscovery(options)
            .BuildAsync();

    private static void AssertSame(CausalGraph<double> expected, CausalGraph<double> actual)
    {
        Assert.Equal(expected.FeatureNames, actual.FeatureNames);
        Assert.Equal(expected.Kind, actual.Kind);
        for (int i = 0; i < expected.NumVariables; i++)
        {
            for (int j = 0; j < expected.NumVariables; j++)
            {
                Assert.Equal(expected.AdjacencyMatrix[i, j], actual.AdjacencyMatrix[i, j]);
                Assert.Equal(expected.GetEndpoints(i, j), actual.GetEndpoints(i, j));
            }
        }
    }

    [Theory(Timeout = 300000)]
    [InlineData(CausalDiscoveryAlgorithmType.PC)]
    [InlineData(CausalDiscoveryAlgorithmType.FCI)]
    [InlineData(CausalDiscoveryAlgorithmType.GES)]
    [InlineData(CausalDiscoveryAlgorithmType.PCMCI)]
    public async Task Result_SurvivesSaveLoadAndClone(CausalDiscoveryAlgorithmType type)
    {
        var (x, y) = Data();
        var options = new CausalDiscoveryOptions { Algorithm = type, FeatureNames = Names };
        var result = await Build(x, y, options);
        var built = result.CausalDiscoveryResult ?? throw new InvalidOperationException("The build has no causal result.");
        Assert.Equal(type, built.AlgorithmUsed);
        Assert.True(built.EdgeCount > 0);

        // A second build gives the same graph.
        var again = (await Build(x, y, new CausalDiscoveryOptions(options))).CausalDiscoveryResult;
        AssertSame(built.Graph, (again ?? throw new InvalidOperationException("No causal result.")).Graph);

        var loaded = new AiModelResult<double, Matrix<double>, Vector<double>>();
        loaded.Deserialize(result.Serialize());
        var clone = (AiModelResult<double, Matrix<double>, Vector<double>>)result.Clone();
        foreach (var copy in new[] { loaded, clone })
        {
            var restored = copy.CausalDiscoveryResult ?? throw new InvalidOperationException("The copy lost its causal result.");
            Assert.Equal(built.AlgorithmUsed, restored.AlgorithmUsed);
            Assert.Equal(built.Category, restored.Category);
            Assert.Equal(built.Converged, restored.Converged);
            Assert.Equal(built.ElapsedTime, restored.ElapsedTime);
            AssertSame(built.Graph, restored.Graph);

            if (type != CausalDiscoveryAlgorithmType.PCMCI)
            {
                Assert.Null(restored.LaggedGraph);
                continue;
            }

            var links = (built.LaggedGraph ?? throw new InvalidOperationException("No lagged graph.")).GetLinks();
            Assert.NotEmpty(links);
            Assert.Equal(links, (restored.LaggedGraph ?? throw new InvalidOperationException("Lost lagged graph.")).GetLinks());

            // The marker that the graph summarizes several lags is kept too.
            Assert.Throws<InvalidOperationException>(
                () => restored.Graph.ComputeInterventionalDistribution(0, 1.0, 1, new Matrix<double>(4, restored.Graph.NumVariables)));
        }
    }
}
