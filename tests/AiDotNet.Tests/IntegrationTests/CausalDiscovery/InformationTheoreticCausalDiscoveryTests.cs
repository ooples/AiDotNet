using AiDotNet.CausalDiscovery.InformationTheoretic;
using AiDotNet.LinearAlgebra;
using Xunit;
using System.Threading.Tasks;

namespace AiDotNet.Tests.IntegrationTests.CausalDiscovery;

/// <summary>
/// Integration tests for information-theoretic causal discovery algorithms.
/// Verifies each algorithm finds meaningful causal structure in strongly correlated data.
/// </summary>
public class InformationTheoreticCausalDiscoveryTests
{
    /// <summary>
    /// Coupled stochastic autoregressive system with lagged causal drive
    /// X0 → X1 → X2 — the canonical validation setup for information-flow
    /// estimators (Schreiber 2000 §IV; Sun et al. 2015 §5 use coupled
    /// stochastic processes). The previous fixture was a noiseless straight
    /// line (X0 = 0.1·i with exact linear functions of it), on which transfer
    /// entropy and causation entropy are EXACTLY ZERO by definition: a ramp is
    /// perfectly self-predictable (Y[t] = 2Y[t-1] − Y[t-2]) and its transitions
    /// are constant, so there is no uncertainty for a source to reduce. The
    /// paper-faithful algorithms correctly found no edges there, failing the
    /// ≥1-edge assertion. Seeded noise + lagged coupling gives genuine directed
    /// information flow while keeping the test deterministic.
    /// </summary>
    private static Matrix<double> CreateSyntheticData()
    {
        int n = 200;
        var rng = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(42);
        var data = new double[n, 3];

        double x0 = 0.0, x1 = 0.0, x2 = 0.0;
        for (int i = 0; i < n; i++)
        {
            double e0 = rng.NextDouble() - 0.5;
            double e1 = 0.2 * (rng.NextDouble() - 0.5);
            double e2 = 0.2 * (rng.NextDouble() - 0.5);

            double x0New = 0.6 * x0 + e0;
            double x1New = 0.5 * x1 + 0.8 * x0 + e1; // X0 --(lag 1)--> X1
            double x2New = 0.5 * x2 + 0.7 * x1 + e2; // X1 --(lag 1)--> X2

            x0 = x0New; x1 = x1New; x2 = x2New;
            data[i, 0] = x0;
            data[i, 1] = x1;
            data[i, 2] = x2;
        }

        return new Matrix<double>(data);
    }

    private static readonly string[] FeatureNames = ["X0", "X1", "X2"];

    [Fact(Timeout = 120000)]
    public async Task TransferEntropy_FindsCausalStructure()
    {
        var algo = new TransferEntropyAlgorithm<double>();
        var graph = algo.DiscoverStructure(CreateSyntheticData(), FeatureNames);
        CausalDiscoveryTestHelper.AssertMeaningfulGraph(graph);
        CausalDiscoveryTestHelper.AssertGraphAPIConsistency(graph);
    }

    [Fact(Timeout = 120000)]
    public async Task KraskovMI_FindsCausalStructure()
    {
        var algo = new KraskovMIAlgorithm<double>();
        var graph = algo.DiscoverStructure(CreateSyntheticData(), FeatureNames);
        CausalDiscoveryTestHelper.AssertMeaningfulGraph(graph);
        CausalDiscoveryTestHelper.AssertGraphAPIConsistency(graph);
    }

    [Fact(Timeout = 120000)]
    public async Task OCSE_FindsCausalStructure()
    {
        var algo = new OCSEAlgorithm<double>();
        var graph = algo.DiscoverStructure(CreateSyntheticData(), FeatureNames);
        CausalDiscoveryTestHelper.AssertMeaningfulGraph(graph);
        CausalDiscoveryTestHelper.AssertGraphAPIConsistency(graph);
    }

    /// <summary>
    /// A ring in which every variable is driven by its predecessor's last value. Directed loops are valid causal networks
    /// for causation entropy (Sun et al. 2015, Section 3.3.2), and only the four edges of the ring are there to find.
    /// </summary>
    [Theory(Timeout = 120000)]
    [InlineData(1)]
    [InlineData(2)]
    [InlineData(3)]
    public async Task OCSE_RecoversDirectedLoop(int seed)
    {
        await Task.Yield();
        const int d = 4;
        var rng = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(seed);
        var data = new Matrix<double>(1000, d);
        var state = new double[d];
        for (int t = 0; t < data.Rows; t++)
        {
            var next = new double[d];
            for (int j = 0; j < d; j++)
            {
                next[j] = 0.7 * state[(j + d - 1) % d] + Gaussian(rng);
                data[t, j] = next[j];
            }

            state = next;
        }

        var graph = new OCSEAlgorithm<double>().DiscoverStructure(data);

        for (int i = 0; i < d; i++)
            for (int j = 0; j < d; j++)
                Assert.Equal(j == (i + 1) % d, graph.AdjacencyMatrix[i, j] != 0);
    }

    /// <summary>
    /// Two independent, strongly autocorrelated series: a target's own past is what predicts it (Eq. 2.17), so conditioning
    /// on it leaves nothing for the other series to explain.
    /// </summary>
    [Theory(Timeout = 120000)]
    [InlineData(1)]
    [InlineData(2)]
    [InlineData(3)]
    public async Task OCSE_DoesNotAttributeAutocorrelationToAnotherSeries(int seed)
    {
        await Task.Yield();
        var rng = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(seed);
        var data = new Matrix<double>(500, 2);
        double a = 0, b = 0;
        for (int t = 0; t < data.Rows; t++)
        {
            data[t, 0] = a = 0.95 * a + Gaussian(rng);
            data[t, 1] = b = 0.95 * b + Gaussian(rng);
        }

        var graph = new OCSEAlgorithm<double>().DiscoverStructure(data);

        Assert.Equal(0, graph.EdgeCount);
    }

    private static double Gaussian(System.Random rng)
        => System.Math.Sqrt(-2 * System.Math.Log(1 - rng.NextDouble())) * System.Math.Cos(2 * System.Math.PI * rng.NextDouble());
}
