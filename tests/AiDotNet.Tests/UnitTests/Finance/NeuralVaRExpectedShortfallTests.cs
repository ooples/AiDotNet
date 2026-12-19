using AiDotNet.Enums;
using AiDotNet.Finance.Risk;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Finance;

/// <summary>
/// NeuralVaR estimates the expected shortfall with a jointly trained shortfall head instead of throwing.
/// </summary>
/// <remarks>
/// With features independent of an N(0, 1) loss the conditional expected shortfall at 95% is the analytic
/// φ(Φ⁻¹(0.95)) / 0.05 = 2.0627. Before the fix <c>CalculateCVaR</c> threw <see cref="NotSupportedException"/>
/// (and before that returned 0). The tolerance matches NeuralCVaR's: 300 optimizer steps from a random start.
/// </remarks>
public class NeuralVaRExpectedShortfallTests
{
    private const int Rows = 512;
    private const int Features = 10;
    private const double AnalyticShortfall95 = 2.0627128075074257; // φ(1.6448536)/0.05

    private static double Gaussian(Random random)
    {
        double u1 = 1.0 - random.NextDouble();
        double u2 = random.NextDouble();
        return Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Cos(2.0 * Math.PI * u2);
    }

    // Every assertion is checked over several seeds, each seeding both the data and the network. Unseeded, the initial
    // weights came from the thread's shared generator, so the result depended on which tests ran first (it passed
    // alone and missed by about 4x inside the Finance suite).
    [Theory(Timeout = 180000)]
    [InlineData(1)]
    [InlineData(2)]
    [InlineData(3)]
    [InlineData(4)]
    [InlineData(5)]
    public async Task ShortfallHeadTracksTheAnalyticGaussianExpectedShortfall(int seed)
    {
        await Task.Yield();
        var random = new Random(seed);
        var x = new double[Rows * Features];
        var y = new double[Rows];
        for (int i = 0; i < x.Length; i++) x[i] = Gaussian(random);
        for (int i = 0; i < y.Length; i++) y[i] = Gaussian(random);

        // The features carry no information about the loss, so the held-out best-iterate selection is turned on: it
        // keeps the network from fitting individual tail rows of this 512-row sample (the default 0 trains on every
        // row, as the paper does).
        var model = new NeuralVaR<double>(new NeuralNetworkArchitecture<double>(
            InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: Features, outputSize: 1),
            new AiDotNet.Models.Options.NeuralVaROptions<double> { NumFeatures = Features, Seed = seed, ValidationFraction = 0.2 });
        var input = new Tensor<double>(x, new[] { Rows, Features });
        var target = new Tensor<double>(y, new[] { Rows, 1 });
        for (int step = 0; step < 300; step++) model.Train(input, target);

        // Predict stays the VaR head: one value per row.
        Assert.Equal(Rows, model.Predict(input).Length);

        var history = new Tensor<double>(new[] { Features, 1 });
        for (int t = 0; t < Features; t++) history[t, 0] = x[t];
        var weights = new Tensor<double>(new[] { 1.0 }, new[] { 1 });
        double valueAtRisk = model.CalculateVaR(history, weights);
        double shortfall = model.CalculateCVaR(history, weights);

        Assert.True(Math.Abs(shortfall - AnalyticShortfall95) < 0.4,
            $"ES head {shortfall:F3} against the analytic N(0,1) ES95 {AnalyticShortfall95:F4}");
        Assert.True(shortfall > valueAtRisk, $"ES {shortfall:F3} should exceed VaR {valueAtRisk:F3}");
    }
}
