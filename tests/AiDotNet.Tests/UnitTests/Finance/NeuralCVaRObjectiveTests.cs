using AiDotNet.Finance.Risk;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Finance;

/// <summary>
/// NeuralCVaR learns the conditional expected shortfall, not the conditional mean.
/// </summary>
/// <remarks>
/// <para>With features independent of an N(0, 1) loss, the conditional ES at 95% is the unconditional one,
/// φ(1.645)/0.05 ≈ 2.063 (sample value here about 2.0). Trained with mean squared error on the loss, the model's
/// mean prediction was −0.033, the sample mean; its VaR was 0.8 × that.</para>
/// <para>The tolerance allows for 300 optimizer steps from a random initialization (the NeuralVaR quantile head
/// reaches about 1.59 of 1.69 in the same budget); a mean regressor misses by about 2.</para>
/// </remarks>
public class NeuralCVaRObjectiveTests
{
    private const int Rows = 512;
    private const int Features = 10;

    private static double Gaussian(Random random)
    {
        double u1 = 1.0 - random.NextDouble();
        double u2 = random.NextDouble();
        return Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Cos(2.0 * Math.PI * u2);
    }

    [Fact(Timeout = 120000)]
    public async Task TrainedHeadsTrackSampleVaRAndExpectedShortfall()
    {
        await Task.Yield();
        var random = new Random(2978);
        var x = new double[Rows * Features];
        var y = new double[Rows];
        for (int i = 0; i < x.Length; i++) x[i] = Gaussian(random);
        for (int i = 0; i < y.Length; i++) y[i] = Gaussian(random);

        var sorted = (double[])y.Clone();
        Array.Sort(sorted);
        int rank = (int)Math.Ceiling(0.95 * Rows);
        double sampleVaR = sorted[rank - 1];
        double tail = 0.0;
        for (int i = 0; i < Rows; i++) tail += Math.Max(sorted[i] - sampleVaR, 0.0);
        double sampleCVaR = sampleVaR + (tail / (Rows * 0.05));

        var model = new NeuralCVaR<double>();
        var input = new Tensor<double>(x, new[] { Rows, Features });
        var target = new Tensor<double>(y, new[] { Rows, 1 });
        for (int step = 0; step < 300; step++) model.Train(input, target);

        var prediction = model.Predict(input);
        Assert.Equal(Rows, prediction.Length);
        double meanShortfall = 0.0;
        for (int i = 0; i < Rows; i++) meanShortfall += prediction[i, 0];
        meanShortfall /= Rows;
        Assert.True(Math.Abs(meanShortfall - sampleCVaR) < 0.4,
            $"mean ES prediction {meanShortfall:F3} against sample CVaR95 {sampleCVaR:F3}");

        // The VaR comes from the jointly trained quantile head, conditioned on the last 10 portfolio returns.
        var history = new Tensor<double>(new[] { Features, 1 });
        for (int t = 0; t < Features; t++) history[t, 0] = x[t];
        var weights = new Tensor<double>(new[] { 1.0 }, new[] { 1 });
        double valueAtRisk = model.CalculateVaR(history, weights);
        double shortfall = model.CalculateCVaR(history, weights);
        Assert.True(Math.Abs(valueAtRisk - sampleVaR) < 0.5, $"VaR head {valueAtRisk:F3} against sample q95 {sampleVaR:F3}");
        Assert.True(shortfall > valueAtRisk, $"ES {shortfall:F3} should exceed VaR {valueAtRisk:F3}");

        // CalculateRisk keeps the sign of the ES head: it is the same number Predict returns for that row.
        var row = new Tensor<double>(new[] { 1, Features });
        for (int j = 0; j < Features; j++) row[0, j] = x[j];
        Assert.Equal(model.Predict(row)[0, 0], model.CalculateRisk(row), 12);
    }
}
