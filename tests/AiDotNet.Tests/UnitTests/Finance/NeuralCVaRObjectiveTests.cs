using AiDotNet.Enums;
using AiDotNet.Finance.Risk;
using AiDotNet.NeuralNetworks;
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
/// <para>The tolerance allows for 300 optimizer steps from a random initialization; a mean regressor misses by about 2.
/// The features carry no information about the loss, so past about 60 steps the network starts fitting individual
/// rows: the VaR head raises its quantile on the few tail rows, which shrinks their Rockafellar-Uryasev target, and
/// without the held-out best-iterate selection the mean ES fell to 1.25-1.45 by step 300.</para>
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

        // The default architecture, seeded: unseeded, the initialisation came from the shared generator, so the fit
        // (and this test's verdict) depended on which tests had run before it. The default ValidationFraction of 0
        // trains on every row, as the paper does; this fixture needs the held-out best-iterate selection (see the
        // remarks above).
        var model = new NeuralCVaR<double>(
            new NeuralNetworkArchitecture<double>(
                inputType: InputType.OneDimensional, taskType: NeuralNetworkTaskType.Regression,
                inputSize: Features, outputSize: 1) { RandomSeed = 2978 },
            new AiDotNet.Models.Options.NeuralCVaROptions<double> { NumFeatures = Features, ValidationFraction = 0.2 });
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

        // The VaR comes from the jointly trained quantile head, conditioned on the last 10 portfolio returns. One row's
        // conditional VaR carries that row's noise, so the head is checked by its mean over the rows, like the ES head.
        var weights = new Tensor<double>(new[] { 1.0 }, new[] { 1 });
        double meanVaR = 0.0, meanRowShortfall = 0.0;
        for (int i = 0; i < Rows; i++)
        {
            var rowHistory = new Tensor<double>(new[] { Features, 1 });
            for (int t = 0; t < Features; t++) rowHistory[t, 0] = x[i * Features + t];
            double rowVaR = model.CalculateVaR(rowHistory, weights);
            double rowShortfall = model.CalculateCVaR(rowHistory, weights);
            meanVaR += rowVaR;
            meanRowShortfall += rowShortfall;
        }

        meanVaR /= Rows;
        meanRowShortfall /= Rows;
        Assert.True(Math.Abs(meanVaR - sampleVaR) < 0.5, $"mean VaR head {meanVaR:F3} against sample q95 {sampleVaR:F3}");
        Assert.True(meanRowShortfall > meanVaR, $"mean ES {meanRowShortfall:F3} should exceed mean VaR {meanVaR:F3}");

        // CalculateRisk keeps the sign of the ES head: it is the same number Predict returns for that row.
        var row = new Tensor<double>(new[] { 1, Features });
        for (int j = 0; j < Features; j++) row[0, j] = x[j];
        Assert.Equal(model.Predict(row)[0, 0], model.CalculateRisk(row), 12);
    }
}
