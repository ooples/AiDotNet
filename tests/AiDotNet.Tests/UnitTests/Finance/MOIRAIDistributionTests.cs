using System;
using System.Linq;
using AiDotNet.Enums;
using AiDotNet.Finance.Forecasting.Foundation;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Finance;

/// <summary>Moirai 2.0 trains quantile levels with the pinball loss; Moirai 1 trains a mixture by its likelihood.</summary>
[Collection("NonParallelIntegration")]
public class MOIRAIDistributionTests
{
    private const int Context = 16;
    private const int Horizon = 2;
    private static readonly double[] Levels = { 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9 };

    private static MOIRAI<double> Model(bool decoderOnly)
        => new(
            new NeuralNetworkArchitecture<double>(
                InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: Context, outputSize: Horizon) { RandomSeed = 5 },
            new MOIRAIOptions<double>
            {
                ContextLength = Context, ForecastHorizon = Horizon, HiddenDimension = 8, NumLayers = 1, NumHeads = 2,
                IntermediateSize = 8, PatchSize = 4, PatchSizes = new[] { 4 }, MaskRatio = 0, DropoutRate = 0, Seed = 3,
                UseDecoderOnly = decoderOnly,
            },
            new AdamOptimizer<double, Tensor<double>, Tensor<double>>(
                null, new AdamOptimizerOptions<double, Tensor<double>, Tensor<double>> { InitialLearningRate = 0.005 }));

    /// <summary>Uniform noise on [-1, 1] in the context and in the target.</summary>
    private static (Tensor<double> Input, Tensor<double> Target) Batch(Random random, int rows)
    {
        var input = new Tensor<double>(new[] { rows, Context, 1 });
        var target = new Tensor<double>(new[] { rows, Horizon, 1 });
        for (int r = 0; r < rows; r++)
        {
            for (int t = 0; t < Context; t++) input[r, t, 0] = 2 * random.NextDouble() - 1;
            for (int t = 0; t < Horizon; t++) target[r, t, 0] = 2 * random.NextDouble() - 1;
        }

        return (input, target);
    }

    [Fact]
    public void QuantileLoss_IsThePinballLossOfTheNormalizedTarget()
    {
        var model = Model(decoderOnly: true);
        var (input, target) = Batch(new Random(4), 3);
        var quantiles = model.Forecast(input, Levels);
        double expected = 0;
        for (int r = 0; r < 3; r++)
        {
            var context = Enumerable.Range(0, Context).Select(t => input[r, t, 0]).ToArray();
            double mean = context.Average();
            double scale = Math.Sqrt(context.Average(v => (v - mean) * (v - mean)));
            for (int t = 0; t < Horizon; t++)
                for (int q = 0; q < Levels.Length; q++)
                {
                    double error = (target[r, t, 0] - quantiles[r, t, q]) / scale;
                    expected += Math.Max(Levels[q] * error, (Levels[q] - 1) * error) / quantiles.Length;
                }
        }

        model.Train(input, target);
        // The normalization's variance floor accounts for the last digits.
        Assert.Equal(expected, model.GetFinancialMetrics()["LastLoss"], 4);
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void Forecasts_HaveOneRowPerSeries_AndRepeat(bool decoderOnly)
    {
        var model = Model(decoderOnly);
        var (input, _) = Batch(new Random(4), 2);
        Assert.Equal(new[] { 2, Horizon, 1 }, model.Predict(input).Shape.ToArray());
        var first = model.Forecast(input, new[] { 0.1, 0.5, 0.9 });
        Assert.Equal(new[] { 2, Horizon, 3 }, first.Shape.ToArray());
        Assert.Equal(first.ToArray(), model.Forecast(input, new[] { 0.1, 0.5, 0.9 }).ToArray());
        if (decoderOnly) return;
        for (int r = 0; r < 2; r++)
            for (int t = 0; t < Horizon; t++)
                Assert.True(first[r, t, 0] < first[r, t, 1] && first[r, t, 1] < first[r, t, 2]);
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void Training_ReachesTheTrueCoverage(bool decoderOnly)
    {
        var model = Model(decoderOnly);
        var random = new Random(17);
        for (int step = 0; step < 600; step++)
        {
            var (input, target) = Batch(random, 32);
            model.Train(input, target);
        }

        var (heldOutInput, heldOutTarget) = Batch(random, 500);
        var quantiles = model.Forecast(heldOutInput, new[] { 0.1, 0.5, 0.9 });
        double Covered(int level)
        {
            int below = 0;
            for (int r = 0; r < 500; r++)
                for (int t = 0; t < Horizon; t++)
                    if (heldOutTarget[r, t, 0] <= quantiles[r, t, level]) below++;
            return below / (500.0 * Horizon);
        }

        Assert.InRange(Covered(0), 0.03, 0.2);
        Assert.InRange(Covered(1), 0.4, 0.6);
        Assert.InRange(Covered(2), 0.8, 0.97);
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void SaveLoadAndClone_KeepTheQuantiles(bool decoderOnly)
    {
        var model = Model(decoderOnly);
        var (input, target) = Batch(new Random(2), 2);
        model.Train(input, target);
        var expected = model.Forecast(input, Levels).ToArray();
        var loaded = Model(decoderOnly);
        loaded.Deserialize(model.Serialize());
        Assert.Equal(expected, loaded.Forecast(input, Levels).ToArray());
        Assert.Equal(expected, Assert.IsType<MOIRAI<double>>(model.Clone()).Forecast(input, Levels).ToArray());
    }
}
