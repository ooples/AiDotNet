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

/// <summary>QuantileLevels builds and trains the published TinyTimeMixers quantile head.</summary>
[Collection("NonParallelIntegration")]
public class TinyTimeMixersQuantileTests
{
    private const int Context = 16;
    private const int Horizon = 4;

    private static TinyTimeMixers<double> Model(params double[]? levels)
        => new(
            new NeuralNetworkArchitecture<double>(
                InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: Context, outputSize: Horizon) { RandomSeed = 5 },
            new TinyTimeMixersOptions<double>
            {
                ContextLength = Context, ForecastHorizon = Horizon, PatchLength = 4, HiddenDimension = 8, NumMixerLayers = 1,
                ExpansionFactor = 2, DropoutRate = 0, Seed = 3, QuantileLevels = levels,
            },
            new AdamOptimizer<double, Tensor<double>, Tensor<double>>(
                null, new AdamOptimizerOptions<double, Tensor<double>, Tensor<double>> { InitialLearningRate = 0.005 }));

    /// <summary>Uniform noise on [-1, 1] in the context and in the target.</summary>
    private static (Tensor<double> Input, Tensor<double> Target) Batch(Random random, int rows)
    {
        var input = new Tensor<double>(new[] { rows, Context, 1 });
        var target = new Tensor<double>(new[] { rows, Horizon });
        for (int r = 0; r < rows; r++)
        {
            for (int t = 0; t < Context; t++) input[r, t, 0] = 2 * random.NextDouble() - 1;
            for (int t = 0; t < Horizon; t++) target[r, t] = 2 * random.NextDouble() - 1;
        }

        return (input, target);
    }

    [Fact]
    public void Levels_AddTheHead_AndNoLevelsLeaveThePointForecaster()
    {
        // Convolution 3 + 1, hidden 8 + 8, outputs 8 x 3 + 3.
        Assert.Equal(Model(null).ParameterCount + 4 + 16 + 27, Model(0.1, 0.5, 0.9).ParameterCount);
        var (input, _) = Batch(new Random(4), 2);
        Assert.Contains("does not support quantile forecasting",
            Assert.Throws<NotSupportedException>(() => Model(null).Forecast(input, new[] { 0.5 })).Message);
    }

    [Theory]
    [InlineData(new[] { 0.1, 0.9 })]
    [InlineData(new[] { 0.5, 0.8, 0.9 })]
    [InlineData(new[] { 0.5, 0.5, 0.5 })]
    [InlineData(new[] { 0.0, 0.5, 1.0 })]
    public void Levels_WithoutAMedianInTheMiddle_AreRejected(double[] levels)
        => Assert.Throws<ArgumentException>(() => Model(levels));

    [Fact]
    public void Quantiles_AreOrdered_AndThePointForecastIsTheMedian()
    {
        var model = Model(0.9, 0.25, 0.5, 0.1, 0.75);
        var (input, _) = Batch(new Random(4), 2);
        var quantiles = model.Forecast(input, new[] { 0.1, 0.25, 0.5, 0.75, 0.9 });
        var median = model.Predict(input);
        Assert.Equal(new[] { 2, Horizon, 5 }, quantiles.Shape.ToArray());
        for (int r = 0; r < 2; r++)
            for (int t = 0; t < Horizon; t++)
            {
                for (int q = 1; q < 5; q++) Assert.True(quantiles[r, t, q] > quantiles[r, t, q - 1]);
                Assert.Equal(median[r, t], quantiles[r, t, 2], 12);
            }

        Assert.Throws<ArgumentException>(() => model.Forecast(input, new[] { 0.3 }));
    }

    [Fact]
    public void Training_UsesThePinballLoss_AndReachesTheTrueCoverage()
    {
        var levels = new[] { 0.1, 0.5, 0.9 };
        var model = Model(levels);
        var random = new Random(17);
        var (first, firstTarget) = Batch(random, 3);
        var before = model.Forecast(first, levels);
        double expected = 0;
        for (int r = 0; r < 3; r++)
            for (int t = 0; t < Horizon; t++)
                for (int q = 0; q < 3; q++)
                {
                    double error = firstTarget[r, t] - before[r, t, q];
                    expected += Math.Max(levels[q] * error, (levels[q] - 1) * error) / before.Length;
                }

        model.Train(first, firstTarget);
        Assert.Equal(expected, model.GetFinancialMetrics()["LastLoss"], 8);

        for (int step = 0; step < 600; step++)
        {
            var (input, target) = Batch(random, 32);
            model.Train(input, target);
        }

        var (heldOutInput, heldOutTarget) = Batch(random, 400);
        var quantiles = model.Forecast(heldOutInput, levels);
        double Covered(int level)
        {
            int below = 0;
            for (int r = 0; r < 400; r++)
                for (int t = 0; t < Horizon; t++)
                    if (heldOutTarget[r, t] <= quantiles[r, t, level]) below++;
            return below / (400.0 * Horizon);
        }

        Assert.InRange(Covered(0), 0.03, 0.2);
        Assert.InRange(Covered(1), 0.4, 0.6);
        Assert.InRange(Covered(2), 0.8, 0.97);
    }

    [Fact]
    public void SaveLoadAndClone_KeepTheQuantiles()
    {
        var levels = new[] { 0.1, 0.5, 0.9 };
        var model = Model(levels);
        var (input, target) = Batch(new Random(2), 2);
        model.Train(input, target);
        var expected = model.Forecast(input, levels).ToArray();
        var loaded = Model(levels);
        loaded.Deserialize(model.Serialize());
        Assert.Equal(expected, loaded.Forecast(input, levels).ToArray());
        Assert.Equal(expected, Assert.IsType<TinyTimeMixers<double>>(model.Clone()).Forecast(input, levels).ToArray());
    }
}
