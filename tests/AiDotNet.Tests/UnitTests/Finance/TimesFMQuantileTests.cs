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

/// <summary>TimesFM 2.5's quantile head: built, trained with the pinball loss, ordered, saved, and limited to its levels.</summary>
[Collection("NonParallelIntegration")]
public class TimesFMQuantileTests
{
    private const int Context = 16;
    private static readonly double[] Levels = { 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9 };

    private static TimesFM<double> Model(int horizon = 4, int numQuantiles = 9, int headWidth = 16, int patch = 4,
        double? learningRate = null)
        => new(
            new NeuralNetworkArchitecture<double>(
                InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: Context, outputSize: horizon) { RandomSeed = 5 },
            new TimesFMOptions<double>
            {
                ContextLength = Context, ForecastHorizon = horizon, PatchLength = patch, OutputPatchLength = 4,
                HiddenDimension = 8, NumLayers = 1, NumHeads = 2, DropoutRate = 0, Seed = 3,
                NumQuantiles = numQuantiles, QuantileHeadDimension = headWidth,
            },
            learningRate is { } rate
                ? new AdamOptimizer<double, Tensor<double>, Tensor<double>>(
                    null, new AdamOptimizerOptions<double, Tensor<double>, Tensor<double>> { InitialLearningRate = rate })
                : null);

    /// <summary>Uniform noise on [-1, 1] in the context and in the target, so the true quantile at q is 2q - 1.</summary>
    private static (Tensor<double> Input, Tensor<double> Target) Batch(Random random, int rows, int horizon)
    {
        var input = new Tensor<double>(new[] { rows, Context, 1 });
        var target = new Tensor<double>(new[] { rows, horizon });
        for (int r = 0; r < rows; r++)
        {
            for (int t = 0; t < Context; t++) input[r, t, 0] = 2 * random.NextDouble() - 1;
            for (int t = 0; t < horizon; t++) target[r, t] = 2 * random.NextDouble() - 1;
        }

        return (input, target);
    }

    private static double Pinball(Tensor<double> quantiles, Tensor<double> target)
    {
        double total = 0;
        for (int r = 0; r < target.Shape[0]; r++)
            for (int t = 0; t < target.Shape[1]; t++)
                for (int q = 0; q < Levels.Length; q++)
                {
                    double error = target[r, t] - quantiles[r, t, q];
                    total += Math.Max(Levels[q] * error, (Levels[q] - 1) * error);
                }

        return total / quantiles.Length;
    }

    private static double Covered(Tensor<double> quantiles, Tensor<double> target, int level)
    {
        int below = 0;
        for (int r = 0; r < target.Shape[0]; r++)
            for (int t = 0; t < target.Shape[1]; t++)
                if (target[r, t] <= quantiles[r, t, level]) below++;
        return below / (double)target.Length;
    }

    [Fact]
    public void Options_SetTheSizeOfTheHead()
    {
        // Hidden 8, output patch 4, head over 8 patches = 32 steps. The projection has a bias, the head has none.
        long Added(int quantiles, int width)
            => (8 + 1) * 4 * quantiles + 8 * width + width * 32 * quantiles + 8 * 32 * quantiles;
        long none = Model(numQuantiles: 0).ParameterCount;
        Assert.Equal(none + Added(9, 16), Model().ParameterCount);
        Assert.Equal(none + Added(3, 16), Model(numQuantiles: 3).ParameterCount);
        Assert.Equal(none + Added(9, 32), Model(headWidth: 32).ParameterCount);
    }

    [Theory]
    [InlineData(4)]
    [InlineData(12)] // continued over three output patches
    [InlineData(40)] // beyond the continuous head's 32 steps
    public void Quantiles_AreOrdered_AndSelectedByLevel(int horizon)
    {
        // Sixteen context patches, so that the longest horizon is allowed.
        var model = Model(horizon, patch: 1);
        var (input, _) = Batch(new Random(1), 3, horizon);
        var all = model.Forecast(input, Levels);
        Assert.Equal(new[] { 3, horizon, 9 }, all.Shape.ToArray());
        var two = model.Forecast(input, new[] { 0.9, 0.2 });
        for (int r = 0; r < 3; r++)
            for (int t = 0; t < horizon; t++)
            {
                for (int q = 1; q < 9; q++) Assert.True(all[r, t, q] >= all[r, t, q - 1], $"row {r}, step {t}, level {q}");
                Assert.Equal(all[r, t, 8], two[r, t, 0], 12);
                Assert.Equal(all[r, t, 1], two[r, t, 1], 12);
            }
    }

    [Fact]
    public void Requests_TheModelCannotAnswer_AreRejected()
    {
        var (input, _) = Batch(new Random(1), 1, 4);
        Assert.Contains("0.25", Assert.Throws<ArgumentException>(() => Model().Forecast(input, new[] { 0.25 })).Message);
        Assert.Throws<ArgumentOutOfRangeException>(() => Model().Forecast(input, new[] { 1.0 }));
        Assert.Contains("does not support quantile forecasting",
            Assert.Throws<NotSupportedException>(() => Model(numQuantiles: 0).Forecast(input, new[] { 0.5 })).Message);
        Assert.Throws<ArgumentException>(() => Model(numQuantiles: -1));
    }

    [Fact]
    public void Training_LowersThePinballLoss_AndReachesTheTrueCoverage()
    {
        var model = Model(learningRate: 0.005);
        var random = new Random(17);
        var (heldOutInput, heldOutTarget) = Batch(random, 400, 4);
        model.Forecast(heldOutInput, Levels);
        var before = model.GetParameters().ToArray();
        double initial = Pinball(model.Forecast(heldOutInput, Levels), heldOutTarget);

        for (int step = 0; step < 600; step++)
        {
            var (input, target) = Batch(random, 32, 4);
            model.Train(input, target);
        }

        var quantiles = model.Forecast(heldOutInput, Levels);
        double trained = Pinball(quantiles, heldOutTarget);
        Assert.True(trained < initial, $"pinball loss {initial} -> {trained}");

        // The best possible value for this target is the mean of q (1 - q) over the levels, 0.18333.
        Assert.True(trained < 0.22, $"pinball loss {trained}");
        Assert.InRange(Covered(quantiles, heldOutTarget, 0), 0.03, 0.2);
        Assert.InRange(Covered(quantiles, heldOutTarget, 4), 0.4, 0.6);
        Assert.InRange(Covered(quantiles, heldOutTarget, 8), 0.8, 0.97);

        // Most weights belong to the quantile heads (4 of the head's 32 steps are used), so one step moves them.
        var after = model.GetParameters().ToArray();
        int moved = Enumerable.Range(0, after.Length).Count(i => after[i] != before[i]);
        int withoutHeads = (int)Model(numQuantiles: 0).ParameterCount;
        Assert.True(moved > withoutHeads, $"{moved} weights moved; the model without quantiles has {withoutHeads}");
    }

    [Fact]
    public void SaveLoadAndClone_KeepTheQuantiles()
    {
        var model = Model();
        var (input, target) = Batch(new Random(2), 2, 4);
        model.Train(input, target);
        var expected = model.Forecast(input, Levels).ToArray();

        var loaded = Model();
        loaded.Deserialize(model.Serialize());
        Assert.Equal(expected, loaded.Forecast(input, Levels).ToArray());
        var clone = Assert.IsType<TimesFM<double>>(model.Clone());
        Assert.Equal(expected, clone.Forecast(input, Levels).ToArray());
    }
    [Fact]
    public void OutputPatchesLongerThanTheContext_ReachTheHorizon_ButNotInOneOnnxPass()
    {
        var architecture = new NeuralNetworkArchitecture<double>(
            InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: Context, outputSize: 32) { RandomSeed = 5 };
        var options = new TimesFMOptions<double>
        {
            ContextLength = Context, MaxContextLength = 4, PatchLength = 4, OutputPatchLength = 16, ForecastHorizon = 32,
            HiddenDimension = 8, NumLayers = 1, NumHeads = 2, DropoutRate = 0, Seed = 3, NumQuantiles = 0,
        };
        var (input, _) = Batch(new Random(4), 2, 32);
        var forecast = new TimesFM<double>(architecture, options).Predict(input);
        Assert.Equal(new[] { 2, 32 }, forecast.Shape.ToArray());
        Assert.DoesNotContain(forecast.ToArray(), value => double.IsNaN(value) || double.IsInfinity(value));

        string file = Path.GetTempFileName();
        try
        {
            Assert.Contains("too small to cover ForecastHorizon",
                Assert.Throws<ArgumentException>(() => new TimesFM<double>(architecture, file, options)).Message);
        }
        finally
        {
            File.Delete(file);
        }
    }
}
