using System;
using System.Linq;
using AiDotNet.Enums;
using AiDotNet.Finance.Forecasting.Foundation;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Finance;

/// <summary>Chronos-Bolt trains all its quantile levels on the series itself, with the published pinball loss.</summary>
[Collection("NonParallelIntegration")]
public class ChronosBoltQuantileTests
{
    private const int Context = 16;
    private const int Horizon = 4;
    private static readonly double[] Levels = { 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9 };

    private static ChronosBolt<double> Model(double learningRate = 0.005, ILossFunction<double>? loss = null)
        => new(
            new NeuralNetworkArchitecture<double>(
                InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: Context, outputSize: Horizon) { RandomSeed = 5 },
            new ChronosBoltOptions<double>
            {
                ContextLength = Context, ForecastHorizon = Horizon, PatchLength = 4, EncoderHiddenDim = 8, DecoderHiddenDim = 8,
                NumEncoderLayers = 1, NumDecoderLayers = 1, NumHeads = 2, DropoutRate = 0, Seed = 3,
            },
            new AdamOptimizer<double, Tensor<double>, Tensor<double>>(
                null, new AdamOptimizerOptions<double, Tensor<double>, Tensor<double>> { InitialLearningRate = learningRate }),
            loss);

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

    private static double Scale(Tensor<double> input, int row)
    {
        var values = Enumerable.Range(0, Context).Select(t => input[row, t, 0]).ToArray();
        double mean = values.Average();
        return Math.Sqrt(values.Average(v => (v - mean) * (v - mean)));
    }

    /// <summary>The published reduction: mean over the levels, sum over the horizon, mean over the batch.</summary>
    private static double PublishedLoss(Tensor<double> quantiles, Tensor<double> input, Tensor<double> target)
    {
        double total = 0;
        for (int r = 0; r < target.Shape[0]; r++)
            for (int t = 0; t < Horizon; t++)
                for (int q = 0; q < Levels.Length; q++)
                {
                    double error = (target[r, t] - quantiles[r, t, q]) / Scale(input, r);
                    total += 2 * Math.Max(Levels[q] * error, (Levels[q] - 1) * error) / Levels.Length;
                }

        return total / target.Shape[0];
    }

    [Fact]
    public void TrainingLoss_IsThePublishedPinballLoss()
    {
        var model = Model();
        var (input, target) = Batch(new Random(4), 3);
        double expected = PublishedLoss(model.Forecast(input, Levels), input, target);
        model.Train(input, target);
        Assert.Equal(expected, model.GetFinancialMetrics()["LastLoss"], 8);
    }

    [Fact]
    public void ACustomLoss_IsAddedOnTheMedian()
    {
        var model = Model(loss: new MeanSquaredErrorLoss<double>());
        var (input, target) = Batch(new Random(4), 3);
        var median = model.Predict(input).ToArray();
        double expected = PublishedLoss(model.Forecast(input, Levels), input, target)
            + target.ToArray().Zip(median, (a, b) => (a - b) * (a - b)).Average();
        model.Train(input, target);
        Assert.Equal(expected, model.GetFinancialMetrics()["LastLoss"], 8);
    }

    [Fact]
    public void Quantiles_InterpolateBetweenTheTrainedLevels()
    {
        var model = Model();
        var (input, _) = Batch(new Random(4), 2);
        var trained = model.Forecast(input, Levels);
        var requested = model.Forecast(input, new[] { 0.05, 0.25, 0.99 });
        var median = model.Predict(input);
        Assert.Equal(new[] { 2, Horizon, 9 }, trained.Shape.ToArray());
        Assert.Equal(new[] { 2, Horizon }, median.Shape.ToArray());
        for (int r = 0; r < 2; r++)
            for (int t = 0; t < Horizon; t++)
            {
                Assert.Equal(trained[r, t, 0], requested[r, t, 0], 10);
                Assert.Equal((trained[r, t, 1] + trained[r, t, 2]) / 2, requested[r, t, 1], 10);
                Assert.Equal(trained[r, t, 8], requested[r, t, 2], 10);
                Assert.Equal(trained[r, t, 4], median[r, t], 10);
            }
    }

    [Fact]
    public void Training_ReachesTheTrueCoverage()
    {
        var model = Model();
        var random = new Random(17);
        for (int step = 0; step < 600; step++)
        {
            var (input, target) = Batch(random, 32);
            model.Train(input, target);
        }

        var (heldOutInput, heldOutTarget) = Batch(random, 400);
        var quantiles = model.Forecast(heldOutInput, Levels);
        double Covered(int level)
        {
            int below = 0;
            for (int r = 0; r < 400; r++)
                for (int t = 0; t < Horizon; t++)
                    if (heldOutTarget[r, t] <= quantiles[r, t, level]) below++;
            return below / (400.0 * Horizon);
        }

        Assert.InRange(Covered(0), 0.03, 0.2);
        Assert.InRange(Covered(4), 0.4, 0.6);
        Assert.InRange(Covered(8), 0.8, 0.97);
    }

    [Fact]
    public void SaveLoadAndClone_KeepTheQuantiles()
    {
        var model = Model();
        var (input, target) = Batch(new Random(2), 2);
        model.Train(input, target);
        var expected = model.Forecast(input, Levels).ToArray();
        var loaded = Model();
        loaded.Deserialize(model.Serialize());
        Assert.Equal(expected, loaded.Forecast(input, Levels).ToArray());
        Assert.Equal(expected, Assert.IsType<ChronosBolt<double>>(model.Clone()).Forecast(input, Levels).ToArray());
    }
}
