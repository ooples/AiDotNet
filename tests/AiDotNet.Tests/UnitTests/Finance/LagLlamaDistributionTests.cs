using System;
using System.Linq;
using AiDotNet.Enums;
using AiDotNet.Finance.Forecasting.Foundation;
using AiDotNet.Helpers;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Finance;

/// <summary>Lag-Llama trains a distribution by its likelihood and reads its quantiles from that distribution's inverse.</summary>
[Collection("NonParallelIntegration")]
public class LagLlamaDistributionTests
{
    private const int Context = 16;
    private const int Horizon = 2;

    private static LagLlama<double> Model(string distribution = "StudentT")
        => new(
            new NeuralNetworkArchitecture<double>(
                InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: Context, outputSize: Horizon) { RandomSeed = 5 },
            new LagLlamaOptions<double>
            {
                ContextLength = Context, ForecastHorizon = Horizon, HiddenDimension = 8, NumLayers = 1, NumHeads = 2,
                IntermediateSize = 8, LagIndices = new[] { 1, 3, 40 }, DropoutRate = 0, Seed = 3, DistributionOutput = distribution,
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
    public void NormalLoss_IsTheNegativeLogLikelihood_InTheInputScale()
    {
        var model = Model("Normal");
        var (input, target) = Batch(new Random(4), 3);
        // One standard deviation above the mean.
        var quantiles = model.Forecast(input, new[] { 0.5, StatisticalSpecialFunctions.NormalCdf(1) });
        double expected = 0;
        for (int r = 0; r < 3; r++)
            for (int t = 0; t < Horizon; t++)
            {
                double sigma = quantiles[r, t, 1] - quantiles[r, t, 0];
                double z = (target[r, t] - quantiles[r, t, 0]) / sigma;
                expected += (0.5 * z * z + Math.Log(sigma) + 0.5 * Math.Log(2 * Math.PI)) / (3 * Horizon);
            }

        model.Train(input, target);
        Assert.Equal(expected, model.GetFinancialMetrics()["LastLoss"], 6);
    }

    [Fact]
    public void StudentTQuantiles_AreSymmetric_WithTailsBetweenTwoDegreesOfFreedomAndNormal()
    {
        var model = Model();
        var (input, _) = Batch(new Random(4), 2);
        var quantiles = model.Forecast(input, new[] { 0.1, 0.25, 0.5, 0.75, 0.9 });
        var mean = model.Predict(input);
        Assert.Equal(new[] { 2, Horizon, 5 }, quantiles.Shape.ToArray());
        double heaviest = StatisticalSpecialFunctions.InverseStudentT(0.9, 2) / StatisticalSpecialFunctions.InverseStudentT(0.75, 2);
        double lightest = StatisticalSpecialFunctions.InverseNormal(0.9) / StatisticalSpecialFunctions.InverseNormal(0.75);
        for (int r = 0; r < 2; r++)
            for (int t = 0; t < Horizon; t++)
            {
                double center = quantiles[r, t, 2];
                Assert.Equal(mean[r, t], center, 9);
                Assert.Equal(center - quantiles[r, t, 0], quantiles[r, t, 4] - center, 8);
                Assert.Equal(center - quantiles[r, t, 1], quantiles[r, t, 3] - center, 8);
                Assert.InRange((quantiles[r, t, 4] - center) / (quantiles[r, t, 3] - center), lightest, heaviest);
            }
    }

    [Theory]
    [InlineData("StudentT")]
    [InlineData("Normal")]
    public void Training_ReachesTheTrueCoverage(string distribution)
    {
        var model = Model(distribution);
        var random = new Random(17);
        for (int step = 0; step < 600; step++)
        {
            var (input, target) = Batch(random, 32);
            model.Train(input, target);
        }

        var (heldOutInput, heldOutTarget) = Batch(random, 800);
        var quantiles = model.Forecast(heldOutInput, new[] { 0.1, 0.5, 0.9 });
        double Covered(int level)
        {
            int below = 0;
            for (int r = 0; r < 800; r++)
                for (int t = 0; t < Horizon; t++)
                    if (heldOutTarget[r, t] <= quantiles[r, t, level]) below++;
            return below / (800.0 * Horizon);
        }

        Assert.InRange(Covered(0), 0.03, 0.2);
        Assert.InRange(Covered(1), 0.4, 0.6);
        Assert.InRange(Covered(2), 0.8, 0.97);
    }

    [Fact]
    public void SaveLoadAndClone_KeepTheQuantiles()
    {
        var levels = new[] { 0.1, 0.5, 0.9 };
        var model = Model();
        var (input, target) = Batch(new Random(2), 2);
        model.Train(input, target);
        var expected = model.Forecast(input, levels).ToArray();
        var loaded = Model();
        loaded.Deserialize(model.Serialize());
        Assert.Equal(expected, loaded.Forecast(input, levels).ToArray());
        Assert.Equal(expected, Assert.IsType<LagLlama<double>>(model.Clone()).Forecast(input, levels).ToArray());
    }
}
