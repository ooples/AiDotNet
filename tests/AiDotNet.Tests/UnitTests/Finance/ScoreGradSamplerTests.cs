using System;
using System.Linq;
using AiDotNet.Enums;
using AiDotNet.Finance.Probabilistic;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.UnitTests.NeuralNetworks;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Finance;

/// <summary>
/// ScoreGrad's Langevin steps were sized relative to the highest noise level, so with the default StepSize the learned
/// score moved a sample by less than a thousandth and every forecast stayed the random starting point.
/// </summary>
[Collection("FusedTrainingSerial")]
public sealed class ScoreGradSamplerTests
{
    private const int Length = 16;
    private const int Horizon = 2;

    private static ScoreGrad<double> Model(IGradientBasedOptimizer<double, Tensor<double>, Tensor<double>>? optimizer = null) => new(
        new NeuralNetworkArchitecture<double>(InputType.OneDimensional, NeuralNetworkTaskType.Regression,
            NetworkComplexity.Simple, inputSize: 1, outputSize: Horizon),
        new ScoreGradOptions<double>
        {
            SequenceLength = Length, ForecastHorizon = Horizon, HiddenDimension = 16, NumLayers = 1, DropoutRate = 0, Seed = 3,
        },
        optimizer);

    private static Tensor<double> Windows(int rows, int from, int length) => new(new[] { rows, length, 1 },
        new Vector<double>(Enumerable.Range(0, rows * length)
            .Select(i => Math.Sin((0.4 + (0.2 * (i / length))) * (from + (i % length)))).ToArray()));

    private static Tensor<double> Targets(int rows) => Windows(rows, Length, Horizon).Reshape(rows, Horizon);

    // The output head without weights and with one bias: a score that is the same everywhere.
    private static double[] ForecastWithConstantScore(ScoreGrad<double> model, double score)
    {
        var head = model.Layers[model.Layers.Count - 1];
        int count = head.GetParameters().Length;
        head.SetParameters(new Vector<double>(Enumerable.Range(0, count).Select(i => i >= count - Horizon ? score : 0.0).ToArray()));
        return model.Predict(Windows(1, 0, Length)).ToArray();
    }

    [Fact]
    [Trait("category", "unit")]
    public void The_default_steps_grow_from_the_lowest_noise_level()
    {
        var model = Model();
        model.SetTrainingMode(false);
        model.Predict(Windows(1, 0, Length));
        double[] still = ForecastWithConstantScore(model, 0.0);
        double[] moved = ForecastWithConstantScore(model, 1.0);

        // Both draw the same noise, so they differ by the summed steps: 10 at each of the 10 levels, of size
        // 2e-5 (sigma / 0.01)^2 = 0.2 sigma^2 with sigma falling from 1 to 0.01 geometrically.
        double expected = Enumerable.Range(0, 10).Sum(i => 10 * 0.2 * Math.Pow(Math.Pow(0.01, i / 9.0), 2));
        Assert.True(expected > 1, $"The steps sum to {expected}.");
        for (int i = 0; i < Horizon; i++) Assert.Equal(expected, moved[i] - still[i], 9);
    }

    [Fact]
    [Trait("category", "unit")]
    public void Training_uses_the_optimizer_it_was_given()
    {
        // The first Adam step moves a parameter by about the learning rate: 0.1 here, 0.001 with the default optimizer.
        var model = Model(new AdamOptimizer<double, Tensor<double>, Tensor<double>>(null,
            new AdamOptimizerOptions<double, Tensor<double>, Tensor<double>> { InitialLearningRate = 0.1 }));
        model.Predict(Windows(1, 0, Length));
        double[] before = model.GetParameters().ToArray();
        model.Train(Windows(2, 0, Length), Targets(2));
        double largest = model.GetParameters().ToArray().Zip(before, (a, b) => Math.Abs(a - b)).Max();

        Assert.True(largest > 0.05, $"The largest change of the first step is {largest}.");
    }

    [Fact]
    [Trait("category", "unit")]
    public void Every_layer_trains_batches_match_rows_and_the_model_reopens()
    {
        var model = Model();
        model.Predict(Windows(1, 0, Length));
        NetworkFaultChecks.AssertEveryLayerTrains(model, () =>
        {
            for (int step = 0; step < 3; step++) model.Train(Windows(3, 0, Length), Targets(3));
        });

        model.SetTrainingMode(false);
        NetworkFaultChecks.AssertBatchEqualsRows(model.Predict, Windows(3, 0, Length));
        NetworkFaultChecks.AssertReopensIdentically(model, Model(), Windows(1, 0, Length));
    }

    /// <summary>Its steps would be up to 10,000 times larger than when it was saved.</summary>
    [Fact]
    [Trait("category", "unit")]
    public void A_file_from_before_the_repair_is_refused()
    {
        var model = Model();
        model.Predict(Windows(1, 0, Length));
        var fresh = Model();
        fresh.Predict(Windows(1, 0, Length));
        NetworkFaultChecks.AssertRefusesAFileWithout("ScoreGrad.$stepScale", model, fresh);
    }
}
