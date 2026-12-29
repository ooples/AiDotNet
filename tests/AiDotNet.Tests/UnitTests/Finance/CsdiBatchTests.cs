using System;
using System.Collections.Generic;
using System.Linq;
using System.Reflection;
using AiDotNet.Enums;
using AiDotNet.Finance.Forecasting.Foundation;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.UnitTests.NeuralNetworks;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Finance;

/// <summary>
/// CSDI read a batch of windows as one long series: one mean and one forecast for the whole batch, and a denoiser row
/// whose width depended on the batch size, so a model trained on batches could not predict at all.
/// </summary>
[Collection("FusedTrainingSerial")]
public sealed class CsdiBatchTests
{
    private const int Length = 16;
    private const int Hidden = 8;

    private static CSDI<double> Model() => new(
        new NeuralNetworkArchitecture<double>(InputType.OneDimensional, NeuralNetworkTaskType.Regression,
            NetworkComplexity.Simple, inputSize: 1, outputSize: Length),
        new CSDIOptions<double>
        {
            SequenceLength = Length, HiddenDimension = Hidden, NumResidualLayers = 1, NumDiffusionSteps = 4, NumSamples = 3,
            NumHeads = 2, TimeEmbeddingDim = 8, FeatureEmbeddingDim = 4, DropoutRate = 0, Seed = 3,
        });

    // Row r is a wave of its own level and scale.
    private static double Value(int row, int t) => (50.0 * row) + ((1 + (4 * row)) * Math.Sin((0.4 + (0.2 * row)) * t));

    private static Tensor<double> Windows(int rows, int from, params int[] trailing) => new(
        new[] { rows, Length }.Concat(trailing).ToArray(),
        new Vector<double>(Enumerable.Range(0, rows * Length).Select(i => Value(i / Length, from + (i % Length))).ToArray()));

    [Fact]
    [Trait("category", "unit")]
    public void A_batch_gets_the_forecast_of_each_window_alone()
    {
        var model = Model();
        model.SetTrainingMode(false);
        NetworkFaultChecks.AssertBatchEqualsRows(model.Predict, Windows(3, 0, 1));
        NetworkFaultChecks.AssertBatchEqualsRows(model.Predict, Windows(3, 0));
    }

    [Fact]
    [Trait("category", "unit")]
    public void BuilderRecognizesOnlyTheConfiguredWindowLengthWithOrWithoutTheFeatureAxis()
    {
        using var result = new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureModel(Model())
            .BuildForInference();
        using var windows = Windows(3, 0);
        using var explicitAxis = Windows(3, 0, 1);
        var expected = result.Predict(explicitAxis).ToArray();
        Assert.Equal(expected, result.Predict(windows).ToArray());
        NetworkFaultChecks.AssertBatchEqualsRows(result.Predict, windows);

        // Preserve the number of elements while changing how many steps each input row spans.
        using var wrongLength = new Tensor<double>(new[] { 6, Length / 2 });
        using var wrongAxes = new Tensor<double>(new[] { 3, Length / 2, 2 });
        Assert.Throws<InputContractViolationException>(() => result.Predict(wrongLength));
        Assert.Throws<InputContractViolationException>(() => result.Predict(wrongAxes));
        Assert.Equal(expected, result.Predict(windows).ToArray());
    }

    [Fact]
    [Trait("category", "unit")]
    public void Training_normalizes_and_conditions_each_window_on_itself()
    {
        var build = typeof(CSDI<double>).GetMethod("BuildCsdiSlots", BindingFlags.NonPublic | BindingFlags.Instance, null,
            new[] { typeof(Tensor<double>), typeof(Tensor<double>) }, null);
        Assert.NotNull(build);
        var slots = Assert.IsAssignableFrom<IReadOnlyList<Tensor<double>>>(
            build?.Invoke(Model(), new object[] { Windows(3, 0, 1), Windows(3, Length) }));

        Assert.Equal(new[] { 3, 1 }, slots[2].Shape.ToArray());
        double[] target = slots[0].ToArray();
        double[] conditioned = slots[5].ToArray();
        for (int r = 0; r < 3; r++)
        {
            var window = Enumerable.Range(0, Length).Select(t => Value(r, t)).ToArray();
            double mean = window.Average();
            double std = Math.Sqrt(window.Select(v => (v - mean) * (v - mean)).Average() + 1e-5);
            for (int t = 0; t < Length; t++)
            {
                Assert.Equal((window[t] - mean) / std, conditioned[(r * Length) + t], 9);
                Assert.Equal((Value(r, Length + t) - mean) / std, target[(r * Length) + t], 9);
            }
        }
    }

    [Fact]
    [Trait("category", "unit")]
    public void A_model_trained_on_batches_trains_every_layer_predicts_and_reopens()
    {
        var model = Model();
        model.Predict(Windows(1, 0, 1));
        NetworkFaultChecks.AssertEveryLayerTrains(model, () =>
        {
            for (int step = 0; step < 3; step++) model.Train(Windows(3, 0, 1), Windows(3, Length));
        });

        NetworkFaultChecks.AssertReopensIdentically(model, Model(), Windows(2, 0, 1));
    }

    [Fact]
    [Trait("category", "unit")]
    public void The_same_seed_trains_the_same_model()
    {
        double[] Trained()
        {
            var model = Model();
            for (int step = 0; step < 3; step++) model.Train(Windows(3, 0, 1), Windows(3, Length));
            model.SetTrainingMode(false);
            return model.Predict(Windows(1, 0, 1)).ToArray();
        }

        Assert.Equal(Trained(), Trained());
    }
}
