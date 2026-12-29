using System;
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
/// MG-TSD trained only the finest granularity, of only the first window of a batch, with its input projection cut off from
/// the gradient, while its sampler starts at the coarsest level and guides every finer one.
/// </summary>
[Collection("FusedTrainingSerial")]
public sealed class MgtsdGranularityTrainingTests
{
    private const int Context = 16;
    private const int Horizon = 4;

    private static MGTSD<double> Model()
    {
        var architecture = new NeuralNetworkArchitecture<double>(InputType.OneDimensional, NeuralNetworkTaskType.Regression,
            NetworkComplexity.Simple, inputSize: Context, outputSize: Horizon) { RandomSeed = 5 };
        return new MGTSD<double>(architecture, new MGTSDOptions<double>
        {
            ContextLength = Context, ForecastHorizon = Horizon, HiddenDimension = 8, NumLayers = 1, NumHeads = 2,
            DiffusionSteps = 4, DropoutRate = 0, NumGranularities = 2, GuidanceWeight = 0.5, Seed = 3,
        });
    }

    private static double Value(int row, int t) => (20.0 * row) + ((1 + row) * Math.Sin((0.4 + (0.2 * row)) * t));

    private static Tensor<double> Values(int rows, int from, int length, params int[] trailing) => new(
        new[] { rows, length }.Concat(trailing).ToArray(),
        new Vector<double>(Enumerable.Range(0, rows * length).Select(i => Value(i / length, from + (i % length))).ToArray()));

    private static object? Private(MGTSD<double> model, string field)
        => typeof(MGTSD<double>).GetField(field, BindingFlags.NonPublic | BindingFlags.Instance)?.GetValue(model);

    [Fact]
    [Trait("category", "unit")]
    public void Every_window_trains_on_its_own_horizon_at_every_granularity()
    {
        var model = Model();
        var start = typeof(MGTSD<double>).GetMethod("OnTrainingStepStarting", BindingFlags.NonPublic | BindingFlags.Instance);
        Assert.NotNull(start);
        start?.Invoke(model, new object[] { Values(2, 0, Context, 1), Values(2, Context, Horizon) });

        double[] targets = Assert.IsType<Tensor<double>>(Private(model, "_trainX0")).ToArray();
        double[] guidance = Assert.IsType<Tensor<double>>(Private(model, "_trainGuidanceAndStep")).ToArray();
        Assert.Equal(2 * 2 * Horizon, targets.Length);
        for (int row = 0; row < 2; row++)
        {
            var window = Enumerable.Range(0, Context).Select(t => Value(row, t)).ToArray();
            double mean = window.Average();
            double std = Math.Sqrt(window.Select(v => (v - mean) * (v - mean)).Average() + 1e-5);
            var x0 = Enumerable.Range(0, Horizon).Select(t => (Value(row, Context + t) - mean) / std).ToArray();
            var coarse = new[] { (x0[0] + x0[1]) / 2, (x0[2] + x0[3]) / 2 };

            // Two coarse steps, zeros, then the four fine steps.
            NetworkFaultChecks.AssertClose(new[] { coarse[0], coarse[1], 0, 0 }.Concat(x0).ToArray(),
                targets.Skip(row * 2 * Horizon).Take(2 * Horizon).ToArray(), 1e-9, $"targets of window {row}");
            // The coarse level has no guidance; the fine one gets half of the coarse level, each step twice.
            int rowWidth = guidance.Length / 4;
            int fineRow = ((row * 2) + 1) * rowWidth;
            NetworkFaultChecks.AssertClose(new[] { coarse[0] / 2, coarse[0] / 2, coarse[1] / 2, coarse[1] / 2 },
                guidance.Skip(fineRow).Take(Horizon).ToArray(), 1e-9, $"guidance of window {row}");
            Assert.All(guidance.Skip(fineRow - rowWidth).Take(Horizon), v => Assert.Equal(0.0, v));
        }
    }

    [Fact]
    [Trait("category", "unit")]
    public void Every_layer_trains_and_the_model_reopens()
    {
        var model = Model();
        model.Predict(Values(1, 0, Context, 1));
        NetworkFaultChecks.AssertEveryLayerTrains(model, () =>
        {
            for (int step = 0; step < 3; step++) model.Train(Values(3, 0, Context, 1), Values(3, Context, Horizon));
        });

        NetworkFaultChecks.AssertReopensIdentically(model, Model(), Values(2, 0, Context, 1));
    }

    [Fact]
    [Trait("category", "unit")]
    public void A_batch_gets_the_forecast_of_each_window_alone()
    {
        var model = Model();
        model.SetTrainingMode(false);
        NetworkFaultChecks.AssertBatchEqualsRows(model.Predict, Values(3, 0, Context, 1));
        NetworkFaultChecks.AssertBatchEqualsRows(model.Predict, Values(3, 0, Context));
    }

    [Fact]
    [Trait("category", "unit")]
    public void The_same_seed_trains_the_same_model()
    {
        double[] Trained()
        {
            var model = Model();
            for (int step = 0; step < 3; step++) model.Train(Values(2, 0, Context, 1), Values(2, Context, Horizon));
            model.SetTrainingMode(false);
            return model.Predict(Values(1, 0, Context, 1)).ToArray();
        }

        Assert.Equal(Trained(), Trained());
    }
}
