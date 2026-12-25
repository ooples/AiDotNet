using System;
using System.Linq;
using AiDotNet.Enums;
using AiDotNet.Finance.Forecasting.Foundation;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Finance;

/// <summary>Two length-512 series: row 0 is 2 + sin(0.3 i), row 1 is 50 + 10 sin(0.3 i) = 10 * row 0 + 30.</summary>
internal static class ChronosFamilySeries
{
    public const int Length = 512;

    public static double[] Row(int row)
    {
        var values = new double[Length];
        for (int i = 0; i < Length; i++)
            values[i] = row == 0 ? 2 + Math.Sin(0.3 * i) : 50 + 10 * Math.Sin(0.3 * i);
        return values;
    }

    public static Tensor<double> Batch(params int[] rows)
        => new(rows.SelectMany(Row).ToArray(), new[] { rows.Length, Length, 1 });
}

public class ChronosBoltBatchForecastTests
{
    private const int Horizon = 8;

    private static ChronosBolt<double> Model()
        => new(
            new NeuralNetworkArchitecture<double>(InputType.OneDimensional, NeuralNetworkTaskType.Regression,
                inputSize: 1, outputSize: Horizon),
            new ChronosBoltOptions<double>
            {
                ContextLength = ChronosFamilySeries.Length,
                ForecastHorizon = Horizon,
                PatchLength = 16,
                EncoderHiddenDim = 16,
                DecoderHiddenDim = 16,
                NumEncoderLayers = 1,
                NumDecoderLayers = 1,
                NumHeads = 2,
                DropoutRate = 0.0,
            });

    [Fact]
    public void Forecast_ReturnsOneRowPerSeries_InTheInputScale()
    {
        var model = Model();

        var single = model.Forecast(ChronosFamilySeries.Batch(0));
        var batch = model.Forecast(ChronosFamilySeries.Batch(0, 1));

        Assert.Equal(new[] { 1, Horizon }, single.Shape.ToArray());
        Assert.Equal(new[] { 2, Horizon }, batch.Shape.ToArray());

        var alone = single.ToArray();
        var both = batch.ToArray();
        for (int h = 0; h < Horizon; h++)
            Assert.Equal(alone[h], both[h], 9);

        // Row 1 is the affine image 10 * row 0 + 30, and the instance normalization makes the model
        // affine-equivariant: its forecast must be 10 * row 0's forecast + 30, in tens, not normalized units.
        for (int h = 0; h < Horizon; h++)
            Assert.Equal(10 * both[h] + 30, both[Horizon + h], 6);
        double row1Mean = both.Skip(Horizon).Average();
        Assert.True(row1Mean > 10, $"Row 1's forecast mean {row1Mean} is not in the input's scale.");

        var quantiles = model.Forecast(ChronosFamilySeries.Batch(0, 1), new[] { 0.1, 0.5, 0.9 });
        Assert.Equal(new[] { 2, Horizon * 3 }, quantiles.Shape.ToArray());
        var q = quantiles.ToArray();
        for (int h = 0; h < Horizon; h++)
            Assert.Equal(both[Horizon + h], q[Horizon * 3 + h * 3 + 1], 9);
    }
}

public class ChronosPredictRawSeriesTests
{
    private static Chronos<double> Model() => new(
        new NeuralNetworkArchitecture<double>(InputType.OneDimensional, NeuralNetworkTaskType.Regression,
            inputSize: 1, outputSize: 4),
        new ChronosFinanceOptions<double>
        {
            DropoutRate = 0.0,
            T5 = new ChronosT5Settings
            {
                ContextLength = ChronosFamilySeries.Length,
                PredictionLength = 4,
                ModelDim = 16,
                FeedForwardDim = 32,
                KeyValueDim = 8,
                NumHeads = 2,
                NumLayers = 1,
                NumSamples = 3,
            },
        });

    [Fact]
    public void Predict_AcceptsRawSeries_AndMatchesForecast()
    {
        var model = Model();
        var input = ChronosFamilySeries.Batch(0, 1);

        var predicted = model.Predict(input);
        var forecast = model.Forecast(input);

        Assert.Equal(new[] { 2, 4 }, predicted.Shape.ToArray());
        Assert.Equal(forecast.ToArray(), predicted.ToArray());
    }

    [Fact]
    public void ACopy_TrainsWithItsOwnOptimizer_AndLeavesTheOriginalAlone()
    {
        // The copy took over the original's optimizer, whose weight decay mask names the original's weights: its first
        // step threw.
        var input = ChronosFamilySeries.Batch(0, 1);
        var target = new Tensor<double>(new[] { 2.1, 2.4, 2.6, 2.8, 51, 54, 56, 58 }, new[] { 2, 4 });
        var original = Model();
        original.Train(input, target);
        var before = original.GetParameters().ToArray();

        var copy = (Chronos<double>)original.Clone();
        Assert.Equal(before, copy.GetParameters().ToArray());
        copy.Train(input, target);

        Assert.NotEqual(before, copy.GetParameters().ToArray());
        Assert.Equal(before, original.GetParameters().ToArray());
    }
}
