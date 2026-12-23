using System;
using System.Linq;
using AiDotNet.Enums;
using AiDotNet.Finance.Forecasting.Transformers;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Finance;

/// <summary>
/// TimesNet's TimesBlock picks its periods from the FFT amplitude spectrum (Wu et al. 2023, Time-Series-Library
/// FFT_for_Period) and folds the series by each. TopK used to be stored and never read, so TopK = 1 and TopK = 5 gave
/// bit-identical forecasts.
/// </summary>
public class TimesNetPeriodSelectionTests
{
    [Fact]
    public void Pure_sinusoid_selects_its_own_period()
    {
        const int length = 48;
        var values = new double[length];
        for (int t = 0; t < length; t++)
            values[t] = Math.Sin(2.0 * Math.PI * t / 12.0);

        int[] frequencies = TimesBlockLayer<double>.TopFrequencies(new Tensor<double>(values, new[] { 1, length, 1 }), 1);

        // rfft bin 4 of 48 steps: period 48 / 4 = 12.
        Assert.Equal(new[] { 4 }, frequencies);
        Assert.Equal(12, length / frequencies[0]);
    }

    [Fact]
    public void Two_sinusoids_are_ranked_by_amplitude_over_batch_and_channels()
    {
        const int batch = 2, length = 48, channels = 3;
        var values = new double[batch * length * channels];
        for (int b = 0; b < batch; b++)
            for (int t = 0; t < length; t++)
                for (int c = 0; c < channels; c++)
                    values[(b * length + t) * channels + c] = (
                        1.0 * Math.Sin(2.0 * Math.PI * t / 12.0 + c) + 0.5 * Math.Cos(2.0 * Math.PI * t / 6.0) + 3.0);

        // The constant offset lands in bin 0, which is excluded; periods 12 and 6 are bins 4 and 8.
        Assert.Equal(new[] { 4, 8 }, TimesBlockLayer<double>.TopFrequencies(new Tensor<double>(values, new[] { batch, length, channels }), 2));
    }

    [Fact]
    public void TopK_changes_the_forecast()
    {
        var oneKey = Create(topK: 1);
        var threeKeys = Create(topK: 3);
        var input = Series(batch: 2, length: 24, features: 2);

        // Materialize both, then give them the same weights, so only TopK differs.
        oneKey.Predict(input);
        threeKeys.Predict(input);
        threeKeys.SetParameters(oneKey.GetParameters());

        var a = oneKey.Predict(input).ToArray();
        var b = threeKeys.Predict(input).ToArray();

        Assert.Equal(a.Length, b.Length);
        Assert.All(a.Concat(b), v => Assert.True(!double.IsNaN(v) && !double.IsInfinity(v)));
        double maxDiff = a.Zip(b, (x, y) => Math.Abs(x - y)).Max();
        Assert.True(maxDiff > 1e-6, $"TopK = 1 and TopK = 3 gave the same forecast (max |diff| = {maxDiff}).");
    }

    private static TimesNet<double> Create(int topK) =>
        new(
            new NeuralNetworkArchitecture<double>(InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: 2, outputSize: 2),
            new TimesNetOptions<double>
            {
                SequenceLength = 24, PredictionHorizon = 8, NumFeatures = 2, ModelDimension = 8, FeedForwardDimension = 8,
                NumLayers = 1, TopK = topK, ConvKernelSize = 3, Dropout = 0.0, Seed = 42,
            });

    private static Tensor<double> Series(int batch, int length, int features)
    {
        var data = new double[batch * length * features];
        for (int b = 0; b < batch; b++)
            for (int t = 0; t < length; t++)
                for (int f = 0; f < features; f++)
                    data[(b * length + t) * features + f] =
                        Math.Sin(2.0 * Math.PI * t / 8.0) + 0.6 * Math.Sin(2.0 * Math.PI * t / 3.0 + f) + 0.3 * Math.Cos(2.0 * Math.PI * t / 12.0) + 0.1 * b;
        return new Tensor<double>(data, new[] { batch, length, features });
    }
}
