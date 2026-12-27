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
/// TOTEM's tokenizer (encoder and codebook) kept its random weights for ever, a training batch was read as one long
/// series, and the forecast was an average over the values that ignored their order.
/// </summary>
[Collection("FusedTrainingSerial")]
public sealed class TotemTokenizerTests
{
    private const int Context = 16;
    private const int Horizon = 4;

    private static TOTEM<double> Model() => new(
        new NeuralNetworkArchitecture<double>(InputType.OneDimensional, NeuralNetworkTaskType.Regression,
            NetworkComplexity.Simple, inputSize: Context, outputSize: Horizon),
        new TOTEMOptions<double>
        {
            ContextLength = Context, ForecastHorizon = Horizon, HiddenDimension = 8, NumLayers = 1, NumHeads = 2,
            CodebookSize = 8, CodebookDimension = 4, NumCodebooks = 1, DropoutRate = 0, LearningRate = 0.01, Seed = 5,
        });

    // Row r is a wave of its own level and scale.
    private static double Value(int row, int t) => (50.0 * row) + ((1 + (4 * row)) * Math.Sin((0.4 + (0.2 * row)) * t));

    private static Tensor<double> Rows(int rows, int from, int steps, params int[] trailing) => new(
        new[] { rows, steps }.Concat(trailing).ToArray(),
        new Vector<double>(Enumerable.Range(0, rows * steps).Select(i => Value(i / steps, from + (i % steps))).ToArray()));

    private static void Train(TOTEM<double> model, int steps)
    {
        for (int i = 0; i < steps; i++) model.Train(Rows(3, 0, Context, 1), Rows(3, Context, Horizon));
    }

    private static double[] Codebook(TOTEM<double> model)
    {
        var field = typeof(TOTEM<double>).GetField("_codebooks", BindingFlags.NonPublic | BindingFlags.Instance);
        return Assert.IsType<Tensor<double>>(field?.GetValue(model)).ToArray();
    }

    [Fact]
    [Trait("category", "unit")]
    public void Training_reaches_the_tokenizer_the_codebook_and_the_forecaster()
    {
        var model = Model();
        model.Predict(Rows(1, 0, Context, 1));
        double[] before = Codebook(model);
        NetworkFaultChecks.AssertEveryLayerTrains(model, () => Train(model, 3));
        Assert.NotEqual(before, Codebook(model));
    }

    [Fact]
    [Trait("category", "unit")]
    public void A_batch_gets_the_forecast_of_each_window_alone()
        => NetworkFaultChecks.AssertBatchEqualsRows(Model().Predict, Rows(3, 0, Context, 1), 1e-7);

    [Fact]
    [Trait("category", "unit")]
    public void The_forecast_depends_on_the_order_of_the_values()
    {
        var model = Model();
        double[] window = Rows(1, 0, Context).ToArray();
        var forward = new Tensor<double>(new[] { 1, Context, 1 }, new Vector<double>(window));
        var backward = new Tensor<double>(new[] { 1, Context, 1 }, new Vector<double>(Enumerable.Reverse(window).ToArray()));
        double[] a = model.Predict(forward).ToArray(), b = model.Predict(backward).ToArray();
        Assert.Contains(Enumerable.Range(0, Horizon), i => Math.Abs(a[i] - b[i]) > 1e-6);
    }

    [Fact]
    [Trait("category", "unit")]
    public void The_same_seed_trains_the_same_model_and_a_saved_model_reopens_identically()
    {
        var first = Model();
        var second = Model();
        Train(first, 3);
        Train(second, 3);
        var window = Rows(2, 0, Context, 1);
        NetworkFaultChecks.AssertClose(first.Predict(window).ToArray(), second.Predict(window).ToArray(), 1e-9, "same seed");
        NetworkFaultChecks.AssertReopensIdentically(first, Model(), window);
    }

    [Fact]
    [Trait("category", "unit")]
    public void Every_token_becomes_the_nearest_entry_of_its_codebook()
    {
        const int tokens = 6, books = 2, entries = 8, width = 4;
        var model = new TOTEM<double>(
            new NeuralNetworkArchitecture<double>(InputType.OneDimensional, NeuralNetworkTaskType.Regression,
                NetworkComplexity.Simple, inputSize: Context, outputSize: Horizon),
            new TOTEMOptions<double>
            {
                ContextLength = Context, ForecastHorizon = Horizon, HiddenDimension = 8, NumLayers = 1, NumHeads = 2,
                CodebookSize = entries, CodebookDimension = width, NumCodebooks = books, DropoutRate = 0, Seed = 5,
            });
        double[] book = Codebook(model);
        double[] encoded = Enumerable.Range(0, tokens * books * width).Select(i => Math.Sin(1.7 * i)).ToArray();
        var lookup = typeof(TOTEM<double>).GetMethod("NearestCodes", BindingFlags.NonPublic | BindingFlags.Instance)
            ?? throw new MissingMethodException("NearestCodes");
        double[] codes = Assert.IsType<Tensor<double>>(lookup.Invoke(model,
            new object[] { new Tensor<double>(new[] { 1, tokens, books * width }, new Vector<double>(encoded)) })).ToArray();

        for (int part = 0; part < tokens * books; part++)
        {
            double[] token = encoded.Skip(part * width).Take(width).ToArray();
            double[] nearest = Enumerable.Range(0, entries)
                .Select(e => book.Skip((((part % books) * entries) + e) * width).Take(width).ToArray())
                .OrderBy(entry => entry.Zip(token, (a, b) => (a - b) * (a - b)).Sum()).First();
            for (int i = 0; i < width; i++) Assert.Equal(nearest[i], codes[(part * width) + i], 12);
        }
    }

#if NET
    [Fact]
    [Trait("category", "unit")]
    public void Looking_up_the_codes_of_a_default_batch_needs_no_table_of_all_differences()
    {
        // 32 windows of 512 values give 4,096 tokens. With 256 entries of 64 numbers the differences alone took 268 MB as floats.
        var model = new TOTEM<float>(
            new NeuralNetworkArchitecture<float>(InputType.OneDimensional, NeuralNetworkTaskType.Regression,
                NetworkComplexity.Simple, inputSize: 512, outputSize: 96),
            new TOTEMOptions<float> { Seed = 5 });
        var lookup = typeof(TOTEM<float>).GetMethod("NearestCodes", BindingFlags.NonPublic | BindingFlags.Instance)
            ?? throw new MissingMethodException("NearestCodes");
        var encoded = new Tensor<float>(new[] { 32, 128, 64 },
            new Vector<float>(Enumerable.Range(0, 32 * 128 * 64).Select(i => (float)Math.Sin(1.7 * i)).ToArray()));

        long before = GC.GetTotalAllocatedBytes(precise: true);
        lookup.Invoke(model, new object[] { encoded });
        long allocated = GC.GetTotalAllocatedBytes(precise: true) - before;

        Assert.True(allocated < 100_000_000, $"The lookup allocated {allocated / 1_000_000} MB.");
    }
#endif
}
