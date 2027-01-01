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
    public void Activations_are_those_of_the_forecast()
    {
        // The layers are not a chain: the series goes in channel first, the residual blocks add, and the tokens are
        // flattened for the head. Inspection feeding them one after another broke on the first convolution.
        var model = Model();
        var window = Rows(1, 0, Context, 1);
        var forecast = model.Predict(window).ToArray();
        var activations = model.GetNamedLayerActivations(window);
        Assert.NotEmpty(activations);
        Assert.All(activations.Values, a => Assert.All(a.ToArray(), v => Assert.False(double.IsNaN(v) || double.IsInfinity(v))));
        Assert.Equal(Horizon, forecast.Length);
    }

    [Fact]
    [Trait("category", "unit")]
    public void Layers_of_the_public_factory_forecast_the_horizon()
    {
        // The public factory's layers, given through the architecture, are bound by role like TOTEM's own: one window
        // gives Horizon values, not one per step of each token.
        var architecture = new NeuralNetworkArchitecture<double>(InputType.OneDimensional, NeuralNetworkTaskType.Regression,
            NetworkComplexity.Simple, inputSize: Context, outputSize: Horizon);
        var layers = AiDotNet.Helpers.LayerHelper<double>.CreateDefaultTOTEMLayers(architecture, contextLength: Context,
            forecastHorizon: Horizon, hiddenDimension: 8, numLayers: 1, numHeads: 2, codebookDimension: 4, dropout: 0).ToList();
        var model = new TOTEM<double>(
            new NeuralNetworkArchitecture<double>(InputType.OneDimensional, NeuralNetworkTaskType.Regression,
                NetworkComplexity.Simple, inputSize: Context, outputSize: Horizon, layers: layers),
            new TOTEMOptions<double>
            {
                ContextLength = Context, ForecastHorizon = Horizon, HiddenDimension = 8, NumLayers = 1, NumHeads = 2,
                CodebookSize = 8, CodebookDimension = 4, NumCodebooks = 1, DropoutRate = 0, LearningRate = 0.01, Seed = 5,
            });
        Assert.Equal(Horizon, model.Predict(Rows(1, 0, Context, 1)).Length);
        Assert.Equal(Horizon * 2, model.Predict(Rows(2, 0, Context, 1)).Length);
    }
}
