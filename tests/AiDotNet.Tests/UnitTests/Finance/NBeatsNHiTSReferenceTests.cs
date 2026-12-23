using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;
using AiDotNet.Enums;
using AiDotNet.Finance.Base;
using AiDotNet.Finance.Forecasting.Neural;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.TextToSpeech.CodecBased;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Finance;

/// <summary>
/// N-BEATS and N-HiTS against PyTorch (tools/reference-data/nbeats_nhits_reference.py): with the same weights, the same
/// forecast and loss, the same gradients, and the same weights after one Adam step.
/// </summary>
public class NBeatsNHiTSReferenceTests
{
    private const int Batch = 2;
    private const double Tolerance = 1e-9;

    public static IEnumerable<object[]> Cases() => new[]
    {
        new object[] { "nbeats_generic" }, new object[] { "nbeats_generic_shared" },
        new object[] { "nbeats_interpretable" }, new object[] { "nbeats_interpretable_shared" },
        new object[] { "nhits_uneven_window" }, new object[] { "nhits_long_kernel" },
        new object[] { "nhits_downsampling" },
    };

    private static JsonElement Fixture(string name)
    {
        string path = Path.Combine(AppContext.BaseDirectory, "UnitTests", "Finance", "ReferenceData", "nbeats_nhits_reference.json");
        return JsonDocument.Parse(File.ReadAllText(path)).RootElement.GetProperty(name);
    }

    private static double[] Values(JsonElement e) => e.EnumerateArray().Select(v => v.GetDouble()).ToArray();

    private static ForecastingModelBase<double> Create(
        JsonElement fixture, IGradientBasedOptimizer<double, Tensor<double>, Tensor<double>>? optimizer = null,
        List<ILayer<double>>? layers = null)
    {
        var o = fixture.GetProperty("options");
        int I(string name) => o.GetProperty(name).GetInt32();
        var architecture = new NeuralNetworkArchitecture<double>(
            InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: 1, outputSize: I("horizon"), layers: layers);
        var loss = new MeanAbsoluteErrorLoss<double>();
        if (o.GetProperty("kind").GetString() == "nbeats")
        {
            return new NBEATSFinance<double>(architecture, new NBEATSModelOptions<double>
            {
                LookbackWindow = I("lookback"), ForecastHorizon = I("horizon"), NumStacks = I("stacks"), NumBlocksPerStack = I("blocks"),
                HiddenLayerSize = 6, NumHiddenLayers = 2, UseInterpretableBasis = o.GetProperty("interpretable").GetBoolean(),
                ShareWeightsInStack = o.GetProperty("share").GetBoolean(), PolynomialDegree = I("degree"), Harmonics = I("harmonics"),
                GradientClipNorm = 0, LossFunction = loss,
            }, optimizer);
        }

        TEnum[] Modes<TEnum>(string name) where TEnum : struct
            => o.GetProperty(name).EnumerateArray().Select(m => (TEnum)Enum.Parse(typeof(TEnum), m.GetString() ?? string.Empty)).ToArray();
        int[] kernels = o.GetProperty("kernels").EnumerateArray().Select(k => k.GetInt32()).ToArray();
        return new NHiTSFinance<double>(architecture, new NHiTSOptions<double>
        {
            LookbackWindow = I("lookback"), ForecastHorizon = I("horizon"), NumStacks = kernels.Length, NumBlocksPerStack = I("blocks"),
            HiddenLayerSize = 6, NumHiddenLayers = 2, DropoutRate = 0, PoolingKernelSizes = kernels,
            FrequencyDownsampling = o.TryGetProperty("downsampling", out var d) ? d.EnumerateArray().Select(k => k.GetInt32()).ToArray() : null,
            PoolingModes = Modes<NHiTSPoolingMode>("pooling"), InterpolationModes = Modes<NHiTSInterpolationMode>("interpolation"),
            LossFunction = loss,
        }, optimizer);
    }

    /// <summary>The PyTorch name of each layer, in the order the model holds them: a block is two hidden layers and two heads.</summary>
    private static IEnumerable<(DenseLayer<double> Layer, string Name)> Named(ForecastingModelBase<double> model)
    {
        string[] parts = { "hidden.0", "hidden.1", "backcast", "forecast" };
        return model.Layers.Select((layer, i) => (Assert.IsType<DenseLayer<double>>(layer), $"blocks.{i / 4}.{parts[i % 4]}"));
    }

    private static void Load(ForecastingModelBase<double> model, JsonElement fixture)
    {
        var weights = fixture.GetProperty("weights");
        Assert.Equal(weights.EnumerateObject().Count(), 2 * model.Layers.Count);
        foreach (var (layer, name) in Named(model))
        {
            double[] weight = Values(weights.GetProperty(name + ".weight")), bias = Values(weights.GetProperty(name + ".bias"));
            TorchParameters.Linear(AiDotNetEngine.Current, layer, weight.Length / bias.Length, bias.Length, weight, bias);
        }
    }

    private static (Tensor<double> X, Tensor<double> Y) Data(JsonElement fixture)
    {
        double[] x = Values(fixture.GetProperty("x")), y = Values(fixture.GetProperty("target"));
        return (new Tensor<double>(new[] { Batch, x.Length / Batch }, new Vector<double>(x)),
            new Tensor<double>(new[] { Batch, y.Length / Batch }, new Vector<double>(y)));
    }

    // PyTorch's weight is [out, in]; ours is [in, out].
    private static double[] TorchOrder(Tensor<double> weight)
    {
        int inputs = weight.Shape[0], outputs = weight.Shape[1];
        var result = new double[inputs * outputs];
        for (int o = 0; o < outputs; o++)
            for (int i = 0; i < inputs; i++) result[o * inputs + i] = weight[i, o];
        return result;
    }

    private static void AssertClose(double[] expected, double[] actual, string what)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
            Assert.True(Math.Abs(expected[i] - actual[i]) <= Tolerance, $"{what}[{i}]: expected {expected[i]:R}, got {actual[i]:R}");
    }

    [Theory]
    [MemberData(nameof(Cases))]
    public void Forecast_LossAndAdamStep_MatchPyTorch(string name)
    {
        var fixture = Fixture(name);
        using var model = Create(fixture);
        Load(model, fixture);
        var (x, y) = Data(fixture);

        AssertClose(Values(fixture.GetProperty("forecast")), model.Predict(x).ToArray(), "forecast");
        model.Train(x, y);

        Assert.Equal(fixture.GetProperty("loss").GetDouble(), model.GetFinancialMetrics()["LastLoss"], 9);
        var after = fixture.GetProperty("after_adam");
        foreach (var (layer, part) in Named(model))
        {
            AssertClose(Values(after.GetProperty(part + ".weight")), TorchOrder(layer.GetWeights()), part + ".weight");
            AssertClose(Values(after.GetProperty(part + ".bias")), layer.GetBiases().ToArray(), part + ".bias");
        }
    }

    /// <summary>A plain step at rate 1 takes the gradient off each weight, so the difference is the gradient.</summary>
    [Theory]
    [MemberData(nameof(Cases))]
    public void Gradients_MatchPyTorch(string name)
    {
        var fixture = Fixture(name);
        var sgd = new StochasticGradientDescentOptimizer<double, Tensor<double>, Tensor<double>>(null,
            new StochasticGradientDescentOptimizerOptions<double, Tensor<double>, Tensor<double>>
            {
                InitialLearningRate = 1, UseAdaptiveLearningRate = false, EnableGradientClipping = false,
            });
        using var model = Create(fixture, sgd);
        Load(model, fixture);
        var (x, y) = Data(fixture);
        model.Train(x, y);

        var weights = fixture.GetProperty("weights");
        var gradients = fixture.GetProperty("gradients");
        void Check(string parameter, double[] now)
        {
            double[] before = Values(weights.GetProperty(parameter));
            double[] expected = gradients.TryGetProperty(parameter, out var g) ? Values(g) : new double[before.Length];
            AssertClose(expected, before.Zip(now, (b, a) => b - a).ToArray(), parameter);
        }

        foreach (var (layer, part) in Named(model))
        {
            Check(part + ".weight", TorchOrder(layer.GetWeights()));
            Check(part + ".bias", layer.GetBiases().ToArray());
        }
    }

    [Theory]
    [MemberData(nameof(Cases))]
    public void SavingLoadingAndCloning_KeepTheForecast(string name)
    {
        var fixture = Fixture(name);
        using var model = Create(fixture);
        Load(model, fixture);
        var (x, y) = Data(fixture);
        model.Train(x, y);
        double[] expected = model.Predict(x).ToArray();

        using var loaded = Create(fixture);
        loaded.Deserialize(model.Serialize());
        Assert.Equal(expected, loaded.Predict(x).ToArray());
        Assert.Equal(expected, model.Clone().Predict(x).ToArray());

        // A loaded model that shared its blocks still has each one once.
        int weights = fixture.GetProperty("weights").EnumerateObject().Sum(w => w.Value.GetArrayLength());
        Assert.Equal(weights, loaded.GetParameters().Length);
    }

    /// <summary>The reference network has no layer after the sum; custom layers may add one.</summary>
    [Theory]
    [InlineData("nbeats_generic")]
    [InlineData("nhits_uneven_window")]
    public void CustomLayers_RunInTheBlocks_AndMustFitThem(string name)
    {
        var fixture = Fixture(name);
        int horizon = fixture.GetProperty("options").GetProperty("horizon").GetInt32();
        var (x, _) = Data(fixture);
        List<ILayer<double>> Layers()
        {
            using var standard = Create(fixture);
            return standard.Layers.Select((layer, i) => (ILayer<double>)new DenseLayer<double>(
                Assert.IsType<DenseLayer<double>>(layer).GetBiases().Length,
                activationFunction: i % 4 < 2 ? new AiDotNet.ActivationFunctions.ReLUActivation<double>() : null)).ToList();
        }

        using var custom = Create(fixture, layers: Layers());
        custom.Predict(x);
        Load(custom, fixture);
        AssertClose(Values(fixture.GetProperty("forecast")), custom.Predict(x).ToArray(), "forecast");

        var extra = Layers();
        extra.Add(new DenseLayer<double>(horizon, activationFunction: null));
        using var projected = Create(fixture, layers: extra);
        Assert.NotEqual(custom.Predict(x).ToArray(), projected.Predict(x).ToArray());
        Assert.Equal(Batch * horizon, projected.Predict(x).Length);

        Assert.Throws<ArgumentException>(() => Create(fixture, layers: Layers().Take(5).ToList()));
    }
}
