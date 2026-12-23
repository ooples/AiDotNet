using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;
using AiDotNet.Enums;
using AiDotNet.Finance.Forecasting.Transformers;
using AiDotNet.Interfaces;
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
/// TimesNet against the official code (tools/reference-data/timesnet_reference.py): with the same weights, the same forecast
/// and loss, the same gradients, and the same weights after one Adam step.
/// </summary>
public class TimesNetPaperTests
{
    private const int Batch = 2;
    private const double Tolerance = 1e-9;

    public static IEnumerable<object[]> Cases() => new[]
    {
        new object[] { "official" }, new object[] { "covariates" }, new object[] { "six_kernels" },
        new object[] { "one_variable_one_period" }, new object[] { "without_window_norm" },
    };

    private static JsonElement Fixture(string name)
    {
        string path = Path.Combine(AppContext.BaseDirectory, "UnitTests", "Finance", "ReferenceData", "timesnet_reference.json");
        return JsonDocument.Parse(File.ReadAllText(path)).RootElement.GetProperty(name);
    }

    private static double[] Values(JsonElement e) => e.EnumerateArray().Select(v => v.GetDouble()).ToArray();

    private static TimesNetOptions<double> Options(JsonElement fixture)
    {
        var o = fixture.GetProperty("options");
        int I(string name) => o.GetProperty(name).GetInt32();
        return new TimesNetOptions<double>
        {
            SequenceLength = I("seq_len"), PredictionHorizon = I("pred_len"), NumFeatures = I("variables"), NumCovariates = I("covariates"),
            ModelDimension = I("d_model"), FeedForwardDimension = I("d_ff"), NumLayers = I("e_layers"), TopK = I("top_k"),
            ConvKernelSize = 2 * I("num_kernels") - 1, UseInstanceNormalization = o.GetProperty("use_norm").GetBoolean(), Dropout = 0,
        };
    }

    private static TimesNet<double> Create(
        TimesNetOptions<double> options, IGradientBasedOptimizer<double, Tensor<double>, Tensor<double>>? optimizer = null,
        List<ILayer<double>>? layers = null)
        => new(new NeuralNetworkArchitecture<double>(
            InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: options.NumFeatures,
            outputSize: options.NumFeatures, layers: layers), options, optimizer);

    /// <summary>Each weight under its official name, in PyTorch's order, with a way to set it.</summary>
    private static IEnumerable<(string Name, Func<double[]> Get, Action<double[]> Set)> Parameters(TimesNet<double> model)
    {
        int block = 0, dense = 0;
        foreach (var layer in model.Layers)
        {
            switch (layer)
            {
                case TimesNetEmbeddingLayer<double> embedding:
                    foreach (var part in embedding.NamedTensors().Select(p => p.Name).ToList())
                    {
                        Tensor<double> Weight() => embedding.NamedTensors().Single(p => p.Name == part).Tensor;
                        int lags = part.StartsWith("value", StringComparison.Ordinal) ? 3 : 1;
                        yield return ("enc_embedding." + part, () => TorchOrder(Weight(), lags), values => Copy(values, Weight(), lags));
                    }

                    break;
                case TimesBlockLayer<double> times:
                    string prefix = $"model.{block++}.";
                    foreach (var part in times.NamedTensors().Select(p => p.Name).ToList())
                    {
                        Tensor<double> Weight() => times.NamedTensors().Single(p => p.Name == part).Tensor;
                        yield return (prefix + part, () => Weight().ToArray(), values => values.AsSpan().CopyTo(Weight().AsWritableSpan()));
                    }

                    break;
                case DenseLayer<double> map:
                    string name = dense++ == 0 ? "predict_linear" : "projection";
                    double[]? weight = null;
                    yield return (name + ".weight", () => TorchOrder(map.GetWeights(), 1), values => weight = values);
                    yield return (name + ".bias", () => map.GetBiases().ToArray(), bias =>
                    {
                        double[] weights = Assert.IsType<double[]>(weight);
                        TorchParameters.Linear(AiDotNetEngine.Current, map, weights.Length / bias.Length, bias.Length, weights, bias);
                    });
                    break;
                case LayerNormalizationLayer<double> norm:
                    int width = norm.GetParameters().Length / 2;
                    double[]? gain = null;
                    yield return ("layer_norm.weight", () => norm.GetParameters().ToArray().Take(width).ToArray(), values => gain = values);
                    yield return ("layer_norm.bias", () => norm.GetParameters().ToArray().Skip(width).ToArray(),
                        values => norm.SetParameters(new Vector<double>(Assert.IsType<double[]>(gain).Concat(values).ToArray())));
                    break;
                default:
                    Assert.IsType<DropoutLayer<double>>(layer);
                    break;
            }
        }
    }

    // PyTorch's weight is [out, in] or, with lags, [out, in, lag]; ours is [in * lags, out].
    private static double[] TorchOrder(Tensor<double> tensor, int lags)
    {
        int rows = tensor.Shape[0], outputs = tensor.Shape[1];
        Assert.Equal(0, rows % lags);
        var result = new double[rows * outputs];
        for (int o = 0; o < outputs; o++)
            for (int i = 0; i < rows; i++) result[o * rows + i] = tensor[i, o];
        return result;
    }

    private static void Copy(double[] values, Tensor<double> tensor, int lags)
    {
        Assert.Equal(values.Length, tensor.Length);
        int rows = tensor.Shape[0], outputs = tensor.Shape[1];
        Assert.Equal(0, rows % lags);
        for (int o = 0; o < outputs; o++)
            for (int i = 0; i < rows; i++) tensor[i, o] = values[o * rows + i];
    }

    private static void Load(TimesNet<double> model, JsonElement fixture)
    {
        var weights = fixture.GetProperty("weights");
        var parameters = Parameters(model).ToList();
        Assert.Equal(weights.EnumerateObject().Select(w => w.Name).OrderBy(n => n, StringComparer.Ordinal),
            parameters.Select(p => p.Name).OrderBy(n => n, StringComparer.Ordinal));
        foreach (var (name, _, set) in parameters) set(Values(weights.GetProperty(name)));
    }

    private static (Tensor<double> X, Tensor<double> Y) Data(JsonElement fixture, TimesNetOptions<double> o) =>
        (new Tensor<double>(new[] { Batch, o.SequenceLength, o.NumFeatures + o.NumCovariates }, new Vector<double>(Values(fixture.GetProperty("x")))),
            new Tensor<double>(new[] { Batch, o.PredictionHorizon, o.NumFeatures }, new Vector<double>(Values(fixture.GetProperty("target")))));

    private static void AssertClose(double[] expected, double[] actual, string what)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
            Assert.True(Math.Abs(expected[i] - actual[i]) <= Tolerance, $"{what}[{i}]: expected {expected[i]:R}, got {actual[i]:R}");
    }

    [Theory]
    [MemberData(nameof(Cases))]
    public void Forecast_LossAndAdamStep_MatchTheOfficialCode(string name)
    {
        var fixture = Fixture(name);
        var options = Options(fixture);
        using var model = Create(options);
        Load(model, fixture);
        var (x, y) = Data(fixture, options);

        AssertClose(Values(fixture.GetProperty("forecast")), model.Predict(x).ToArray(), "forecast");
        model.Train(x, y);

        Assert.Equal(fixture.GetProperty("loss").GetDouble(), model.GetLastLoss(), 9);
        var after = fixture.GetProperty("after_adam");
        foreach (var (part, get, _) in Parameters(model)) AssertClose(Values(after.GetProperty(part)), get(), part);
    }

    /// <summary>A plain step at rate 1 takes the gradient off each weight, so the difference is the gradient.</summary>
    [Theory]
    [MemberData(nameof(Cases))]
    public void Gradients_MatchTheOfficialCode(string name)
    {
        var fixture = Fixture(name);
        var options = Options(fixture);
        var sgd = new StochasticGradientDescentOptimizer<double, Tensor<double>, Tensor<double>>(null,
            new StochasticGradientDescentOptimizerOptions<double, Tensor<double>, Tensor<double>>
            {
                InitialLearningRate = 1, UseAdaptiveLearningRate = false, EnableGradientClipping = false,
            });
        using var model = Create(options, sgd);
        Load(model, fixture);
        var (x, y) = Data(fixture, options);
        model.Train(x, y);

        foreach (var (part, get, _) in Parameters(model))
        {
            double[] before = Values(fixture.GetProperty("weights").GetProperty(part));
            AssertClose(Values(fixture.GetProperty("gradients").GetProperty(part)), before.Zip(get(), (b, a) => b - a).ToArray(), part);
        }
    }

    [Theory]
    [MemberData(nameof(Cases))]
    public void SavingLoadingAndCloning_KeepTheForecast(string name)
    {
        var fixture = Fixture(name);
        var options = Options(fixture);
        using var model = Create(options);
        Load(model, fixture);
        var (x, y) = Data(fixture, options);
        model.Train(x, y);
        double[] expected = model.Predict(x).ToArray();

        using var loaded = Create(Options(fixture));
        loaded.Deserialize(model.Serialize());
        Assert.Equal(expected, loaded.Predict(x).ToArray());
        Assert.Equal(expected, model.Clone().Predict(x).ToArray());
    }

    [Fact]
    public void Defaults_AreThoseOfThePaper()
    {
        var options = new TimesNetOptions<double>();
        Assert.Equal((96, 96, 5, 2, 11), (options.SequenceLength, options.PredictionHorizon, options.TopK, options.NumLayers, options.ConvKernelSize));
        Assert.Equal((0.1, 1e-4, 10, 32, 0.0), (options.Dropout, options.LearningRate, options.Epochs, options.BatchSize, options.GradientClipNorm));
        Assert.True(options.UseInstanceNormalization);
        Assert.Null(options.ModelDimension);
        Assert.Null(options.FeedForwardDimension);
        Assert.Empty(options.Validate());
    }

    /// <summary>The paper's rule for the width: the next power of 2 above the variables, between 32 and 512.</summary>
    [Theory]
    [InlineData(7, 32)]
    [InlineData(32, 32)]
    [InlineData(33, 64)]
    [InlineData(321, 512)]
    [InlineData(862, 512)]
    public void AnUnsetWidth_FollowsTheNumberOfVariables(int variables, int width)
    {
        var options = new TimesNetOptions<double> { NumFeatures = variables };
        Assert.Equal(width, options.EffectiveModelDimension);
        options.ModelDimension = 48;
        Assert.Equal(48, options.EffectiveModelDimension);
    }

    [Fact]
    public void Weights_StartLikeTheOfficialOnes()
    {
        var options = new TimesNetOptions<double>
        {
            SequenceLength = 40, PredictionHorizon = 24, NumFeatures = 8, NumCovariates = 4, ModelDimension = 64, FeedForwardDimension = 48,
            NumLayers = 1, ConvKernelSize = 5, Seed = 5,
        };
        using var model = Create(options);
        void Uniform(double[] values, int inputs)
        {
            double bound = 1.0 / Math.Sqrt(inputs);
            Assert.All(values, v => Assert.InRange(v, -bound, bound));
            if (values.Length > 1000) Assert.InRange(Deviation(values) * Math.Sqrt(3.0) / bound, 0.93, 1.07);
        }

        foreach (var (name, get, _) in Parameters(model))
        {
            double[] values = get();
            if (name.StartsWith("layer_norm", StringComparison.Ordinal))
                Assert.All(values, v => Assert.Equal(name.EndsWith("weight", StringComparison.Ordinal) ? 1.0 : 0.0, v));
            else if (name.Contains("tokenConv"))
                Assert.InRange(Deviation(values) / Math.Sqrt(2.0 / (8 * 3)), 0.93, 1.07);
            else if (name.StartsWith("enc_embedding", StringComparison.Ordinal)) Uniform(values, 4);
            else if (name.StartsWith("predict_linear", StringComparison.Ordinal)) Uniform(values, 40);
            else if (name.StartsWith("projection", StringComparison.Ordinal)) Uniform(values, 64);
            else if (name.EndsWith("bias", StringComparison.Ordinal)) Assert.All(values, v => Assert.Equal(0.0, v));
            else
            {
                int outputs = name.Contains("conv.0") ? 48 : 64, size = 2 * int.Parse(name.Split('.')[5]) + 1;
                Assert.InRange(Deviation(values) / Math.Sqrt(2.0 / (outputs * size * size)), 0.93, 1.07);
            }
        }

        using var same = Create(options);
        Assert.Equal(model.GetParameters().ToArray(), same.GetParameters().ToArray());
    }

    private static double Deviation(double[] values) => Math.Sqrt(values.Average(v => v * v));

    private static TimesNetOptions<double> Small(double dropout = 0) => new()
    {
        SequenceLength = 12, PredictionHorizon = 5, NumFeatures = 3, ModelDimension = 8, FeedForwardDimension = 6, NumLayers = 1, TopK = 2,
        ConvKernelSize = 3, Dropout = dropout, Seed = 3,
    };

    private static Tensor<double> Window(int columns, int seed = 1)
    {
        var random = new Random(seed);
        return new Tensor<double>(new[] { Batch, 12, columns },
            new Vector<double>(Enumerable.Range(0, Batch * 12 * columns).Select(_ => random.NextDouble() * 4 - 1).ToArray()));
    }

    [Fact]
    public void Dropout_ActsInTrainingOnly()
    {
        var x = Window(3);
        var y = new Tensor<double>(new[] { Batch, 5, 3 });
        (double[] Forecast, double Loss) Run(double dropout)
        {
            using var model = Create(Small(dropout));
            double[] forecast = model.Predict(x).ToArray();
            model.Train(x, y);
            return (forecast, model.GetLastLoss());
        }

        var without = Run(0);
        var with = Run(0.5);
        Assert.Equal(without.Forecast, with.Forecast);
        Assert.NotEqual(without.Loss, with.Loss);
    }

    [Fact]
    public void Covariates_InformTheForecast_AndMustBeThere()
    {
        var options = Small();
        options.NumCovariates = 2;
        using var model = Create(options);
        var x = Window(5);
        var forecast = model.Predict(x);
        Assert.Equal(new[] { Batch, 5, 3 }, forecast.Shape.ToArray());

        var changed = x.Clone();
        for (int b = 0; b < Batch; b++) changed[b, 7, 4] += 1;
        Assert.NotEqual(forecast.ToArray(), model.Predict(changed).ToArray());
        Assert.Equal(new[] { 0, 12, 5 }, model.GetInputShapeConstraint().ExactAxisSizes);
        Assert.ThrowsAny<ArgumentException>(() => model.Predict(Window(3)));
        Assert.Throws<NotSupportedException>(() => model.AutoregressiveForecast(x, 6));
    }

    /// <summary>A constant series has no period at all; its forecast and its training step stay finite.</summary>
    [Fact]
    public void AConstantSeries_TrainsWithoutNaN()
    {
        using var model = Create(Small());
        var x = Tensor<double>.CreateDefault(new[] { Batch, 12, 3 }, 4.0);
        var y = Tensor<double>.CreateDefault(new[] { Batch, 5, 3 }, 4.0);
        model.Train(x, y);
        Assert.All(model.GetParameters().ToArray(), v => Assert.False(double.IsNaN(v) || double.IsInfinity(v)));
        Assert.All(model.Predict(x).ToArray(), v => Assert.False(double.IsNaN(v) || double.IsInfinity(v)));
    }

    /// <summary>Layers of the architecture replace the network and run one after another; the last steps are the forecast.</summary>
    [Fact]
    public void CustomLayers_ReplaceTheNetwork()
    {
        var options = Small();
        options.UseInstanceNormalization = false;
        var map = new DenseLayer<double>(3, activationFunction: null);
        using var model = Create(options, layers: new List<ILayer<double>> { map });
        var x = Window(3);
        var forecast = model.Predict(x);
        var weights = map.GetWeights();
        double expected = map.GetBiases()[2] + Enumerable.Range(0, 3).Sum(v => x[1, 11, v] * weights[v, 2]);
        Assert.Equal(new[] { Batch, 5, 3 }, forecast.Shape.ToArray());
        Assert.Equal(expected, forecast[1, 4, 2], 9);
    }

    [Fact]
    public void TheDefaultsOfOlderVersions_CanBeSet()
    {
        using var model = Create(new TimesNetOptions<double>
        {
            ConvKernelSize = 3, PredictionHorizon = 24, ModelDimension = 64, FeedForwardDimension = 128, Seed = 1,
        });

        Assert.Equal(new[] { 1, 24, 7 }, model.Predict(new Tensor<double>(new[] { 1, 96, 7 })).Shape.ToArray());
        // The kernels 1 and 3 of two blocks, each block from 64 channels to 128 and back.
        var kernels = Parameters(model).Where(p => p.Name.Contains("kernels") && p.Name.EndsWith("weight", StringComparison.Ordinal))
            .Select(p => p.Get().Length).ToArray();
        Assert.Equal(new[] { 64 * 128, 64 * 128 * 9 }, kernels.Distinct().OrderBy(n => n).ToArray());
        Assert.Equal(8, kernels.Length);
    }

    [Fact]
    public void WrongOptions_AreRejected()
    {
        void Rejects(Action<TimesNetOptions<double>> change)
        {
            var options = Small();
            change(options);
            Assert.Throws<ArgumentException>(() => Create(options));
        }

        Rejects(o => o.TopK = 9);
        Rejects(o => o.ConvKernelSize = 4);
        Rejects(o => o.ModelDimension = 0);
        Rejects(o => o.FeedForwardDimension = 0);
        Rejects(o => o.NumCovariates = -1);
        Rejects(o => o.BatchSize = 0);
        Rejects(o => o.Dropout = double.NaN);
        Rejects(o => o.GradientClipNorm = double.NaN);
        Rejects(o => o.GradientClipNorm = -1);
    }
}
