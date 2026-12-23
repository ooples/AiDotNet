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
/// iTransformer against the official code (tools/reference-data/itransformer_reference.py): with the same weights, the
/// same forecast and loss, the same gradients, and the same weights after one Adam step. "pre_norm" and "no_attention"
/// are options the official code does not have; the script derives them from its block.
/// </summary>
public class ITransformerPaperTests
{
    private const int Batch = 2;
    private const double Tolerance = 1e-9;

    public static IEnumerable<object[]> Cases() => new[]
    {
        new object[] { "official" }, new object[] { "covariates_relu" }, new object[] { "without_window_norm" },
        new object[] { "one_variable" }, new object[] { "pre_norm" }, new object[] { "no_attention" },
    };

    private static JsonElement Fixture(string name)
    {
        string path = Path.Combine(AppContext.BaseDirectory, "UnitTests", "Finance", "ReferenceData", "itransformer_reference.json");
        return JsonDocument.Parse(File.ReadAllText(path)).RootElement.GetProperty(name);
    }

    private static double[] Values(JsonElement e) => e.EnumerateArray().Select(v => v.GetDouble()).ToArray();

    private static ITransformerOptions<double> Options(JsonElement fixture)
    {
        var o = fixture.GetProperty("options");
        int I(string name) => o.GetProperty(name).GetInt32();
        string block = o.GetProperty("block").GetString() ?? string.Empty;
        return new ITransformerOptions<double>
        {
            SequenceLength = I("seq_len"), PredictionHorizon = I("pred_len"), NumFeatures = I("variables"), NumCovariates = I("covariates"),
            ModelDimension = I("d_model"), NumHeads = I("n_heads"), FeedForwardDimension = I("d_ff"), NumLayers = I("e_layers"),
            FeedForwardActivation = o.GetProperty("activation").GetString() == "relu" ? ActivationFunction.ReLU : ActivationFunction.GELU,
            UseInstanceNormalization = o.GetProperty("use_norm").GetBoolean(), UsePreNorm = block == "pre_norm",
            UseChannelAttention = block != "no_attention", Dropout = 0,
        };
    }

    private static ITransformer<double> Create(
        ITransformerOptions<double> options, IGradientBasedOptimizer<double, Tensor<double>, Tensor<double>>? optimizer = null,
        List<ILayer<double>>? layers = null)
        => new(new NeuralNetworkArchitecture<double>(
            InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: options.SequenceLength,
            outputSize: options.PredictionHorizon, layers: layers), optimizer, options: options);

    /// <summary>Each weight under its official name, in PyTorch's order, with a way to set it.</summary>
    private static IEnumerable<(string Name, Func<double[]> Get, Action<double[]> Set)> Parameters(ITransformer<double> model)
    {
        int block = 0, dense = 0;
        foreach (var layer in model.Layers)
        {
            switch (layer)
            {
                case DenseLayer<double> map:
                    string name = dense++ == 0 ? "enc_embedding.value_embedding" : "projector";
                    double[]? weight = null;
                    yield return (name + ".weight", () => TorchOrder(map.GetWeights()), values => weight = values);
                    yield return (name + ".bias", () => map.GetBiases().ToArray(), bias =>
                    {
                        double[] weights = Assert.IsType<double[]>(weight);
                        TorchParameters.Linear(AiDotNetEngine.Current, map, weights.Length / bias.Length, bias.Length, weights, bias);
                    });
                    break;
                case ITransformerEncoderLayer<double> encoder:
                    string prefix = $"encoder.attn_layers.{block++}.";
                    int count = encoder.NamedTensors().Count();
                    for (int i = 0; i < count; i++)
                    {
                        int index = i;
                        yield return (prefix + encoder.NamedTensors().ElementAt(index).Name,
                            () => TorchOrder(encoder.NamedTensors().ElementAt(index).Tensor),
                            values => Copy(values, encoder.NamedTensors().ElementAt(index).Tensor));
                    }

                    break;
                case LayerNormalizationLayer<double> norm:
                    int width = norm.GetParameters().Length / 2;
                    double[]? gain = null;
                    yield return ("encoder.norm.weight", () => norm.GetParameters().ToArray().Take(width).ToArray(), values => gain = values);
                    yield return ("encoder.norm.bias", () => norm.GetParameters().ToArray().Skip(width).ToArray(),
                        values => norm.SetParameters(new Vector<double>(Assert.IsType<double[]>(gain).Concat(values).ToArray())));
                    break;
                default:
                    Assert.IsType<DropoutLayer<double>>(layer);
                    break;
            }
        }
    }

    // PyTorch's weight is [out, in]; ours is [in, out].
    private static double[] TorchOrder(Tensor<double> tensor)
    {
        if (tensor.Rank == 1) return tensor.ToArray();
        int inputs = tensor.Shape[0], outputs = tensor.Shape[1];
        var result = new double[inputs * outputs];
        for (int o = 0; o < outputs; o++)
            for (int i = 0; i < inputs; i++) result[o * inputs + i] = tensor[i, o];
        return result;
    }

    private static void Copy(double[] values, Tensor<double> tensor)
    {
        Assert.Equal(values.Length, tensor.Length);
        if (tensor.Rank == 1)
        {
            for (int i = 0; i < values.Length; i++) tensor[i] = values[i];
            return;
        }

        int inputs = tensor.Shape[0], outputs = tensor.Shape[1];
        for (int o = 0; o < outputs; o++)
            for (int i = 0; i < inputs; i++) tensor[i, o] = values[o * inputs + i];
    }

    private static void Load(ITransformer<double> model, JsonElement fixture)
    {
        var weights = fixture.GetProperty("weights");
        var parameters = Parameters(model).ToList();
        Assert.Equal(weights.EnumerateObject().Select(w => w.Name).OrderBy(n => n, StringComparer.Ordinal),
            parameters.Select(p => p.Name).OrderBy(n => n, StringComparer.Ordinal));
        foreach (var (name, _, set) in parameters) set(Values(weights.GetProperty(name)));
    }

    private static (Tensor<double> X, Tensor<double> Y) Data(JsonElement fixture, ITransformerOptions<double> o) =>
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
    public void Defaults_AreThoseOfTheOfficialCode()
    {
        var options = new ITransformerOptions<double>();
        Assert.Equal((96, 96, 512, 8, 2, 2048), (options.SequenceLength, options.PredictionHorizon, options.ModelDimension,
            options.NumHeads, options.NumLayers, options.FeedForwardDimension));
        Assert.Equal((0.1, null, 1e-4, 10, 32, 0.0), (options.Dropout, options.AttentionDropout, options.LearningRate, options.Epochs,
            options.BatchSize, options.GradientClipNorm));
        Assert.True(options.UseInstanceNormalization && options.UseChannelAttention && !options.UsePreNorm);
        Assert.Equal(ActivationFunction.GELU, options.FeedForwardActivation);
        Assert.Empty(options.Validate());
    }

    /// <summary>Linear maps start uniform in ±1/√inputs, normalizations at 1 and 0, and a seed fixes them.</summary>
    [Fact]
    public void Weights_StartLikeTheOfficialOnes()
    {
        var options = new ITransformerOptions<double>
        {
            SequenceLength = 40, PredictionHorizon = 24, NumFeatures = 3, ModelDimension = 64, NumHeads = 4, FeedForwardDimension = 128,
            NumLayers = 1, Seed = 5,
        };
        using var model = Create(options);
        foreach (var (name, get, _) in Parameters(model))
        {
            double[] values = get();
            if (name.Contains("norm"))
            {
                Assert.All(values, v => Assert.Equal(name.EndsWith("weight", StringComparison.Ordinal) ? 1.0 : 0.0, v));
                continue;
            }

            int inputs = name.StartsWith("enc_embedding", StringComparison.Ordinal) ? 40 : name.Contains("conv2") ? 128 : 64;
            double bound = 1.0 / Math.Sqrt(inputs);
            Assert.All(values, v => Assert.InRange(v, -bound, bound));

            // Uniform in ±b has the standard deviation b/√3.
            if (values.Length < 1000) continue;
            Assert.InRange(Math.Sqrt(values.Average(v => v * v)) * Math.Sqrt(3.0) / bound, 0.93, 1.07);
        }
    }

    private static ITransformerOptions<double> Small(double dropout = 0, double? attentionDropout = null) => new()
    {
        SequenceLength = 8, PredictionHorizon = 5, NumFeatures = 3, ModelDimension = 8, NumHeads = 2, FeedForwardDimension = 12,
        NumLayers = 1, Dropout = dropout, AttentionDropout = attentionDropout, Seed = 3,
    };

    private static Tensor<double> Window(int columns, int seed = 1)
    {
        var random = new Random(seed);
        return new Tensor<double>(new[] { Batch, 8, columns },
            new Vector<double>(Enumerable.Range(0, Batch * 8 * columns).Select(_ => random.NextDouble() * 4 - 1).ToArray()));
    }

    /// <summary>Each dropout acts in training only, and the attention's follows the general one when it is not set.</summary>
    [Fact]
    public void Dropouts_ActInTrainingOnly()
    {
        var x = Window(3);
        var y = new Tensor<double>(new[] { Batch, 5, 3 });
        double Loss(ITransformerOptions<double> options)
        {
            using var model = Create(options);
            model.Train(x, y);
            return model.GetLastLoss();
        }

        double[] Forecast(ITransformerOptions<double> options)
        {
            using var model = Create(options);
            return model.Predict(x).ToArray();
        }

        double without = Loss(Small());
        Assert.NotEqual(without, Loss(Small(attentionDropout: 0.5)));
        Assert.NotEqual(without, Loss(Small(dropout: 0.5, attentionDropout: 0)));
        Assert.Equal(Loss(Small(dropout: 0.5)), Loss(Small(dropout: 0.5, attentionDropout: 0.5)));
        Assert.Equal(Forecast(Small()), Forecast(Small(attentionDropout: 0.5)));
        Assert.Equal(Forecast(Small()), Forecast(Small(dropout: 0.5)));
    }

    /// <summary>Without attention between the variables, a variable's forecast depends on its own history alone.</summary>
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void ChannelAttention_LetsAVariableReadTheOthers(bool attention)
    {
        var options = Small();
        options.UseChannelAttention = attention;
        using var model = Create(options);
        var x = Window(3);
        var changed = x.Clone();
        for (int b = 0; b < Batch; b++)
            for (int t = 0; t < 8; t++) changed[b, t, 2] = Math.Sin(t * 1.7);

        double[] First(Tensor<double> forecast) => Enumerable.Range(0, Batch * 5).Select(i => forecast[i / 5, i % 5, 0]).ToArray();
        if (attention) Assert.NotEqual(First(model.Predict(x)), First(model.Predict(changed)));
        else AssertClose(First(model.Predict(x)), First(model.Predict(changed)), "the first variable's forecast");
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
        Assert.Equal(new[] { 0, 8, 5 }, model.GetInputShapeConstraint().ExactAxisSizes);
        Assert.ThrowsAny<ArgumentException>(() => model.Predict(Window(3)));
        Assert.Throws<NotSupportedException>(() => model.AutoregressiveForecast(x, 6));
    }

    /// <summary>Layers of the architecture replace the network: a linear map of the history alone is a linear forecaster.</summary>
    [Fact]
    public void CustomLayers_ReplaceTheNetwork()
    {
        var options = Small();
        options.UseInstanceNormalization = false;
        var map = new DenseLayer<double>(5, activationFunction: null);
        using var model = Create(options, layers: new List<ILayer<double>> { map });
        var x = Window(3);
        var forecast = model.Predict(x);
        var weights = map.GetWeights();
        var biases = map.GetBiases();
        double expected = biases[4] + Enumerable.Range(0, 8).Sum(t => x[1, t, 2] * weights[t, 4]);
        Assert.Equal(expected, forecast[1, 4, 2], 9);
    }

    [Fact]
    public void WrongOptions_AreRejected()
    {
        void Rejects(Action<ITransformerOptions<double>> change)
        {
            var options = Small();
            change(options);
            Assert.Throws<ArgumentException>(() => Create(options));
        }

        Rejects(o => o.NumHeads = 3);
        Rejects(o => o.NumCovariates = -1);
        Rejects(o => o.AttentionDropout = 1);
        Rejects(o => o.Epochs = 0);
        Rejects(o => o.GradientClipNorm = double.NaN);
        Rejects(o => o.FeedForwardActivation = ActivationFunction.Tanh);
    }
}
