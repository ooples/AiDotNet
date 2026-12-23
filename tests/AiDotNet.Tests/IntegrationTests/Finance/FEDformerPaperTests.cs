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
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.Finance;

/// <summary>
/// FEDformer against the official code (tools/reference-data/fedformer_paper_reference.py), Fourier and wavelet version: with
/// the same weights, the same forecast and loss, the same gradients, and the same weights after one Adam step.
/// </summary>
public class FEDformerPaperTests
{
    private const int Batch = 2;
    private const double Tolerance = 1e-9;

    public static IEnumerable<object[]> Cases() => new[]
    {
        new object[] { "fourier_covariates_mixture" }, new object[] { "fourier_softmax_relu" }, new object[] { "wavelet_legendre" },
        new object[] { "wavelet_chebyshev_softmax" },
    };

    private static JsonElement Fixture(string name)
    {
        string path = Path.Combine(AppContext.BaseDirectory, "IntegrationTests", "Finance", "ReferenceData", "fedformer_paper_reference.json");
        return JsonDocument.Parse(File.ReadAllText(path)).RootElement.GetProperty(name);
    }

    private static double[] Values(JsonElement e) => e.EnumerateArray().Select(v => v.GetDouble()).ToArray();

    private static int[] Integers(JsonElement e) => e.EnumerateArray().Select(v => v.GetInt32()).ToArray();

    private static FEDformerOptions<double> Options(JsonElement fixture)
    {
        var o = fixture.GetProperty("options");
        int I(string name) => o.GetProperty(name).GetInt32();
        string S(string name) => o.GetProperty(name).GetString() ?? "";
        return new FEDformerOptions<double>
        {
            AttentionType = S("version") == "Wavelets" ? FrequencyAttentionType.Wavelet : FrequencyAttentionType.Fourier,
            SequenceLength = I("seq_len"), LabelLength = I("label_len"), PredictionHorizon = I("pred_len"), NumFeatures = I("variables"),
            NumCovariates = I("covariates"), ModelDimension = I("d_model"), NumHeads = I("n_heads"), FeedForwardDimension = I("d_ff"),
            NumEncoderLayers = I("e_layers"), NumDecoderLayers = I("d_layers"), NumModes = I("modes"),
            ModeSelection = FourierModeSelection.Lowest, MovingAverageKernels = Integers(o.GetProperty("moving_avg")),
            FeedForwardActivation = S("activation") == "relu" ? ActivationFunction.ReLU : ActivationFunction.GELU,
            CrossActivation = S("cross_activation") == "softmax" ? FrequencyCrossActivation.Softmax : FrequencyCrossActivation.Tanh,
            WaveletBasis = S("base") == "chebyshev" ? MultiwaveletBasis.Chebyshev : MultiwaveletBasis.Legendre,
            WaveletSkippedLevels = I("L"), WaveletOrder = I("k"), WaveletChannels = I("c"), WaveletCrossChannels = I("cross_c"),
            WaveletModes = I("alpha"), Dropout = 0,
        };
    }

    private static FEDformer<double> Create(
        FEDformerOptions<double> options, IGradientBasedOptimizer<double, Tensor<double>, Tensor<double>>? optimizer = null,
        List<ILayer<double>>? layers = null)
        => new(new NeuralNetworkArchitecture<double>(
            InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: options.NumFeatures,
            outputSize: options.NumFeatures, layers: layers), optimizer, options: options);

    /// <summary>Each weight once, under its official name.</summary>
    private static Dictionary<string, Tensor<double>> Weights(FEDformer<double> model)
    {
        var result = new Dictionary<string, Tensor<double>>(StringComparer.Ordinal);
        foreach (var (name, tensor) in Assert.IsType<FedformerNetwork<double>>(Assert.Single(model.Layers)).NamedTensors)
            if (!result.Values.Any(known => ReferenceEquals(known, tensor))) result.Add(name, tensor);
        return result;
    }

    // Projections the frequency-enhanced blocks compute in the reference but never read; it gives them no gradient.
    private static bool IsUnread(string name) => name.Contains("_projection.") && !name.Contains("out_projection.");

    private static void Load(FEDformer<double> model, JsonElement fixture)
    {
        var values = fixture.GetProperty("weights");
        var weights = Weights(model);
        Assert.Empty(values.EnumerateObject().Select(w => w.Name).Except(weights.Keys));
        Assert.All(weights.Keys.Except(values.EnumerateObject().Select(w => w.Name)), name => Assert.True(IsUnread(name), $"The reference has no {name}."));
        foreach (var entry in values.EnumerateObject())
        {
            Assert.Equal(Integers(fixture.GetProperty("shapes").GetProperty(entry.Name)), weights[entry.Name].Shape.ToArray());
            Values(entry.Value).AsSpan().CopyTo(weights[entry.Name].AsWritableSpan());
        }
    }

    private static (Tensor<double> X, Tensor<double> Y) Data(JsonElement fixture, FEDformerOptions<double> o) =>
        (new Tensor<double>(Integers(fixture.GetProperty("x_shape")), new Vector<double>(Values(fixture.GetProperty("x")))),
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
        var weights = Weights(model);
        foreach (var entry in fixture.GetProperty("after_adam").EnumerateObject())
            AssertClose(Values(entry.Value), weights[entry.Name].ToArray(), entry.Name);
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

        var weights = Weights(model);
        foreach (var entry in fixture.GetProperty("gradients").EnumerateObject())
        {
            double[] before = Values(fixture.GetProperty("weights").GetProperty(entry.Name));
            AssertClose(Values(entry.Value), before.Zip(weights[entry.Name].ToArray(), (b, a) => b - a).ToArray(), entry.Name);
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

    /// <summary>
    /// The reference projects through monomial coefficients, which for order 8 leaves an error of about 1e-9 in its own
    /// filters; ours are orthogonal to rounding.
    /// </summary>
    [Theory]
    [InlineData(MultiwaveletBasis.Legendre, 3)]
    [InlineData(MultiwaveletBasis.Legendre, 8)]
    [InlineData(MultiwaveletBasis.Chebyshev, 3)]
    [InlineData(MultiwaveletBasis.Chebyshev, 8)]
    public void WaveletFilters_MatchTheOfficialOnes(MultiwaveletBasis basis, int order)
    {
        var expected = Fixture("filters").GetProperty($"{basis.ToString().ToLowerInvariant()}_{order}");
        double[,] Matrix(string name)
        {
            double[] values = Values(expected.GetProperty(name));
            var m = new double[order, order];
            for (int i = 0; i < order; i++)
                for (int j = 0; j < order; j++) m[i, j] = values[i * order + j];
            return m;
        }

        var filters = new MultiwaveletFilters(basis, order);
        void Compare(double wanted, double got, string what) =>
            Assert.True(Math.Abs(wanted - got) <= 1e-8, $"{what}: expected {wanted:R}, got {got:R}");
        double[,] h0 = Matrix("H0"), h1 = Matrix("H1"), g0 = Matrix("G0"), g1 = Matrix("G1"), phi0 = Matrix("PHI0"), phi1 = Matrix("PHI1");
        for (int i = 0; i < order; i++)
            for (int j = 0; j < order; j++)
            {
                Compare(h0[j, i], filters.ToSmooth[i, j], "H0");
                Compare(h1[j, i], filters.ToSmooth[order + i, j], "H1");
                Compare(g0[j, i], filters.ToDetail[i, j], "G0");
                Compare(g1[j, i], filters.ToDetail[order + i, j], "G1");
                double Back(double[,] a, double[,] b) => Enumerable.Range(0, order).Sum(k => a[i, k] * b[k, j]);
                Compare(Back(h0, phi0), filters.Merge[i, j], "H0 back");
                Compare(Back(h1, phi1), filters.Merge[i, order + j], "H1 back");
                Compare(Back(g0, phi0), filters.Merge[order + i, j], "G0 back");
                Compare(Back(g1, phi1), filters.Merge[order + i, order + j], "G1 back");
            }

        if (basis != MultiwaveletBasis.Legendre) return;
        // Splitting a pair and merging it again gives the pair back.
        for (int i = 0; i < 2 * order; i++)
            for (int j = 0; j < 2 * order; j++)
            {
                double sum = Enumerable.Range(0, order).Sum(
                    k => filters.ToSmooth[i, k] * filters.Merge[k, j] + filters.ToDetail[i, k] * filters.Merge[order + k, j]);
                Assert.Equal(i == j ? 1.0 : 0.0, sum, 12);
            }
    }

    [Fact]
    public void Defaults_AreThoseOfTheOfficialScript()
    {
        var o = new FEDformerOptions<double>();
        Assert.Equal((96, 48, 96, 512, 8, 2, 1, 2048), (o.SequenceLength, o.LabelLength, o.PredictionHorizon, o.ModelDimension, o.NumHeads,
            o.NumEncoderLayers, o.NumDecoderLayers, o.FeedForwardDimension));
        Assert.Equal((0.05, 1e-4, 10, 32, 0.0), (o.Dropout, o.LearningRate, o.Epochs, o.BatchSize, o.GradientClipNorm));
        Assert.Equal((64, FourierModeSelection.Random, FrequencyAttentionType.Fourier), (o.NumModes, o.ModeSelection, o.AttentionType));
        Assert.Equal((8, 128, 64, 16, 3), (o.WaveletOrder, o.WaveletChannels, o.WaveletCrossChannels, o.WaveletModes, o.WaveletSkippedLevels));
        Assert.Equal((MultiwaveletBasis.Legendre, FrequencyCrossActivation.Tanh), (o.WaveletBasis, o.CrossActivation));
        Assert.Equal(new[] { 24 }, o.MovingAverageKernels);
        Assert.False(o.UseInstanceNormalization);
        Assert.Empty(o.Validate());
    }

    private static FEDformerOptions<double> Small(FrequencyAttentionType type = FrequencyAttentionType.Fourier) => new()
    {
        AttentionType = type, SequenceLength = 12, LabelLength = 6, PredictionHorizon = 5, NumFeatures = 3, ModelDimension = 16, NumHeads = 2,
        FeedForwardDimension = 12, NumEncoderLayers = 1, NumModes = 3, WaveletOrder = 3, WaveletChannels = 2, WaveletCrossChannels = 2,
        WaveletModes = 2, WaveletSkippedLevels = 1, MovingAverageKernels = new[] { 5 }, Dropout = 0, Seed = 3,
    };

    private static Tensor<double> Window(int steps, int columns)
    {
        var random = new Random(1);
        return new Tensor<double>(new[] { Batch, steps, columns },
            new Vector<double>(Enumerable.Range(0, Batch * steps * columns).Select(_ => random.NextDouble() * 4 - 1).ToArray()));
    }

    /// <summary>PyTorch's starting weights: uniform in ±1/√inputs, normal for the embedding, tiny uniform for the frequency weights.</summary>
    [Theory]
    [InlineData(FrequencyAttentionType.Fourier)]
    [InlineData(FrequencyAttentionType.Wavelet)]
    public void Weights_StartLikeTheOfficialOnes(FrequencyAttentionType type)
    {
        var options = Small(type);
        options.NumCovariates = 4;
        options.ModelDimension = 64;
        options.FeedForwardDimension = 48;
        options.MovingAverageKernels = new[] { 3, 5 };
        using var model = Create(options);
        foreach (var (name, tensor) in Weights(model))
        {
            double[] values = tensor.ToArray();
            double deviation = Math.Sqrt(values.Average(v => v * v));
            if (name.Contains("layernorm"))
            {
                Assert.All(values, v => Assert.Equal(name.EndsWith("weight", StringComparison.Ordinal) ? 1.0 : 0.0, v));
            }
            else if (name.Contains("tokenConv"))
            {
                Assert.InRange(deviation / Math.Sqrt(2.0 / (3 * 3)), 0.9, 1.1);
            }
            else if (name.Contains("weights1"))
            {
                double width = type == FrequencyAttentionType.Wavelet ? 6 : 64, scale = 1.0 / (width * width);
                Assert.All(values, v => Assert.InRange(v, 0, scale));
                Assert.InRange(values.Average() / scale, 0.35, 0.65);
            }
            else if (name.EndsWith("weight", StringComparison.Ordinal))
            {
                double bound = 1.0 / Math.Sqrt(tensor.Length / tensor.Shape[0]);
                Assert.All(values, v => Assert.InRange(v, -bound, bound));
                if (values.Length > 1000) Assert.InRange(deviation * Math.Sqrt(3.0) / bound, 0.93, 1.07);
            }
        }

        using var same = Create(options);
        Assert.Equal(model.GetParameters().ToArray(), same.GetParameters().ToArray());
        options.Seed = 4;
        using var other = Create(options);
        Assert.NotEqual(model.GetParameters().ToArray(), other.GetParameters().ToArray());
    }

    [Fact]
    public void Dropout_ActsInTrainingOnly()
    {
        var x = Window(12, 3);
        var y = new Tensor<double>(new[] { Batch, 5, 3 });
        (double[] Forecast, double Loss) Run(double dropout)
        {
            var options = Small();
            options.Dropout = dropout;
            using var model = Create(options);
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
    public void Covariates_CoverTheStepsToForecast_WhoseVariablesAreNotRead()
    {
        var options = Small();
        options.NumCovariates = 2;
        options.UseInstanceNormalization = true;
        using var model = Create(options);
        var x = Window(17, 5);
        double[] forecast = model.Predict(x).ToArray();
        Assert.Equal(Batch * 5 * 3, forecast.Length);

        var changed = x.Clone();
        for (int b = 0; b < Batch; b++) changed[b, 14, 0] += 1;
        Assert.Equal(forecast, model.Predict(changed).ToArray());
        for (int b = 0; b < Batch; b++) changed[b, 14, 4] += 1;
        Assert.NotEqual(forecast, model.Predict(changed).ToArray());
        Assert.Equal(new[] { 0, 17, 5 }, model.GetInputShapeConstraint().ExactAxisSizes);
        Assert.ThrowsAny<ArgumentException>(() => model.Predict(Window(12, 5)));
        Assert.Throws<NotSupportedException>(() => model.AutoregressiveForecast(x, 6));
    }

    /// <summary>Each window has its own statistics: shifting and scaling one window moves its forecast alone, by the same amounts.</summary>
    [Fact]
    public void InstanceNormalization_WorksPerWindow()
    {
        var options = Small();
        options.UseInstanceNormalization = true;
        using var model = Create(options);
        var x = Window(12, 3);
        var before = model.Predict(x);
        var scaled = x.Clone();
        for (int t = 0; t < 12; t++)
            for (int v = 0; v < 3; v++) scaled[1, t, v] = 1000 * x[1, t, v] + 50;
        var after = model.Predict(scaled);
        for (int t = 0; t < 5; t++)
            for (int v = 0; v < 3; v++)
            {
                Assert.Equal(before[0, t, v], after[0, t, v], 12);
                Assert.Equal(before[1, t, v], (after[1, t, v] - 50) / 1000, 3);
            }
    }

    /// <summary>Layers of the architecture replace the network and run one after another; the last steps are the forecast.</summary>
    [Fact]
    public void CustomLayers_ReplaceTheNetwork()
    {
        var map = new DenseLayer<double>(3, activationFunction: null);
        using var model = Create(Small(), layers: new List<ILayer<double>> { map });
        var x = Window(12, 3);
        var forecast = model.Predict(x);
        var weights = map.GetWeights();
        double expected = map.GetBiases()[2] + Enumerable.Range(0, 3).Sum(v => x[1, 11, v] * weights[v, 2]);
        Assert.Equal(new[] { Batch, 5, 3 }, forecast.Shape.ToArray());
        Assert.Equal(expected, forecast[1, 4, 2], 9);
    }

    [Fact]
    public void WrongOptions_AreRejected()
    {
        void Rejects(Action<FEDformerOptions<double>> change)
        {
            var options = Small();
            change(options);
            Assert.Throws<ArgumentException>(() => Create(options));
        }

        Rejects(o => o.MovingAverageKernels = Array.Empty<int>());
        Rejects(o => o.MovingAverageKernels = new[] { 3, 0 });
        Rejects(o => o.LabelLength = 13);
        Rejects(o => o.NumHeads = 3);
        Rejects(o => o.NumHeads = 0);
        Rejects(o => o.WaveletOrder = 0);
        Rejects(o => o.WaveletSkippedLevels = -1);
        Rejects(o => o.FeedForwardActivation = ActivationFunction.Tanh);
        Rejects(o => o.NumCovariates = -1);
        Rejects(o => o.BatchSize = 0);
        Rejects(o => o.Dropout = double.NaN);
        Rejects(o => o.GradientClipNorm = double.NaN);
        Rejects(o => o.GradientClipNorm = -1);
    }
}
