using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.Enums;
using AiDotNet.Finance.Base;
using AiDotNet.Finance.Forecasting.Foundation;
using AiDotNet.Finance.Forecasting.Transformers;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Finance;

/// <summary>
/// Issue #3099 items 2 and 6: the forecasters that ignored the order of their window (no positions, no residual
/// connections), and the Non-stationary Transformer's de-stationary attention, which allocated tau and delta and never
/// read them.
/// </summary>
public class ForecasterOrderIssue3099Tests
{
    private const double G = 0.7548776662466927;

    // The official thuml Nonstationary_Transformers ns_Transformer.Model in float64 (time-feature embeddings omitted),
    // with every parameter set to 0.2 sin(0.4 + G k) in AiDotNet's GetParameters order. 16 steps, 2 variables,
    // horizon 3, d_model 8, 2 heads, d_ff 12, 2 encoder and 1 decoder layers, projector hidden dims [6, 6].
    private static readonly double[] LabelEight =
        new double[] { 0.23229435883706445, 0.5082925925147972, 0.2224974842995689, 0.49549537838110985, 0.21201580730213884, 0.48573196069531155, 0.4322945200328994, 0.7082926655616109, 0.42249759061028624, 0.6954953926076358, 0.41201591597711906, 0.6857319637909918 };
    private static readonly double[] LabelPastWindow =
        new double[] { 0.21313001505855722, 0.48146185148264553, 0.20877392150071156, 0.47699613714207945, 0.21153257183034624, 0.4761284878081117, 0.4131300906384677, 0.6814618444594964, 0.4087740225081594, 0.676996131396686, 0.41153270506675055, 0.6761284802994443 };
    private static readonly double[] LabelEightPlainAttention =
        new double[] { 0.23231322378454008, 0.5083239872009665, 0.22250865640776268, 0.4955133624355701, 0.21202762529549118, 0.485750320361191, 0.4323132237845402, 0.7083239872009666, 0.4225086564077628, 0.6955133624355702, 0.4120276252954913, 0.685750320361191 };

    public static IEnumerable<object[]> NonStationaryCases()
    {
        yield return new object[] { 8, true, LabelEight };
        yield return new object[] { 48, true, LabelPastWindow };
        yield return new object[] { 8, false, LabelEightPlainAttention };
    }

    [Theory]
    [MemberData(nameof(NonStationaryCases))]
    public void NonStationaryTransformer_MatchesOfficialModel(int labelLength, bool deStationary, double[] expected)
    {
        var arch = new NeuralNetworkArchitecture<double>(InputType.OneDimensional, NeuralNetworkTaskType.Regression,
            NetworkComplexity.Simple, inputSize: 2, outputSize: 3);
        var model = new NonStationaryTransformer<double>(arch, new NonStationaryTransformerOptions<double>
        {
            SequenceLength = 16, PredictionHorizon = 3, LabelLength = labelLength, NumFeatures = 2, ModelDimension = 8,
            NumHeads = 2, FeedForwardDimension = 12, NumEncoderLayers = 2, NumDecoderLayers = 1, ProjectionDimension = 6,
            Dropout = 0, UseDeStationaryAttention = deStationary, Seed = 3,
        });
        model.SetTrainingMode(false);
        var window = new Tensor<double>(new[] { 2, 16, 2 }, new Vector<double>(
            Enumerable.Range(0, 64).Select(i =>
            {
                int b = i / 32, t = i / 2 % 16, f = i % 2;
                return Math.Sin(0.3 + 0.75 * t + 0.9 * f) + 0.05 * t + 0.3 * f + 0.2 * b;
            }).ToArray()));
        model.Predict(window);

        int count = model.GetParameters().Length;
        Assert.Equal(2388, count);
        model.SetParameters(new Vector<double>(Enumerable.Range(0, count).Select(k => 0.2 * Math.Sin(0.4 + G * k)).ToArray()));

        var forecast = model.Predict(window);
        Assert.Equal(new[] { 2, 3, 2 }, forecast.Shape.ToArray());
        var actual = forecast.ToArray();
        for (int i = 0; i < expected.Length; i++)
            Assert.True(Math.Abs(expected[i] - actual[i]) < 1e-9, $"index {i}: expected {expected[i]:R}, got {actual[i]:R}");
    }

    [Fact]
    public void NonStationaryTransformer_ProjectorWidthDefaultsToPaper()
    {
        // Liu et al. (2022) and the thuml reference run.py: p_hidden_dims = [128, 128], p_hidden_layers = 2.
        Assert.Equal(128, new NonStationaryTransformerOptions<double>().ProjectionDimension);
    }

    private static NeuralNetworkArchitecture<double> Arch() => new(InputType.OneDimensional, NeuralNetworkTaskType.Regression,
        NetworkComplexity.Simple, inputSize: 1, outputSize: 2);

    public static IEnumerable<object[]> Models()
    {
        yield return new object[] { "TimeGPT", new Func<ForecastingModelBase<double>>(() => new TimeGPT<double>(Arch(), new TimeGPTOptions<double>
            { ContextLength = 16, ForecastHorizon = 2, HiddenDimension = 8, NumLayers = 1, NumHeads = 2, DropoutRate = 0, Seed = 3 })) };
        yield return new object[] { "UniTS", new Func<ForecastingModelBase<double>>(() => new UniTS<double>(Arch(), new UniTSOptions<double>
            { ContextLength = 16, ForecastHorizon = 2, HiddenDimension = 8, NumLayers = 1, NumHeads = 2, DropoutRate = 0, Seed = 3 })) };
        yield return new object[] { "Crossformer", new Func<ForecastingModelBase<double>>(() => new Crossformer<double>(Arch(), new CrossformerOptions<double>
            { SequenceLength = 16, PredictionHorizon = 2, NumFeatures = 1, SegmentLength = 4, ModelDimension = 8, NumHeads = 2, NumLayers = 1, Dropout = 0, Seed = 3 })) };
        yield return new object[] { "ETSformer", new Func<ForecastingModelBase<double>>(() => new ETSformer<double>(Arch(), new ETSformerOptions<double>
            { SequenceLength = 16, PredictionHorizon = 2, NumFeatures = 1, ModelDimension = 8, FeedForwardDimension = 16, NumHeads = 2, Dropout = 0, Seed = 3 })) };
        yield return new object[] { "NonStationaryTransformer", new Func<ForecastingModelBase<double>>(() => new NonStationaryTransformer<double>(Arch(),
            new NonStationaryTransformerOptions<double>
            { SequenceLength = 16, PredictionHorizon = 2, LabelLength = 8, NumFeatures = 1, ModelDimension = 8, FeedForwardDimension = 16, NumHeads = 2, Dropout = 0, Seed = 3 })) };
    }

    private static double S(int t) => Math.Sin(0.3 + 0.75 * t) + 0.05 * t;

    private static Tensor<double> Window(Func<int, double> f) =>
        new(new[] { 2, 16, 1 }, new Vector<double>(Enumerable.Range(0, 32).Select(f).ToArray()));

    [Theory]
    [MemberData(nameof(Models))]
    public void Forecast_DependsOnTheOrderOfTheWindow(string name, Func<ForecastingModelBase<double>> create)
    {
        var model = create();
        model.SetTrainingMode(false);
        var forward = model.Predict(Window(S)).ToArray();
        var reversed = model.Predict(Window(i => S(i / 16 * 16 + 15 - i % 16))).ToArray();
        Assert.Equal(forward.Length, reversed.Length);
        double scale = forward.Max(Math.Abs) + 1e-12;
        double change = forward.Zip(reversed, (a, b) => Math.Abs(a - b)).Max() / scale;
        Assert.True(change > 1e-6, $"{name}: reversing the window changed the forecast by only {change:E2} (relative).");
    }

    /// <summary>
    /// Crossformer's parameters read before the first forecast describe the layers the forecast runs: the segment
    /// embedding reads SegmentLength steps and the head the flattened tokens, so a forecast does not resize them and
    /// the saved vector restores afterwards.
    /// </summary>
    [Fact]
    public void Crossformer_ParametersReadBeforeTheFirstForecast_RestoreAfterIt()
    {
        var model = new Crossformer<double>(Arch(), new CrossformerOptions<double>
            { SequenceLength = 16, PredictionHorizon = 2, NumFeatures = 1, SegmentLength = 4, ModelDimension = 8, NumHeads = 2, NumLayers = 1, Dropout = 0, Seed = 3 });
        model.SetTrainingMode(false);
        var saved = model.GetParameters();
        long count = model.ParameterCount;
        Assert.Equal(count, saved.Length);

        var first = model.Predict(Window(S)).ToArray();
        Assert.Equal(count, model.ParameterCount);
        Assert.Equal(saved.ToArray(), model.GetParameters().ToArray());

        model.SetParameters(saved);
        Assert.Equal(first, model.Predict(Window(S)).ToArray());
    }
}
