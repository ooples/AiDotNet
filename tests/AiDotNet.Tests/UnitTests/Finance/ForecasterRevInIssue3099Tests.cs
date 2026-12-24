using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.Enums;
using AiDotNet.Finance.Base;
using AiDotNet.Finance.Forecasting.Foundation;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Finance;

/// <summary>
/// Issue #3099 item 1: RevIN (Kim et al. 2022) is reversible, so a forecaster that normalizes each window must put its
/// forecast back on that window's scale: P(a x + b) = a P(x) + b. These models normalized without the reverse, so
/// P(100 x + 50) equalled P(x).
/// </summary>
public class ForecasterRevInIssue3099Tests
{
    private static NeuralNetworkArchitecture<double> Arch(int outputSize = 2) => new(InputType.OneDimensional, NeuralNetworkTaskType.Regression,
        NetworkComplexity.Simple, inputSize: 1, outputSize: outputSize);

    public static IEnumerable<object[]> Models()
    {
        yield return new object[] { "LLMTime", new Func<ForecastingModelBase<double>>(() => new LLMTime<double>(Arch(), new LLMTimeOptions<double>
            { ContextLength = 16, ForecastHorizon = 2, HiddenDimension = 8, NumLayers = 1, NumHeads = 2, DropoutRate = 0, Seed = 3 })) };
        yield return new object[] { "GPT4TS", new Func<ForecastingModelBase<double>>(() => new GPT4TS<double>(Arch(), new GPT4TSOptions<double>
            { ContextLength = 16, ForecastHorizon = 2, PatchLength = 4, HiddenDimension = 8, NumLayers = 1, NumHeads = 2, DropoutRate = 0, Seed = 3 })) };
        yield return new object[] { "Sundial", new Func<ForecastingModelBase<double>>(() => new Sundial<double>(Arch(), new SundialOptions<double>
            { ContextLength = 16, ForecastHorizon = 2, PatchLength = 4, HiddenDimension = 8, NumLayers = 1, NumHeads = 2, IntermediateSize = 16, DropoutRate = 0, Seed = 3 })) };
        yield return new object[] { "YingLong", new Func<ForecastingModelBase<double>>(() => new YingLong<double>(Arch(), new YingLongOptions<double>
            { ContextLength = 16, ForecastHorizon = 2, PatchLength = 4, HiddenDimension = 8, NumLayers = 1, NumHeads = 2, IntermediateSize = 16, DropoutRate = 0, Seed = 3 })) };
        yield return new object[] { "TimeBridge", new Func<ForecastingModelBase<double>>(() => new TimeBridge<double>(Arch(), new TimeBridgeOptions<double>
            { ContextLength = 16, ForecastHorizon = 2, PatchLength = 4, HiddenDimension = 8, NumLayers = 1, NumHeads = 2, IntermediateSize = 16, DropoutRate = 0, Seed = 3 })) };
        yield return new object[] { "TEST", new Func<ForecastingModelBase<double>>(() => new TEST<double>(Arch(), new TESTOptions<double>
            { ContextLength = 16, ForecastHorizon = 2, PatchLength = 4, HiddenDimension = 8, NumLayers = 1, NumHeads = 2, DropoutRate = 0, Seed = 3 })) };
        yield return new object[] { "TinyTimeMixers", new Func<ForecastingModelBase<double>>(() => new TinyTimeMixers<double>(Arch(), new TinyTimeMixersOptions<double>
            { ContextLength = 16, ForecastHorizon = 2, PatchLength = 4, HiddenDimension = 8, NumMixerLayers = 1, DropoutRate = 0, Seed = 3 })) };
        yield return new object[] { "Kairos", new Func<ForecastingModelBase<double>>(() => new Kairos<double>(Arch(), new KairosOptions<double>
            { ContextLength = 16, ForecastHorizon = 2, HiddenDimension = 8, NumLayers = 1, NumHeads = 2, IntermediateSize = 16, DropoutRate = 0, Seed = 3 })) };
        yield return new object[] { "TimeMAE", new Func<ForecastingModelBase<double>>(() => new TimeMAE<double>(Arch(), new TimeMAEOptions<double>
            { ContextLength = 16, ForecastHorizon = 2, PatchLength = 4, HiddenDimension = 8, NumEncoderLayers = 1, NumDecoderLayers = 1, NumHeads = 2, DropoutRate = 0, Seed = 3 })) };
    }

    private static double S(int t) => Math.Sin(0.3 + 0.75 * t) + 0.05 * t;

    private static Tensor<double> Window(Func<int, double> f) =>
        new(new[] { 2, 16, 1 }, new Vector<double>(Enumerable.Range(0, 32).Select(f).ToArray()));

    [Theory]
    [MemberData(nameof(Models))]
    public void Forecast_FollowsTheWindowsScale(string name, Func<ForecastingModelBase<double>> create)
    {
        var model = create();
        model.SetTrainingMode(false);
        // RevIN divides by sqrt(var + eps) (Kim et al. 2022), so the identity is exact only once eps is negligible
        // against the window's variance. At unit scale eps/var is 2e-5, which a forecaster can carry into its output;
        // the base window is therefore 10 S, where eps/var is 2e-7 and only a missing reverse can break the identity.
        var a = model.Predict(Window(i => 10 * S(i))).ToArray();
        var b = model.Predict(Window(i => 1000 * S(i) + 50)).ToArray();

        Assert.Equal(a.Length, b.Length);
        Assert.NotEmpty(a);
        for (int i = 0; i < a.Length; i++)
            Assert.True(Math.Abs(100 * a[i] + 50 - b[i]) < 1e-4 * Math.Max(1, Math.Abs(b[i])),
                $"{name}[{i}]: P(100x + 50) = {b[i]}, 100 P(x) + 50 = {100 * a[i] + 50}");
    }

    /// <summary>
    /// The RevIN statistics belong to each call: concurrent predictions on one model, on windows of very different
    /// scale, each restore their forecast with their own window's mean and std, so every result equals its serial one.
    /// </summary>
    [Theory]
    [MemberData(nameof(Models))]
    public void Forecast_ConcurrentCalls_KeepTheirOwnStatistics(string name, Func<ForecastingModelBase<double>> create)
    {
        var model = create();
        model.SetTrainingMode(false);
        var small = Window(i => 10 * S(i));
        var large = Window(i => 1000 * S(i) + 50);
        var expectedSmall = model.Predict(small).ToArray();
        var expectedLarge = model.Predict(large).ToArray();

        var results = new double[64][];
        System.Threading.Tasks.Parallel.For(0, results.Length, new System.Threading.Tasks.ParallelOptions { MaxDegreeOfParallelism = 8 },
            k => results[k] = model.Predict(k % 2 == 0 ? small : large).ToArray());

        for (int k = 0; k < results.Length; k++)
            Assert.True((k % 2 == 0 ? expectedSmall : expectedLarge).SequenceEqual(results[k]),
                $"{name}: concurrent call {k} did not reproduce its serial forecast.");
    }

    // The architecture states the horizon it is built for; the base rejects one that disagrees with the output.
    private static TimesFM<double> TimesFm(int horizon) => new(Arch(horizon), new TimesFMOptions<double>
    {
        ContextLength = 16, ForecastHorizon = horizon, PatchLength = 4, OutputPatchLength = 4, HiddenDimension = 8,
        NumLayers = 1, NumHeads = 2, DropoutRate = 0, Seed = 3,
    });

    /// <summary>
    /// Issue #3099 item 3: TimesFM's forecast of H &lt;= OutputPatchLength is the first H values of the last token's
    /// output patch (it took the last H), and a longer horizon continues autoregressively from it.
    /// </summary>
    [Fact]
    public void TimesFM_ForecastsFromTheStartOfTheOutputPatch_ThenAutoregressively()
    {
        var x = Window(S);
        var two = TimesFm(2);
        var four = TimesFm(4);
        var six = TimesFm(6);
        foreach (var m in new[] { two, four, six }) m.SetTrainingMode(false);
        Assert.Equal(two.GetParameters().ToArray(), four.GetParameters().ToArray());
        Assert.Equal(four.GetParameters().ToArray(), six.GetParameters().ToArray());

        var p2 = two.Predict(x);
        var p4 = four.Predict(x);
        var p6 = six.Predict(x);
        Assert.Equal(new[] { 2, 2 }, p2.Shape.ToArray());
        Assert.Equal(new[] { 2, 6 }, p6.Shape.ToArray());
        for (int b = 0; b < 2; b++)
        {
            for (int h = 0; h < 2; h++) Assert.Equal(p4[b, h], p2[b, h], 12);
            for (int h = 0; h < 4; h++) Assert.Equal(p4[b, h], p6[b, h], 12);
        }
    }

    /// <summary>Issue #3099 item 4: LSTNet's GRUs read every convolution filter, not the series' feature count.</summary>
    [Fact]
    public void LSTNet_RecurrentComponents_ReadEveryConvolutionFilter()
    {
        var model = new AiDotNet.Finance.Forecasting.Neural.LSTNet<double>(Arch(), new LSTNetOptions<double>
        {
            LookbackWindow = 16, ForecastHorizon = 2, ConvolutionFilters = 5, ConvolutionKernelSize = 3, HiddenRecurrentSize = 4,
            HiddenSkipSize = 2, SkipPeriod = 4, DropoutRate = 0, Seed = 3,
        });
        model.SetTrainingMode(false);
        model.Predict(Window(S));
        foreach (var name in new[] { "_gruLayer", "_skipGruLayer" })
        {
            var gru = typeof(AiDotNet.Finance.Forecasting.Neural.LSTNet<double>)
                .GetField(name, System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance)?.GetValue(model)
                ?? throw new InvalidOperationException(name);
            var inputSize = gru.GetType().GetField("_inputSize", System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance)
                ?? throw new InvalidOperationException("_inputSize");
            Assert.Equal(5, (int)(inputSize.GetValue(gru) ?? 0));
        }
    }

    private static object NHiTSCall(string method, params object[] args)
    {
        var model = new AiDotNet.Finance.Forecasting.Neural.NHiTSFinance<double>(Arch(), new NHiTSOptions<double>
        {
            LookbackWindow = 8, ForecastHorizon = 8, NumStacks = 1, HiddenLayerSize = 4, NumHiddenLayers = 1, DropoutRate = 0, Seed = 3,
        });
        var info = typeof(AiDotNet.Finance.Forecasting.Neural.NHiTSFinance<double>)
            .GetMethod(method, System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance)
            ?? throw new InvalidOperationException(method);
        return info.Invoke(model, args) ?? throw new InvalidOperationException(method + " returned null");
    }

    /// <summary>Issue #3099 item 7: N-HiTS pools with the stack's mode (MaxPool1d for the first stack by default).</summary>
    [Fact]
    public void NHiTS_Pooling_HonoursTheStacksMode()
    {
        var x = new Tensor<double>(new[] { 2, 8 }, new Vector<double>(Enumerable.Range(0, 16).Select(i => Math.Sin(0.3 + 0.75 * i)).ToArray()));
        var max = ((Tensor<double>)NHiTSCall("ApplyPoolingTape", x, 2, NHiTSPoolingMode.MaxPool)).ToArray();
        var avg = ((Tensor<double>)NHiTSCall("ApplyPoolingTape", x, 2, NHiTSPoolingMode.AvgPool)).ToArray();
        for (int j = 0; j < 8; j++)
        {
            Assert.Equal(Math.Max(x[j / 4, 2 * (j % 4)], x[j / 4, 2 * (j % 4) + 1]), max[j], 15);
            Assert.Equal(0.5 * (x[j / 4, 2 * (j % 4)] + x[j / 4, 2 * (j % 4) + 1]), avg[j], 15);
        }
    }

    /// <summary>
    /// Issue #3099 item 7: knots are interpolated as torch F.interpolate (align_corners=False) does in neuralforecast:
    /// linear, and bicubic (A = -0.75) for the cubic mode. Reference: torch 2, float64, knots [0.3, -0.7, 1.1] to 8.
    /// </summary>
    [Theory]
    [InlineData(NHiTSInterpolationMode.Linear, new[] { 0.3, 0.2375, -0.13749999999999998, -0.5125, -0.36249999999999993, 0.31250000000000006, 0.9875, 1.1 })]
    [InlineData(NHiTSInterpolationMode.Cubic, new[] { 0.41077880859375, 0.24537353515625, -0.27515869140625, -0.7034057617187499, -0.4981811523437499, 0.24559326171875007, 1.00782470703125, 1.29940185546875 })]
    public void NHiTS_Interpolation_MatchesTorch(NHiTSInterpolationMode mode, double[] expected)
    {
        var knots = new Tensor<double>(new[] { 1, 3 }, new Vector<double>(new[] { 0.3, -0.7, 1.1 }));
        var actual = ((Tensor<double>)NHiTSCall("InterpolateToLengthTape", knots, 8, mode)).ToArray();
        Assert.Equal(expected.Length, actual.Length);
        for (int t = 0; t < expected.Length; t++) Assert.Equal(expected[t], actual[t], 12);
    }

    /// <summary>Issue #3099 item 7: each stack's knot count comes from the configured PoolingKernelSizes (H / kernel).</summary>
    [Fact]
    public void NHiTS_KnotCounts_FollowTheConfiguredKernelSizes()
    {
        var model = new AiDotNet.Finance.Forecasting.Neural.NHiTSFinance<double>(Arch(4), new NHiTSOptions<double>
        {
            LookbackWindow = 16, ForecastHorizon = 4, NumStacks = 2, PoolingKernelSizes = new[] { 2, 1 }, HiddenLayerSize = 4,
            NumHiddenLayers = 1, DropoutRate = 0, Seed = 3,
        });
        model.SetTrainingMode(false);
        Assert.Equal(4, model.Predict(Window(S)).Shape[^1]);
        var stacks = (System.Collections.IList)(typeof(AiDotNet.Finance.Forecasting.Neural.NHiTSFinance<double>)
            .GetField("_stackBlocks", System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance)
            ?.GetValue(model) ?? throw new InvalidOperationException("_stackBlocks"));
        for (int stack = 0; stack < 2; stack++)
        {
            var block = (System.Collections.IList)(((System.Collections.IList)(stacks[stack] ?? throw new InvalidOperationException()))[0]
                ?? throw new InvalidOperationException());
            var head = (AiDotNet.Interfaces.ILayer<double>)(block[block.Count - 1] ?? throw new InvalidOperationException());
            Assert.Equal(stack == 0 ? 2 : 4, head.GetOutputShape()[^1]);
        }
    }

    /// <summary>Issue #3099 item 8: a forecast does not grow RWKVForecaster's parameter layout (its recurrent state is runtime state).</summary>
    [Fact]
    public void RWKVForecaster_RestoresFromItsOwnParameters_AfterAForecast()
    {
        var model = new AiDotNet.Finance.Forecasting.StateSpace.RWKVForecaster<double>(Arch(), new RWKVForecastingOptions<double>
        {
            ContextLength = 16, ForecastHorizon = 2, ModelDimension = 8, NumHeads = 2, NumLayers = 1, DropoutRate = 0,
            NumFeatures = 1, Seed = 3,
        });
        model.SetTrainingMode(false);
        long before = model.ParameterCount;
        var first = model.Predict(Window(S)).ToArray();
        var parameters = model.GetParameters();
        Assert.Equal(before, model.ParameterCount);
        Assert.Equal(before, parameters.Length);
        model.SetParameters(parameters);
        Assert.Equal(first, model.Predict(Window(S)).ToArray());
    }

    /// <summary>
    /// RWKV-7's recurrent state and token-shift caches stay out of the parameter layout but travel with a full copy:
    /// a clone taken after an inference chunk continues the source's stream.
    /// </summary>
    [Fact]
    public void RWKV7Block_Clone_ContinuesTheStream()
    {
        var block = new AiDotNet.NeuralNetworks.Layers.SSM.RWKV7Block<double>(4, modelDimension: 8, numHeads: 2);
        block.SetTrainingMode(false);
        var chunk1 = new Tensor<double>(new[] { 2, 4, 8 }, new Vector<double>(Enumerable.Range(0, 64).Select(i => S(i)).ToArray()));
        var chunk2 = new Tensor<double>(new[] { 2, 4, 8 }, new Vector<double>(Enumerable.Range(64, 64).Select(i => S(i)).ToArray()));
        long before = block.ParameterCount;
        _ = block.Forward(chunk1);
        Assert.Equal(before, block.ParameterCount);
        Assert.NotNull(block.GetRecurrentState());

        var copy = (AiDotNet.NeuralNetworks.Layers.SSM.RWKV7Block<double>)block.Clone();
        copy.SetTrainingMode(false);
        Assert.Equal(block.GetRecurrentState()!.ToArray(), copy.GetRecurrentState()?.ToArray());
        Assert.Equal(block.GetPreviousToken()!.ToArray(), copy.GetPreviousToken()?.ToArray());
        Assert.Equal(block.Forward(chunk2).ToArray(), copy.Forward(chunk2).ToArray());
    }
}
