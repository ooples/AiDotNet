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
/// forecast back on that window's scale: P(a x + b) = a P(x) + b. These eight normalized without the reverse, so
/// P(100 x + 50) equalled P(x).
/// </summary>
public class ForecasterRevInIssue3099Tests
{
    private static NeuralNetworkArchitecture<double> Arch() => new(InputType.OneDimensional, NeuralNetworkTaskType.Regression,
        NetworkComplexity.Simple, inputSize: 1, outputSize: 2);

    public static IEnumerable<object[]> Models()
    {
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
        var a = model.Predict(Window(S)).ToArray();
        var b = model.Predict(Window(i => 100 * S(i) + 50)).ToArray();

        Assert.Equal(a.Length, b.Length);
        Assert.NotEmpty(a);
        for (int i = 0; i < a.Length; i++)
            Assert.True(Math.Abs(100 * a[i] + 50 - b[i]) < 1e-4 * Math.Max(1, Math.Abs(b[i])),
                $"{name}[{i}]: P(100x + 50) = {b[i]}, 100 P(x) + 50 = {100 * a[i] + 50}");
    }

    private static TimesFM<double> TimesFm(int horizon) => new(Arch(), new TimesFMOptions<double>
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
}
