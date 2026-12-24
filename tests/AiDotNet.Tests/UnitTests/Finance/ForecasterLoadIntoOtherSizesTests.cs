using System;
using System.Linq;
using AiDotNet.Enums;
using AiDotNet.Finance.Base;
using AiDotNet.Finance.Forecasting.Neural;
using AiDotNet.Finance.Forecasting.Transformers;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Finance;

/// <summary>
/// A saved forecaster forecasts the same after it is loaded into an instance built with other layer counts and options, as
/// a loader's default instance is.
/// </summary>
public class ForecasterLoadIntoOtherSizesTests
{
    private const int Window = 12, Horizon = 3;

    private static NeuralNetworkArchitecture<double> Arch(int features) =>
        new(InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: features, outputSize: features * Horizon);

    // Two builds per model: they differ in the number of layers and in the options that add tensors.
    private static ForecastingModelBase<double> Build(string model, bool larger) => model switch
    {
        "WaveNet" => new WaveNet<double>(Arch(1), new WaveNetOptions<double>
        {
            LookbackWindow = Window, ForecastHorizon = Horizon, ResidualChannels = larger ? 4 : 3, SkipChannels = 4, MuLawLevels = 8,
            DilationDepth = larger ? 3 : 1, NumStacks = larger ? 2 : 1, KernelSize = 2, UseGatedActivations = larger,
            DropoutRate = larger ? 0.1 : 0, NumSamples = 20, Seed = 3,
        }),
        "DeepState" => new DeepState<double>(Arch(1), new DeepStateOptions<double>
        {
            LookbackWindow = Window, ForecastHorizon = Horizon, HiddenDimension = larger ? 5 : 3, NumRnnLayers = larger ? 3 : 1,
            DropoutRate = larger ? 0.1 : 0, SeasonalPeriods = larger ? new[] { 4, 6 } : new[] { 4 },
            SeasonalStepSizes = larger ? new[] { 1, 2 } : new[] { 1 }, UseTrend = larger, Seed = 3,
        }),
        "TSMixer" => new TSMixer<double>(Arch(2), new TSMixerOptions<double>
        {
            SequenceLength = Window, PredictionHorizon = Horizon, NumFeatures = 2, FeedForwardDimension = larger ? 6 : 4,
            NumBlocks = larger ? 3 : 1, Dropout = larger ? 0.1 : 0, UseRevIN = true, UseAffineRevIN = larger, Seed = 3,
        }),
        "PatchTST" => new PatchTST<double>(Arch(2), options: new PatchTSTOptions<double>
        {
            SequenceLength = Window, PredictionHorizon = Horizon, NumFeatures = 2, PatchSize = 4, Stride = 2, NumLayers = larger ? 3 : 1,
            NumHeads = 2, ModelDimension = larger ? 8 : 4, FeedForwardDimension = 8, UseAffineScaling = larger,
            UseDecomposition = larger, Seed = 3,
        }),
        "TFT" => new TFT<double>(Arch(1), new TemporalFusionTransformerOptions<double>
        {
            LookbackWindow = Window, ForecastHorizon = Horizon, HiddenSize = larger ? 8 : 4, NumAttentionHeads = 2,
            UseVariableSelection = larger, DropoutRate = 0.1, Seed = 3,
        }),
        _ => throw new ArgumentOutOfRangeException(nameof(model)),
    };

    [Theory]
    [InlineData("WaveNet", true)]
    [InlineData("WaveNet", false)]
    [InlineData("DeepState", true)]
    [InlineData("DeepState", false)]
    [InlineData("TSMixer", true)]
    [InlineData("TSMixer", false)]
    [InlineData("PatchTST", true)]
    [InlineData("PatchTST", false)]
    [InlineData("TFT", true)]
    [InlineData("TFT", false)]
    public void ALoadedForecasterForecastsAsTheSavedOne(string name, bool savedIsLarger)
    {
        int features = name is "TSMixer" or "PatchTST" ? 2 : 1;
        var window = new Tensor<double>(
            Enumerable.Range(0, Window * features).Select(i => 3 + Math.Sin(0.7 * i) + 0.1 * (i % features)).ToArray(),
            new[] { 1, Window, features });
        var saved = Build(name, savedIsLarger);
        var expected = saved.Predict(window).ToArray();
        var loaded = Build(name, !savedIsLarger);
        Assert.NotEqual(saved.ParameterCount, loaded.ParameterCount);

        loaded.Deserialize(saved.Serialize());

        Assert.Equal(saved.ParameterCount, loaded.ParameterCount);
        Assert.Equal(expected, loaded.Predict(window).ToArray());
    }
}
