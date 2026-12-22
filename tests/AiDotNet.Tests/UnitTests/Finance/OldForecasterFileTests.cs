using System;
using System.IO;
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
/// The files in ReferenceData were written by <c>SaveModel</c> of the released package AiDotNet 0.236.1, with the options
/// below. The networks have changed since, so loading must say so and leave the model as it was.
/// </summary>
public class OldForecasterFileTests
{
    private static ForecastingModelBase<double> Model(string name)
    {
        var architecture = new NeuralNetworkArchitecture<double>(
            InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: 1, outputSize: 0);
        return name switch
        {
            "DeepState" => new DeepState<double>(architecture, new DeepStateOptions<double>
            {
                LookbackWindow = 8, ForecastHorizon = 3, HiddenDimension = 4, NumRnnLayers = 1, SeasonalPeriods = new[] { 4 }, Seed = 1,
            }),
            "WaveNet" => new WaveNet<double>(architecture, new WaveNetOptions<double>
            {
                LookbackWindow = 8, ForecastHorizon = 3, ResidualChannels = 4, SkipChannels = 4, DilationDepth = 2, NumStacks = 1,
                Temperature = 0, Seed = 1,
            }),
            "TFT" => new TFT<double>(architecture, new TemporalFusionTransformerOptions<double>
            {
                LookbackWindow = 8, ForecastHorizon = 3, HiddenSize = 4, NumAttentionHeads = 2, NumLayers = 1, Seed = 1,
            }),
            "TSMixer" => new TSMixer<double>(architecture, new TSMixerOptions<double>
            {
                SequenceLength = 8, PredictionHorizon = 3, NumFeatures = 1, HiddenDimension = 4, NumBlocks = 1, Seed = 1,
            }),
            "PatchTST" => new PatchTST<double>(architecture, options: new PatchTSTOptions<double>
            {
                SequenceLength = 8, PredictionHorizon = 3, NumFeatures = 1, PatchSize = 4, Stride = 2, NumLayers = 1, NumHeads = 2,
                ModelDimension = 4, FeedForwardDimension = 8, Seed = 1,
            }),
            _ => throw new ArgumentOutOfRangeException(nameof(name), name, "Unknown model."),
        };
    }

    [Theory]
    [InlineData("DeepState")]
    [InlineData("WaveNet")]
    [InlineData("TFT")]
    [InlineData("TSMixer")]
    [InlineData("PatchTST")]
    public void Load_RefusesAFileOfTheOldNetworkAndKeepsTheModel(string name)
    {
        string path = Path.Combine(
            AppContext.BaseDirectory, "UnitTests", "Finance", "ReferenceData", $"{name}_0.236.1.bin");
        var model = Model(name);
        var x = new Tensor<double>(new[] { 1.0, 2, 1.5, 0.5, 1.2, 2.2, 1.4, 0.6 }, new[] { 1, 8, 1 });
        var before = model.Predict(x).ToArray();
        var parameters = model.GetParameters().ToArray();

        var error = Assert.Throws<InvalidDataException>(() => model.LoadModel(path));

        Assert.Contains($"This {name} model was saved by a version with a different network", error.Message, StringComparison.Ordinal);
        Assert.Equal(parameters, model.GetParameters().ToArray());
        Assert.Equal(before, model.Predict(x).ToArray());
    }
}
