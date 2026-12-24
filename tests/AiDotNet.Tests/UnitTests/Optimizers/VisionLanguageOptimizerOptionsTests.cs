using System;
using AiDotNet.Enums;
using AiDotNet.Models;
using AiDotNet.NeuralNetworks;
using AiDotNet.Optimizers;
using AiDotNet.VisionLanguage.Encoders;
using AiDotNet.VisionLanguage.InstructionTuned;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Optimizers;

public class VisionLanguageOptimizerOptionsTests
{
    private static NeuralNetworkArchitecture<double> Picture32 => new(
        InputType.ThreeDimensional, NeuralNetworkTaskType.Regression, NetworkComplexity.Deep, 0, 32, 32, 3, 0);

    [Theory]
    [InlineData(null, 0.002)]
    [InlineData(0.004, 0.004)]
    public void RegionCLIP_UsesSgdPaperRateUnlessOverridden(double? rate, double expected)
    {
        var options = new RegionCLIPOptions
        {
            LearningRate = rate, UseResNet50Backbone = false, VisionEmbeddingDim = 8, TextEmbeddingDim = 8,
            ProjectionDim = 8, NumVisionLayers = 1, NumTextLayers = 1, NumVisionHeads = 2, NumTextHeads = 2,
        };
        using var model = new RegionCLIP<double>(Picture32, options);
        Assert.Equal(expected, PaperOptimizerFactory.LearningRateFor(model, options));
    }

    [Theory]
    [InlineData(double.NaN, 0.0, "LearningRate")]
    [InlineData(0.0, 0.0, "LearningRate")]
    [InlineData(0.001, double.PositiveInfinity, "WeightDecay")]
    [InlineData(0.001, -1.0, "WeightDecay")]
    public void NativeAdamW_RejectsInvalidOptions(double rate, double decay, string parameter)
    {
        Assert.Throws<ArgumentOutOfRangeException>(parameter, () =>
            new DFNCLIP<double>(Picture32, new DFNCLIPOptions { LearningRate = rate, WeightDecay = decay }));
        Assert.Throws<ArgumentOutOfRangeException>(parameter, () =>
            new SigLIP2<double>(Picture32, new SigLIP2Options { LearningRate = rate, WeightDecay = decay }));
        Assert.Throws<ArgumentOutOfRangeException>(parameter, () =>
            new SmolVLM<double>(Picture32, new SmolVLMOptions { LearningRate = rate, WeightDecay = decay }));
    }
}
