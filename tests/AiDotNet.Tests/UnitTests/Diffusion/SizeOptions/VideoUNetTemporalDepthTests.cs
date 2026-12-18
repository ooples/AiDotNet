using System;
using System.Linq;
using AiDotNet.Diffusion.NoisePredictors;
using AiDotNet.Diffusion.Video;
using AiDotNet.Models.Options;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Diffusion.SizeOptions;

/// <summary>
/// numTemporalLayers must change the generic video U-Net: each spatial block gets that many temporal layers (a temporal
/// ResNet block, plus temporal attention where the block has attention). Depth 1 is the single-temporal-layer topology.
/// </summary>
public class VideoUNetTemporalDepthTests
{
    // Two levels, one ResNet per level, attention at level 1 only. Per temporal layer that is 8 temporal ResNet blocks
    // (encoder 2, middle 2, decoder 2 x 2) and 4 temporal attentions (encoder level 1, the attention middle block,
    // decoder level 1 x 2), each with its pre-norm.
    private const int TemporalLayersPerDepth = 16;

    private static VideoUNetPredictor<float> SmallPredictor(int? numTemporalLayers)
    {
        return numTemporalLayers is int depth
            ? new VideoUNetPredictor<float>(
                baseChannels: 32, channelMultipliers: new[] { 1, 2 }, numResBlocks: 1,
                attentionResolutions: new[] { 1 }, numTemporalLayers: depth, contextDim: 64, numHeads: 2,
                inputHeight: 8, inputWidth: 8, numFrames: 4, seed: 11)
            : new VideoUNetPredictor<float>(
                baseChannels: 32, channelMultipliers: new[] { 1, 2 }, numResBlocks: 1,
                attentionResolutions: new[] { 1 }, contextDim: 64, numHeads: 2,
                inputHeight: 8, inputWidth: 8, numFrames: 4, seed: 11);
    }

    [Theory]
    [InlineData(1)]
    [InlineData(2)]
    [InlineData(3)]
    public void Generic_TemporalDepthRepeatsTheTemporalLayersOfEveryBlock(int depth)
    {
        var predictor = SmallPredictor(depth);

        Assert.Equal(depth, predictor.NumTemporalLayers);
        Assert.Equal(depth * TemporalLayersPerDepth, predictor.TemporalTrainingLayers.Count);
        // Spatial structure does not depend on the temporal depth.
        Assert.Equal(8, predictor.SpatialResBlockCount);
        Assert.Equal(1, predictor.DownsampleCount);
        Assert.Equal(1, predictor.UpsampleCount);
    }

    [Fact]
    public void Generic_EachExtraTemporalLayerAddsExactlyOneSetOfTemporalParameters()
    {
        var one = SmallPredictor(1);
        var two = SmallPredictor(2);

        long temporalParameters = one.TemporalTrainingLayers.Sum(layer => layer.ParameterCount);
        Assert.True(temporalParameters > 0);
        Assert.Equal(one.ParameterCount + temporalParameters, two.ParameterCount);
    }

    [Fact]
    public void Generic_DepthOne_IsTheDefaultTopology()
    {
        var explicitOne = SmallPredictor(1);
        var defaulted = SmallPredictor(null);

        Assert.Equal(defaulted.ParameterCount, explicitOne.ParameterCount);
        Assert.Equal(
            defaulted.TemporalTrainingLayers.Select(layer => layer.GetType()),
            explicitOne.TemporalTrainingLayers.Select(layer => layer.GetType()));
        Assert.Equal(
            defaulted.TemporalTrainingLayers.Select(layer => layer.ParameterCount),
            explicitOne.TemporalTrainingLayers.Select(layer => layer.ParameterCount));
        Assert.Equal(defaulted.GetParameters().ToArray(), explicitOne.GetParameters().ToArray());
    }

    [Theory]
    [InlineData(0)]
    [InlineData(-1)]
    public void Generic_TemporalDepthBelowOne_Throws(int depth)
    {
        var error = Assert.Throws<ArgumentOutOfRangeException>(() => SmallPredictor(depth));
        Assert.Equal("numTemporalLayers", error.ParamName);
    }

    [Fact]
    public void VideoCrafter_PredictorTemporalDepthChangesTheBuiltNetwork()
    {
        using var one = new VideoCrafterModel<float>(options: VideoCrafterOptions(1));
        using var two = new VideoCrafterModel<float>(options: VideoCrafterOptions(2));

        var predictorOne = Assert.IsType<VideoUNetPredictor<float>>(one.NoisePredictor);
        var predictorTwo = Assert.IsType<VideoUNetPredictor<float>>(two.NoisePredictor);
        Assert.Equal(1, predictorOne.NumTemporalLayers);
        Assert.Equal(2, predictorTwo.NumTemporalLayers);
        Assert.Equal(2 * predictorOne.TemporalTrainingLayers.Count, predictorTwo.TemporalTrainingLayers.Count);

        long temporalParameters = predictorOne.TemporalTrainingLayers.Sum(layer => layer.ParameterCount);
        Assert.Equal(predictorOne.ParameterCount + temporalParameters, predictorTwo.ParameterCount);
        Assert.Equal(one.ParameterCount + temporalParameters, two.ParameterCount);
    }

    private static DiffusionModelOptions<float> VideoCrafterOptions(int temporalLayers) => new()
    {
        NoisePredictor = new DiffusionNoisePredictorOptions
        {
            BaseChannels = 32,
            NumResBlocks = 1,
            NumHeads = 2,
            NumTemporalLayers = temporalLayers,
        },
        Vae = new DiffusionVaeOptions { BaseChannels = 32, NumResBlocksPerLevel = 1, NumTemporalLayers = 1 },
    };
}
