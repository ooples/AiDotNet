using System.Linq;
using AiDotNet.Enums;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Video.ActionRecognition;
using AiDotNet.Video.Depth;
using AiDotNet.Video.FrameInterpolation;
using AiDotNet.Video.Options;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Video;

/// <summary>Issue #3092: the repros from the issue, each with its expected outcome.</summary>
public class VideoModelIssue3092Tests
{
    [Theory]
    [InlineData(16)]
    [InlineData(14)]
    [InlineData(8)]
    [InlineData(4)]
    public void DepthAnythingV2_DepthMapIsTheInputSize_ForAnyPatchSize(int patch)
    {
        // DINOv2's patch 14 needs a multiple of 14; the issue's 32 x 32 image for the others.
        int size = patch == 14 ? 56 : 32;
        var arch = new NeuralNetworkArchitecture<double>(InputType.ThreeDimensional, NeuralNetworkTaskType.Regression,
            inputHeight: size, inputWidth: size, inputDepth: 3, outputSize: 1);
        var model = new DepthAnythingV2<double>(arch,
            options: new DepthAnythingV2Options { NumFeatures = 16, NumEncoderBlocks = 1, PatchSize = patch });
        var depth = model.EstimateDepth(new Tensor<double>(new[] { 3, size, size }));
        Assert.Equal(new[] { 1, size, size }, depth.Shape.ToArray());
    }

    private static SlowFast<double> MakeSlowFast() => new(new NeuralNetworkArchitecture<double>(InputType.ThreeDimensional,
            NeuralNetworkTaskType.MultiClassClassification, inputHeight: 16, inputWidth: 16, inputDepth: 3, outputSize: 3),
        new SlowFastOptions { SlowFrames = 2, SlowChannels = 2, FastChannels = 1, Alpha = 2, NumClasses = 3 });

    [Fact]
    public void SlowFast_ClassifyThenParameterCount()
    {
        var model = MakeSlowFast();
        var clip = new Tensor<double>(new[] { 1, 4, 3, 16, 16 });
        var before = model.Classify(clip).ToArray();
        Assert.True(model.ParameterCount > 0);
        Assert.Equal(before, model.Classify(clip).ToArray());
    }

    [Fact]
    public void SlowFast_ParameterCountThenClassify()
    {
        var model = MakeSlowFast();
        long count = model.ParameterCount;
        var output = model.Classify(new Tensor<double>(new[] { 1, 4, 3, 16, 16 }));
        Assert.Equal(3, output.Length);
        Assert.Equal(count, model.ParameterCount);
    }

    [Fact]
    public void FILM_EveryLayerRunsInInterpolate()
    {
        var film = new FILM<double>(new NeuralNetworkArchitecture<double>(InputType.ThreeDimensional,
            NeuralNetworkTaskType.Regression, inputHeight: 8, inputWidth: 8, inputDepth: 3, outputSize: 3),
            new FILMOptions { NumFeatures = 4, NumScales = 2 });
        var frame = new Tensor<double>(new[] { 1, 3, 8, 8 });
        film.Interpolate(frame, frame, 0.5);
        var dead = film.Layers.Select((l, i) => (l, i)).Where(p => p.l.ParameterCount == 0).Select(p => p.i).ToList();
        Assert.Empty(dead);
    }
}
