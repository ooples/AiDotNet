using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Enums;
using AiDotNet.NeuralNetworks;
using AiDotNet.Video.Inpainting;
using AiDotNet.Video.Options;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Video;

public class TemporalPatchAttentionTests
{
    [Fact]
    public void OneVisiblePatchInfluencesOtherFramesAtTheSameLocation()
    {
        var layer = new TemporalPatchAttentionLayer<double>(2, 2, 0.0);
        var shape = new[] { 3, 4, 2, 3 };
        var baseline = layer.Forward(new Tensor<double>(shape)).ToArray();
        var clip = new Tensor<double>(shape);
        clip[2, 0, 1, 1] = 1.0;
        using var tape = new GradientTape<double>();
        var result = layer.Forward(clip);
        Assert.Equal(shape, result.Shape.ToArray());
        var values = result.ToArray();
        Assert.Contains(Enumerable.Range(0, 4), c => Math.Abs(values[c * 6 + 4] - baseline[c * 6 + 4]) > 1e-10);
        Assert.Equal(baseline[0], values[0], 10);
        var upstream = new Tensor<double>(shape);
        upstream[0, 0, 1, 1] = 1.0;
        var weighted = AiDotNetEngine.Current.TensorMultiply(result, upstream);
        var loss = AiDotNetEngine.Current.ReduceSum(weighted, new[] { 0, 1, 2, 3 }, keepDims: false);
        var gradient = tape.ComputeGradients(loss, new[] { clip })[clip].ToArray();
        Assert.Contains(Enumerable.Range(0, 4), c => Math.Abs(gradient[48 + c * 6 + 4]) > 1e-10);
        Assert.True(layer.GetParameters().Length > 0);
    }

    [Theory]
    [InlineData(1)]
    [InlineData(2)]
    [InlineData(3)]
    public void NativeClipUsesConfiguredWidthAndAttention(int width)
    {
        var architecture = new NeuralNetworkArchitecture<double>(inputType: InputType.ThreeDimensional,
            taskType: NeuralNetworkTaskType.Regression, inputSize: 192,
            inputHeight: 8, inputWidth: 8, inputDepth: 3, outputSize: 192, layers: null) { RandomSeed = 79 };
        using var network = new STTN<double>(architecture, options: new STTNOptions
        {
            NumFeatures = width, NumHeads = 2, NumScales = 2, NumTransformerLayers = 2
        });
        Assert.Equal(2, network.Layers.OfType<TemporalPatchAttentionLayer<double>>().Count());
        var clip = new Tensor<double>(new[] { 2, 3, 8, 8 });
        var mask = new Tensor<double>(new[] { 2, 1, 8, 8 });
        var result = network.Inpaint(clip, mask);
        Assert.Equal(clip.Shape.ToArray(), result.Shape.ToArray());
        Assert.Equal(width, network.Layers[0].GetOutputShape()[0]);
    }
}
