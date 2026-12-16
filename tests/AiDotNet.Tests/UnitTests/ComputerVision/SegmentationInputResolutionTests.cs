using AiDotNet.ComputerVision.Segmentation.Efficient;
using AiDotNet.ComputerVision.Segmentation.Semantic;
using AiDotNet.Enums;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.ComputerVision;

/// <summary>
/// Regression tests for issue #2909 item 3: semantic segmentation models return per-pixel logits at the input
/// resolution (the decoder's coarse grid resampled bilinearly, align_corners=False), not a 1/32 map.
/// </summary>
public class SegmentationInputResolutionTests
{
    private static NeuralNetworkArchitecture<double> Arch() => new(
        inputType: InputType.ThreeDimensional, taskType: NeuralNetworkTaskType.Regression,
        complexity: NetworkComplexity.Deep, inputSize: 0, inputHeight: 64, inputWidth: 64, inputDepth: 3);

    private static Tensor<double> Image()
    {
        var x = new Tensor<double>(new[] { 1, 3, 64, 64 });
        for (int i = 0; i < x.Length; i++) x[i] = Math.Sin(0.37 * i);
        return x;
    }

    [Fact(Timeout = 300000)]
    public async Task SegFormer_Segment_ReturnsInputResolutionLogits()
    {
        await Task.Yield();
        using var model = new SegFormer<double>(Arch(), options: new SegFormerOptions { NumClasses = 4 });
        var logits = model.Segment(Image());
        Assert.Equal(new[] { 1, 4, 64, 64 }, logits.Shape.ToArray());
        for (int i = 0; i < logits.Length; i++) Assert.True(!double.IsNaN(logits[i]) && !double.IsInfinity(logits[i]));
    }

    [Fact(Timeout = 300000)]
    public async Task PIDNet_Segment_ReturnsInputResolutionLogits()
    {
        await Task.Yield();
        using var model = new PIDNet<double>(Arch(), options: new PIDNetOptions { NumClasses = 4 });
        Assert.Equal(new[] { 1, 4, 64, 64 }, model.Segment(Image()).Shape.ToArray());
    }
}
