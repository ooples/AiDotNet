using System;
using System.Linq;
using AiDotNet.ComputerVision.Segmentation.Panoptic;
using AiDotNet.Enums;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.ComputerVision;

/// <summary>
/// CUPS (Hahn et al., CVPR 2025) is visinf/cups's Panoptic Cascade Mask R-CNN (#3064 stage 7): a DINO ResNet-50, a
/// 256-wide FPN with BatchNorm, detectron2's Panoptic FPN semantic head and the cascade instance head.
/// </summary>
public class CUPSArchitectureTests
{
    private static NeuralNetworkArchitecture<double> Architecture(int size) => new(
        inputType: InputType.ThreeDimensional, taskType: NeuralNetworkTaskType.MultiClassClassification,
        inputHeight: size, inputWidth: size, inputDepth: 3, outputSize: 4);

    private static CUPSOptions Tiny() => new()
    {
        NumClasses = 4, BackboneBlocks = new[] { 1, 1, 1, 1 }, BackboneWidth = 8, FpnChannels = 16,
        SemanticHeadChannels = 32, BoxHeadDimension = 32, Seed = 3,
    };

    private static Tensor<double> Pattern(params int[] shape)
    {
        int count = shape.Aggregate(1, (a, b) => a * b);
        var values = new double[count];
        for (int i = 0; i < count; i++) values[i] = 0.5 + 0.5 * Math.Sin(0.37 * i + 0.3);
        return new Tensor<double>(values, shape);
    }

    [Fact]
    public void PaperConfiguration_MatchesTheReferenceParameterCounts()
    {
        // Counted from detectron2's modules as visinf/cups builds them (27 pseudo classes):
        // torchvision ResNet-50 without fc 23,508,032; FPN (no-bias convs + BatchNorm) 3,346,432;
        // SemSegFPNHead (GN) 1,623,808 + 129 per class.
        var paper = CUPS<double>.Configuration(new CUPSOptions(), 3);
        Assert.Equal(23_508_032L + 3_346_432L + 1_623_808L + 129L * 27, CUPSNetwork<double>.ParameterCount(paper));
        // The cascade head: RPN (3 anchors, one sigmoid objectness logit each matching detectron2 StandardRPNHead),
        // three stages of 256*7*7 -> 1024 -> 1024 FCs with 28 classifier outputs and a class-agnostic regressor,
        // and the four-conv mask head with 27 class masks.
        const long rpn = 590_080 + 771 + 3_084;
        const long stage = 12_846_080 + 1_049_600 + 1024 * 28 + 28 + 4_100;
        const long mask = 2_360_320 + 262_400 + 256 * 27 + 27;
        Assert.Equal(rpn + 3 * stage + mask, CUPSNetwork<double>.InstanceHeadParameterCount(paper));
    }

    [Fact]
    public void TinyConfiguration_ParameterCountFollowsTheFormula()
    {
        var model = new CUPS<double>(Architecture(32), options: Tiny());
        var configuration = CUPS<double>.Configuration(Tiny(), 3);
        // torch's parameters() leaves out BatchNorm's running statistics, which ParameterCount includes as buffers, so
        // the layers' trainable count is compared; the cascade head is a registered component without buffers.
        long layers = model.Layers.Cast<AiDotNet.NeuralNetworks.Layers.LayerBase<double>>().Sum(l => (long)l.TrainableParameterCount);
        long all = model.Layers.Sum(l => (long)l.ParameterCount);
        Assert.Equal(CUPSNetwork<double>.ParameterCount(configuration), layers);
        Assert.Equal(CUPSNetwork<double>.InstanceHeadParameterCount(configuration), (long)model.ParameterCount - all);
    }

    [Fact]
    public void Predict_ReturnsLogitsAtTheInputResolution_PaddingToMultiplesOf32()
    {
        var model = new CUPS<double>(Architecture(32), options: Tiny());
        Assert.Equal(new[] { 1, 4, 32, 32 }, model.Predict(Pattern(1, 3, 32, 32)).Shape.ToArray());
        // 40x48 is padded to 64x64 and cropped back.
        var odd = model.Predict(Pattern(1, 3, 40, 48));
        Assert.Equal(new[] { 1, 4, 40, 48 }, odd.Shape.ToArray());
        Assert.All(odd.ToArray(), v => Assert.False(double.IsNaN(v) || double.IsInfinity(v)));
    }

    [Fact]
    public void TrainPanoptic_UpdatesTheNetwork_WithFiniteLoss()
    {
        var model = new CUPS<double>(Architecture(32), options: Tiny());
        var image = Pattern(1, 3, 32, 32);
        var labels = new Tensor<double>(new[] { 32, 32 });
        var ids = new Tensor<double>(new[] { 32, 32 });
        for (int y = 0; y < 32; y++)
            for (int x = 0; x < 32; x++)
            {
                bool inside = y >= 8 && y < 20 && x >= 10 && x < 26;
                labels[y, x] = inside ? 3 : (y < 16 ? 0 : 1);
                ids[y, x] = inside ? 1 : 0;
            }

        var before = model.Predict(image).ToArray();
        var parameters = model.GetParameters().ToArray();
        double loss = model.TrainPanoptic(image, labels, ids);
        Assert.False(double.IsNaN(loss) || double.IsInfinity(loss));
        var after = model.GetParameters().ToArray();
        Assert.All(after, v => Assert.False(double.IsNaN(v) || double.IsInfinity(v)));
        Assert.Contains(Enumerable.Range(0, after.Length), i => after[i] != parameters[i]);
        Assert.NotEqual(before, model.Predict(image).ToArray());

        var panoptic = model.SegmentPanoptic(Pattern(3, 40, 48));
        Assert.Equal(new[] { 40, 48 }, panoptic.SemanticMap.Shape.ToArray());
    }
}
