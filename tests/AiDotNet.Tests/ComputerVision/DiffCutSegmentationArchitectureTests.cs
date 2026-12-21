using System;
using System.Linq;
using AiDotNet.ComputerVision.Segmentation.Diffusion;
using AiDotNet.Enums;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.ComputerVision;

/// <summary>
/// DiffCut (Couairon et al., NeurIPS 2024) is PaulCouairon/DiffCut with segmind/SSD-1B (#3064 stage 7): the SDXL VAE,
/// the SSD-1B U-Net encoder up to <c>down_blocks[-1].attentions[-1].transformer_blocks[-1].attn1</c>, and the recursive
/// normalized cut.
/// </summary>
public class DiffCutSegmentationArchitectureTests
{
    private static NeuralNetworkArchitecture<double> Architecture(int size) => new(
        inputType: InputType.ThreeDimensional, taskType: NeuralNetworkTaskType.MultiClassClassification,
        inputHeight: size, inputWidth: size, inputDepth: 3, outputSize: 6);

    private static DiffCutSegmentationOptions Tiny() => new()
    {
        NumClasses = 6, Seed = 3,
        ImageSize = 64, VaeBaseChannels = 32, BlockChannels = new[] { 32, 64 }, TransformerDepths = new[] { 0, 1 },
        AttentionHeadDimension = 32, ContextDimension = 32, PooledTextDimension = 32, AddTimeDimension = 16, MaskSize = 16,
    };

    private static Tensor<double> Image(int size)
    {
        // Two flat halves: a cut has something to find.
        var values = new double[3 * size * size];
        for (int c = 0; c < 3; c++)
            for (int y = 0; y < size; y++)
                for (int x = 0; x < size; x++)
                    values[(c * size + y) * size + x] = x < size / 2 ? 0.1 + 0.2 * c : 0.9 - 0.3 * c + 0.01 * Math.Sin(y);
        return new Tensor<double>(values, new[] { 1, 3, size, size });
    }

    [Fact]
    public void PaperConfiguration_MatchesSsd1BAndTheSdxlVae()
    {
        var c = DiffCutSegmentation<double>.Configuration(new DiffCutSegmentationOptions());
        // segmind/SSD-1B unet safetensors: conv_in 11,840 + time 2,050,560 + add 5,245,440 + down_blocks 0-2
        // (5,432,000 + 60,105,600 + 340,334,080).
        Assert.Equal(413_179_520L, DiffCutNetwork<double>.UNetParameterCount(c));
        // The SDXL VAE's encoder (34,163,592) and quant_conv (72).
        Assert.Equal(34_163_592L + 72, DiffCutNetwork<double>.VaeParameterCount(c));
        Assert.Equal(32, c.Grid);
        Assert.Equal(1280, c.FeatureDim);
    }

    [Fact]
    public void TinyConfiguration_ParameterCountFollowsTheFormula()
    {
        using var model = new DiffCutSegmentation<double>(Architecture(64), options: Tiny());
        model.Predict(Image(64));
        Assert.Equal(DiffCutNetwork<double>.ParameterCount(DiffCutSegmentation<double>.Configuration(Tiny())), (long)model.ParameterCount);
    }

    [Fact]
    public void Predict_ScoresEachSegment_AtTheInputResolution()
    {
        using var model = new DiffCutSegmentation<double>(Architecture(48), options: Tiny());
        var output = model.Predict(Image(48));
        Assert.Equal(new[] { 1, 6, 48, 48 }, output.Shape.ToArray());
        var values = output.ToArray();
        Assert.All(values, v => Assert.False(double.IsNaN(v) || double.IsInfinity(v)));
        // Channel 0 is the largest segment: a real score (a cosine of normalized features), never the -2 filler.
        Assert.All(values.Take(48 * 48), v => Assert.InRange(v, -1.0001, 1.0001));
        Assert.False(model.SupportsTraining);
    }

    [Fact]
    public void RecursiveCut_SeparatesTwoClusters()
    {
        using var model = new DiffCutSegmentation<double>(Architecture(64), options: Tiny());
        // Two orthogonal feature directions on the left and right halves of a 4x4 grid.
        var features = new double[2, 16];
        for (int j = 0; j < 16; j++)
        {
            bool left = j % 4 < 2;
            features[0, j] = left ? 1 : 0.05;
            features[1, j] = left ? 0.05 : 1;
        }
        var (scores, segments) = model.Network.Segment(features, 4);
        Assert.Equal(2, segments);
        // Away from the seam, each half of the 16x16 grid prefers one segment, a different one on each side.
        int Winner(int x) => scores[0][5, x] > scores[1][5, x] ? 0 : 1;
        for (int x = 1; x < 6; x++) Assert.Equal(Winner(0), Winner(x));
        for (int x = 11; x < 16; x++) Assert.Equal(Winner(15), Winner(x));
        Assert.NotEqual(Winner(0), Winner(15));
    }
}
