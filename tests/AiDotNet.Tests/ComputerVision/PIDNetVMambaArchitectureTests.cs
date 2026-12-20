using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.ComputerVision.Segmentation.Common;
using AiDotNet.ComputerVision.Segmentation.Efficient;
using AiDotNet.ComputerVision.Segmentation.Mamba;
using AiDotNet.Enums;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.ComputerVision;

/// <summary>
/// PIDNet and VMamba build their papers' networks (#3064): the official code's parameter counts, the counting formula
/// checked against built networks, output shapes, and a training step through the paper objectives.
/// </summary>
public class PIDNetVMambaArchitectureTests
{
    private static AiDotNet.Tensors.Engines.IEngine Engine => AiDotNet.Tensors.Engines.AiDotNetEngine.Current;

    private static NeuralNetworkArchitecture<double> Architecture(int height, int width, int channels, int classes) =>
        new(InputType.ThreeDimensional, NeuralNetworkTaskType.MultiClassClassification, NetworkComplexity.Deep,
            inputSize: 0, inputHeight: height, inputWidth: width, inputDepth: channels, outputSize: classes);

    private static Tensor<double> Pattern(params int[] shape)
    {
        int count = shape.Aggregate(1, (a, b) => a * b);
        var values = new double[count];
        for (int i = 0; i < count; i++) values[i] = 0.5 + 0.5 * Math.Sin(0.1 * i + 0.3);
        return new Tensor<double>(values, shape);
    }

    // Class labels [B, H, W] in vertical bands, so the label map has boundaries.
    private static Tensor<double> Bands(int batch, int height, int width, int classes)
    {
        var values = new double[batch * height * width];
        for (int i = 0; i < values.Length; i++) values[i] = (i % width) * classes / width;
        return new Tensor<double>(values, new[] { batch, height, width });
    }

    private static void AssertFinite(IEnumerable<double> values, string what)
    {
        foreach (var v in values) Assert.False(double.IsNaN(v) || double.IsInfinity(v), $"{what} holds a non-finite value.");
    }

    // The trainable parameters: the library's ParameterCount also counts each batch norm's two running-statistic
    // buffers, which torch's parameters() leaves out.
    private static long Count(IEnumerable<LayerBase<double>> layers) => layers.Sum(l => l.ParameterCount) - Statistics(layers);

    private static long Statistics(IEnumerable<LayerBase<double>> layers)
        => layers.OfType<BatchNormalizationLayer<double>>().Sum(b => 2L * b.GetGamma().Length);

    // ---------------------------------------------------------------- PIDNet

    // The official models/pidnet.py, counted with torch 2.x: sum(p.numel()) of PIDNet(..., num_classes=19) with
    // augment=True (get_seg_model, the training model) and augment=False (get_pred_model).
    [Theory]
    [InlineData(PIDNetModelSize.Small, 7_720_935L, 7_625_715L, 7.6)]
    [InlineData(PIDNetModelSize.Medium, 28_763_111L, 28_538_515L, 28.5)]
    [InlineData(PIDNetModelSize.Large, 37_314_311L, 36_939_571L, 36.9)]
    public void PIDNet_ParameterCount_MatchesTheOfficialCode(PIDNetModelSize size, long training, long inference, double millions)
    {
        var c = PIDNetConfiguration.For(size, 3, 19);
        Assert.Equal(training, PIDNetNetwork<double>.ParameterCount(c));
        Assert.Equal(inference, PIDNetNetwork<double>.ParameterCount(c, withTrainingHeads: false));
        // The paper reports 7.6M (S), 34.4M (M) and 36.9M (L); the released code's PIDNet-M is 28.5M.
        Assert.Equal(millions, Math.Round(inference / 1e6, 1));
    }

    [Theory]
    [InlineData(2, 3)]
    [InlineData(3, 4)]
    public void PIDNet_CountingFormula_MatchesTheBuiltNetwork(int m, int n)
    {
        var c = new PIDNetConfiguration { Channels = 3, Classes = 5, Planes = 4, M = m, N = n, PpmPlanes = 8, HeadPlanes = 8 };
        var layers = new List<LayerBase<double>>();
        var network = new PIDNetNetwork<double>(Engine, layers, c);
        Assert.Equal(PIDNetNetwork<double>.ParameterCount(c), Count(layers));

        var (main, detail, boundary) = network.Forward(Pattern(2, 3, 64, 48), withAuxiliary: true);
        Assert.Equal(new[] { 2, 5, 8, 6 }, main.Shape.ToArray());
        Assert.NotNull(detail);
        Assert.NotNull(boundary);
        Assert.Equal(new[] { 2, 5, 8, 6 }, detail.Shape.ToArray());
        Assert.Equal(new[] { 2, 1, 8, 6 }, boundary.Shape.ToArray());
        AssertFinite(main.ToArray(), "PIDNet logits");
    }

    [Fact]
    public void PIDNet_Model_BuildsTheOfficialNetwork_AndPredictsAtTheImageSize()
    {
        var model = new PIDNet<double>(Architecture(64, 64, 3, 19));
        Assert.Equal(PIDNetModelSize.Small, model.ModelSize);
        // Plus the batch norms' running statistics: 24,832 buffers in torch's PIDNet-S (augment=True) too.
        Assert.Equal(24_832L, Statistics(model.Layers.OfType<LayerBase<double>>()));
        Assert.Equal(PIDNetNetwork<double>.ParameterCount(PIDNetConfiguration.For(PIDNetModelSize.Small, 3, 19)) + 24_832L,
            model.GetParameterCount());
        Assert.Equal(new[] { 1, 19, 64, 64 }, model.Predict(Pattern(1, 3, 64, 64)).Shape.ToArray());
    }

    [Fact]
    public void PIDNet_TrainStep_OnThePaperObjective_ChangesThePrediction()
    {
        var model = new PIDNet<double>(Architecture(64, 64, 3, 4), options: new PIDNetOptions { NumClasses = 4 });
        var input = Pattern(2, 3, 64, 64);
        var before = model.Predict(input).ToArray();
        model.Train(input, Bands(2, 64, 64, 4));
        var after = model.Predict(input).ToArray();
        AssertFinite(after, "PIDNet after a step");
        AssertFinite(model.GetParameters().ToArray(), "PIDNet's parameters after a step");
        Assert.NotEqual(before, after);
        Assert.True(model.GetLastLoss() is var loss && !double.IsNaN(loss) && loss > 0, "The objective is positive and finite.");
    }

    [Fact]
    public void PIDNet_TrainStep_AcceptsOneHotTargets_AndHonoursTheIgnoredLabel()
    {
        var model = new PIDNet<double>(Architecture(32, 32, 3, 3), options: new PIDNetOptions { NumClasses = 3, IgnoreIndex = 255 });
        var labels = Bands(1, 32, 32, 3);
        var withIgnored = labels.ToArray();
        for (int i = 0; i < 64; i++) withIgnored[i] = 255;
        model.Train(Pattern(1, 3, 32, 32), new Tensor<double>(withIgnored, new[] { 1, 32, 32 }));
        model.Train(Pattern(1, 3, 32, 32), SegmentationTargets.OneHot(Engine, new[] { 1, 3, 32, 32 }, labels));
        Assert.Throws<ArgumentException>(() => model.Train(Pattern(1, 3, 32, 32), new Tensor<double>(
            Enumerable.Repeat(7.0, 32 * 32).ToArray(), new[] { 1, 32, 32 })));
    }

    [Fact]
    public void PIDNetObjective_Ohem_KeepsThePixelsBelowTheThreshold()
    {
        // With fewer pixels than min_kept, the threshold is max(largest probability, 0.9).
        var kept = PIDNetObjective<double>.Ohem(new[] { 0.2, 0.95, 0.5, 0.99, 0.1 }, new[] { true, true, true, true, false });
        Assert.Equal(new[] { true, true, true, false, false }, kept);
        var confident = PIDNetObjective<double>.Ohem(new[] { 0.3, 0.8 }, new[] { true, true });
        Assert.Equal(new[] { true, true }, confident);
    }

    [Fact]
    public void PIDNetObjective_BoundaryLabels_AreDilatedTransitionsAwayFromTheBorder()
    {
        int h = 20, w = 20;
        var labels = new int[h * w];
        for (int i = 0; i < labels.Length; i++) labels[i] = i % w < 10 ? 0 : 1;
        var edges = PIDNetObjective<double>.BoundaryLabels(labels, 1, h, w);
        // The transitions are at x = 9 (9 differs from 10) in rows 6..13, inside the cleared 6-pixel border; the 4x4
        // dilation (offsets -2..1) spreads them to x 8..11 and rows 5..15.
        for (int y = 0; y < h; y++)
            for (int x = 0; x < w; x++)
                Assert.Equal(x >= 8 && x <= 11 && y >= 5 && y <= 15, edges[y * w + x]);
    }

    // ---------------------------------------------------------------- VMamba

    // The official Backbone_VSSM (classification/models/vmamba.py) built with each segmentation config's settings,
    // counted with torch 2.x, plus mmseg's UPerHead (channels 512) and FCNHead (256) for 150 classes.
    [Theory]
    [InlineData(VMambaModelSize.Tiny, 61_902_572L, 62)]
    [InlineData(VMambaModelSize.Small, 81_801_260L, 82)]
    [InlineData(VMambaModelSize.Base, 122_069_292L, 122)]
    public void VMamba_ParameterCount_MatchesTheOfficialCode(VMambaModelSize size, long expected, int published)
    {
        long count = VMambaNetwork<double>.ParameterCount(VMambaConfiguration.For(size, 3, 150, 0.1));
        Assert.Equal(expected, count);
        Assert.Equal(published, (int)Math.Round(count / 1e6));
    }

    private static VMambaConfiguration Tiny(int classes) => new()
    {
        Channels = 3, Classes = classes, Dim = 8, Depths = new[] { 1, 1, 2, 1 }, SsmRatio = 2.0, StateDim = 2,
        HeadChannels = 16, AuxiliaryChannels = 8, DropPathRate = 0.1,
    };

    [Fact]
    public void VMamba_CountingFormula_MatchesTheBuiltNetwork()
    {
        var c = Tiny(5);
        var layers = new List<LayerBase<double>>();
        var network = new VMambaNetwork<double>(Engine, layers, c);
        network.InitializeLikeReference(new Random(3));
        Assert.Equal(VMambaNetwork<double>.ParameterCount(c), Count(layers));

        var (logits, auxiliary) = network.Forward(Pattern(2, 3, 64, 48), training: false, new Random(1), withAuxiliary: true);
        Assert.Equal(new[] { 2, 5, 16, 12 }, logits.Shape.ToArray());
        Assert.NotNull(auxiliary);
        Assert.Equal(new[] { 2, 5, 4, 3 }, auxiliary.Shape.ToArray());
        AssertFinite(logits.ToArray(), "VMamba logits");
    }

    [Fact]
    public void VMamba_CrossScan_SeesTheWholeMap()
    {
        // A change at one corner reaches the opposite corner of the stage-1 map through the 2D selective scan.
        var layers = new List<LayerBase<double>>();
        var network = new VMambaNetwork<double>(Engine, layers, Tiny(3));
        network.InitializeLikeReference(new Random(5));
        var image = Pattern(1, 3, 32, 32);
        var changed = image.ToArray();
        changed[0] += 1.0;
        var a = network.Features(image, false, new Random(1))[0];
        var b = network.Features(new Tensor<double>(changed, new[] { 1, 3, 32, 32 }), false, new Random(1))[0];
        int side = a.Shape[2];
        double difference = 0;
        for (int ch = 0; ch < a.Shape[1]; ch++)
            difference += Math.Abs(a[0, ch, side - 1, side - 1] - b[0, ch, side - 1, side - 1]);
        Assert.True(difference > 1e-9, "The far corner did not see the change.");
    }

    [Fact]
    public void VMamba_TrainStep_OnTheDecodeAndAuxiliaryHeads_ChangesThePrediction()
    {
        var options = new VMambaOptions { NumClasses = 4, NetworkConfiguration = Tiny(4) };
        var model = new VMamba<double>(Architecture(32, 32, 3, 4), options: options);
        Assert.Equal(VMambaNetwork<double>.ParameterCount(Tiny(4)), Count(model.Layers.OfType<LayerBase<double>>()));
        var input = Pattern(2, 3, 32, 32);
        var before = model.Predict(input).ToArray();
        Assert.Equal(2 * 4 * 32 * 32, before.Length);
        model.Train(input, Bands(2, 32, 32, 4));
        var after = model.Predict(input).ToArray();
        AssertFinite(after, "VMamba after a step");
        AssertFinite(model.GetParameters().ToArray(), "VMamba's parameters after a step");
        Assert.NotEqual(before, after);
    }

    [Fact]
    public void VMamba_DefaultOptions_AreTheTinySegmentationConfig()
    {
        var c = VMambaConfiguration.For(new VMambaOptions().ModelSize, 3, new VMambaOptions().NumClasses, new VMambaOptions().DropRate);
        Assert.Equal(96, c.Dim);
        Assert.Equal(new[] { 2, 2, 8, 2 }, c.Depths);
        Assert.Equal(1.0, c.SsmRatio);
        Assert.Equal(1, c.StateDim);
        Assert.Equal(0.2, c.DropPathRate);
        Assert.Equal(512, c.HeadChannels);
        Assert.Equal(150, c.Classes);
        Assert.Equal(0.1, c.HeadDropout);
    }
}
