using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.ComputerVision.Segmentation;
using AiDotNet.ComputerVision.Segmentation.Common;
using AiDotNet.ComputerVision.Segmentation.Semantic;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.ComputerVision;

/// <summary>
/// The decode heads of SegFormer (All-MLP head), InternImage / ViT-Adapter / ViT-CoMer (UperNet) and the
/// parameter-free segmenters of DiffCut and DiffSeg: analytic parameter counts of the paper configurations against the
/// published figures, the same formulas against the built networks, output shapes, and a training step.
/// </summary>
public class SemanticDecodeHeadReferenceTests
{
    private static AiDotNet.Tensors.Engines.IEngine Engine => AiDotNet.Tensors.Engines.AiDotNetEngine.Current;

    private static NeuralNetworkArchitecture<double> Architecture(int size, int classes) =>
        new(InputType.ThreeDimensional, NeuralNetworkTaskType.MultiClassClassification, NetworkComplexity.Deep,
            inputSize: 0, inputHeight: size, inputWidth: size, inputDepth: 3, outputSize: classes);

    private static Tensor<double> Pattern(params int[] shape)
    {
        int count = shape.Aggregate(1, (a, b) => a * b);
        var values = new double[count];
        for (int i = 0; i < count; i++) values[i] = 0.5 + 0.5 * Math.Sin(0.37 * i + 0.3) * Math.Cos(0.011 * i);
        return new Tensor<double>(values, shape);
    }

    private static Tensor<double> OneHotTarget(int classes, int size)
    {
        var labels = new double[size * size];
        for (int i = 0; i < labels.Length; i++) labels[i] = (i % size < size / 2 ? 0 : 1) + (i / size < size / 2 ? 0 : 1) * (classes > 2 ? 1 : 0);
        return SegmentationTargets.OneHot(Engine, new[] { 1, classes, size, size }, new Tensor<double>(labels, new[] { 1, size, size }));
    }

    // Parameters as PyTorch counts them. A BatchNormalizationLayer's parameter vector also carries its running mean and
    // variance (PyTorch buffers, not parameters), so it holds 4 values per channel where PyTorch counts 2.
    private static long Count(IEnumerable<ILayer<double>> layers)
        => layers.Sum(l => l is BatchNormalizationLayer<double> ? (long)l.ParameterCount / 2 : l.ParameterCount);

    private static long RawCount(IEnumerable<ILayer<double>> layers) => layers.Sum(l => (long)l.ParameterCount);

    private static void AssertTrainingStepMovesPredictions(NeuralNetworkBase<double> model, int classes, int size)
    {
        var input = Pattern(1, 3, size, size);
        var before = model.Predict(input).ToArray();
        Assert.Equal(classes * size * size, before.Length);
        Assert.All(before, v => Assert.True(!double.IsNaN(v) && !double.IsInfinity(v)));
        model.Train(input, OneHotTarget(classes, size));
        var after = model.Predict(input).ToArray();
        Assert.All(after, v => Assert.True(!double.IsNaN(v) && !double.IsInfinity(v)));
        Assert.NotEqual(before, after);
        Assert.All(model.GetParameters().ToArray(), v => Assert.True(!double.IsNaN(v) && !double.IsInfinity(v)));
    }

    // ---------------------------------------------------------------- SegFormer

    // Xie et al. 2021, Table 1 (decoder parameters, M): B0 0.4, B1 0.6, B2-B5 3.3 for the 150-class ADE20K head.
    [Theory]
    [InlineData(SegFormerModelSize.B0, 0.4)]
    [InlineData(SegFormerModelSize.B1, 0.6)]
    [InlineData(SegFormerModelSize.B2, 3.3)]
    [InlineData(SegFormerModelSize.B3, 3.3)]
    [InlineData(SegFormerModelSize.B4, 3.3)]
    [InlineData(SegFormerModelSize.B5, 3.3)]
    public void SegFormerHead_PaperConfig_MatchesThePublishedDecoderSize(SegFormerModelSize size, double publishedMillions)
    {
        var (dims, decoder) = SegFormer<double>.HeadConfig(size);
        long count = SegFormerHead<double>.ParameterCount(dims, decoder, 150);
        Assert.Equal(publishedMillions, Math.Round(count / 1e6, 1));
    }

    [Fact(Timeout = 300000)]
    public async System.Threading.Tasks.Task SegFormer_HeadCountIsTheFormula_AndATrainingStepMovesPredictions()
    {
        await System.Threading.Tasks.Task.Yield();
        var model = new SegFormer<double>(Architecture(32, 3), options: new SegFormerOptions { NumClasses = 3, ModelSize = SegFormerModelSize.B0, DropRate = 0.0 });
        var (dims, decoder) = SegFormer<double>.HeadConfig(SegFormerModelSize.B0);
        int encoderEnd = SegFormer<double>.StageEnds(new[] { 2, 2, 2, 2 })[3];
        Assert.Equal(encoderEnd + 4 + 2 + 1, model.Layers.Count);
        Assert.Equal(SegFormerHead<double>.ParameterCount(dims, decoder, 3), Count(model.Layers.Skip(encoderEnd)));
        Assert.Equal(model.GetParameterCount(), RawCount(model.Layers));
        AssertTrainingStepMovesPredictions(model, 3, 32);
    }

    // ---------------------------------------------------------------- UperNet (InternImage, ViT-Adapter, ViT-CoMer)

    // Wang et al. 2023: UperNet totals (Table 4, ADE20K) and backbone totals (Table 1, ImageNet), in M. The backbone
    // figure includes InternImage's classifier (a 1x1 conv to 1.5x the last width with BN, and a 1000-way linear), which
    // the segmentation model drops, so the decode + auxiliary heads are seg - (cls - classifier). Both published figures
    // are rounded to whole millions, so the head is known only to within 1M; that tolerance is the paper's rounding,
    // and the exact count is proven against the built head by the tiny-configuration tests below.
    [Theory]
    [InlineData(InternImageModelSize.Tiny, 59, 30)]
    [InlineData(InternImageModelSize.Small, 80, 50)]
    [InlineData(InternImageModelSize.Base, 128, 97)]
    [InlineData(InternImageModelSize.XL, 368, 335)]
    public void InternImageUperNet_PaperConfig_MatchesThePublishedTotals(InternImageModelSize size, int segMillions, int clsMillions)
    {
        var (dims, decoder) = InternImage<double>.HeadConfig(size);
        Assert.Equal(512, decoder);
        long heads = UPerNetParameterCount.Head(dims, decoder, 150, 4) + UPerNetParameterCount.AuxiliaryHead(dims[2], 256, 150);
        long last = dims[3], hidden = last * 3 / 2;
        long classifier = last * hidden + 2 * hidden + hidden * 1000 + 1000;
        double implied = segMillions * 1e6 - (clsMillions * 1e6 - classifier);
        Assert.True(Math.Abs(heads - implied) <= 1e6, $"{size}: heads {heads} vs published {implied}");
    }

    // mmseg's UPerHead for the reference ViT-Adapter / ViT-CoMer configs (in_channels = [D]*4, channels = 512).
    [Theory]
    [InlineData(192, 27_614_358L)]
    [InlineData(384, 29_187_222L)]
    [InlineData(768, 32_332_950L)]
    [InlineData(1024, 34_430_102L)]
    public void UPerHead_ForThePlainViTPyramid_CountsLikeMmseg(int dim, long expected)
        => Assert.Equal(expected, UPerNetParameterCount.Head(new[] { dim, dim, dim, dim }, 512, 150, 4));

    // Tiny configurations through the internal width overloads: the paper's topology (every stage, the full UperNet
    // head) at widths that fit a unit test; the presets above are counted analytically and never built.
    [Fact(Timeout = 300000)]
    public async System.Threading.Tasks.Task InternImage_HeadCountIsTheFormula_AndATrainingStepMovesPredictions()
    {
        await System.Threading.Tasks.Task.Yield();
        int[] dims = { 16, 32, 64, 128 }, depths = { 1, 1, 1, 1 };
        var model = InternImage<double>.WithWidths(Architecture(32, 2), new InternImageOptions { NumClasses = 2, DropRate = 0.0 }, dims, depths, 16);
        int encoderEnd = InternImage<double>.StageEnds(depths)[3];
        // UperNet's layers: 4 PPM ConvModules, the PPM bottleneck, 3 laterals, 3 FPN convs, the FPN bottleneck (each
        // conv + BatchNorm) and the classifier.
        Assert.Equal(encoderEnd + 2 * (4 + 1 + 3 + 3 + 1) + 1, model.Layers.Count);
        Assert.Equal(UPerNetParameterCount.Head(dims, 16, 2, 4), Count(model.Layers.Skip(encoderEnd)));
        Assert.Equal(model.GetParameterCount(), RawCount(model.Layers));
        AssertTrainingStepMovesPredictions(model, 2, 32);
    }

    [Fact(Timeout = 300000)]
    public async System.Threading.Tasks.Task ViTAdapter_HeadCountIsTheFormula_AndATrainingStepMovesPredictions()
    {
        await System.Threading.Tasks.Task.Yield();
        var (_, decoder) = ViTAdapter<double>.HeadConfig(ViTAdapterModelSize.Small);
        Assert.Equal(512, decoder);
        int[] depths = { 1, 1, 1, 1 };
        var model = ViTAdapter<double>.WithWidths(Architecture(32, 2), new ViTAdapterOptions { NumClasses = 2, DropRate = 0.0 }, 32, depths, 16);
        int encoderEnd = ViTAdapter<double>.StageEnds(depths)[3];
        Assert.Equal(UPerNetParameterCount.Head(ViTAdapter<double>.StageChannels(32), 16, 2, 4), Count(model.Layers.Skip(encoderEnd)));
        Assert.Equal(model.GetParameterCount(), RawCount(model.Layers));
        AssertTrainingStepMovesPredictions(model, 2, 32);
    }

    [Fact(Timeout = 300000)]
    public async System.Threading.Tasks.Task ViTCoMer_HeadCountIsTheFormula_AndATrainingStepMovesPredictions()
    {
        await System.Threading.Tasks.Task.Yield();
        var (_, decoder) = ViTCoMer<double>.HeadConfig(ViTCoMerModelSize.Small);
        Assert.Equal(512, decoder);
        var layer = new ViTCoMerSegmentationLayer<double>(3, 32, 32, 16, new[] { 8, 12, 16, 24 }, new[] { 1, 1, 1, 1 }, 8, 2, 0.0);
        Assert.Equal(UPerNetParameterCount.Head(new[] { 8, 12, 16, 24 }, 8, 2, 4), Count(layer.DecodeLayers));
        var model = new ViTCoMer<double>(new NeuralNetworkArchitecture<double>(InputType.ThreeDimensional,
                NeuralNetworkTaskType.ImageSegmentation, inputHeight: 32, inputWidth: 32, inputDepth: 3, outputSize: 2,
                layers: new List<ILayer<double>> { layer }),
            options: new ViTCoMerOptions { NumClasses = 2, ModelSize = ViTCoMerModelSize.Small, DropRate = 0.0 });
        Assert.Equal(new[] { 2, 8, 8 }, layer.GetOutputShape());
        AssertTrainingStepMovesPredictions(model, 2, 32);
    }

    // ---------------------------------------------------------------- DiffCut, DiffSeg (no learned decoder)

    [Fact(Timeout = 300000)]
    public async System.Threading.Tasks.Task DiffCut_HasNoDecoderParameters_AndATrainingStepMovesPredictions()
    {
        await System.Threading.Tasks.Task.Yield();
        var model = new DiffCut<double>(Architecture(64, 3), options: new DiffCutOptions { NumClasses = 3, DropRate = 0.0 });
        var encoder = LayerHelper<double>.CreateDiffCutEncoderLayers(3, 64, 64, new[] { 64, 128, 256, 512 }, new[] { 2, 2, 4, 2 }).ToList();
        Assert.Equal(encoder.Count, model.Layers.Count);
        Assert.Equal(model.GetParameterCount(), RawCount(model.Layers));
        AssertTrainingStepMovesPredictions(model, 3, 64);
    }

    [Fact]
    public void DiffCutNormalizedCut_SeparatesTwoDisconnectedGroups()
    {
        // Six patches in two groups of orthogonal unit features: one cut, NCut 0, then nothing left to cut.
        int c = 2, n = 6;
        var features = new double[c * n];
        for (int j = 0; j < n; j++) features[(j < 3 ? 0 : 1) * n + j] = 1;
        var labels = DiffCutRecursiveNormalizedCut.Segment(features, c, n, DiffCutRecursiveNormalizedCut.Tau, DiffCutRecursiveNormalizedCut.Alpha, out int count);
        Assert.Equal(2, count);
        Assert.Single(labels.Take(3).Distinct());
        Assert.Single(labels.Skip(3).Distinct());
        Assert.NotEqual(labels[0], labels[5]);
    }

    [Fact(Timeout = 300000)]
    public async System.Threading.Tasks.Task DiffSeg_HasNoDecoderParameters_AndATrainingStepMovesPredictions()
    {
        await System.Threading.Tasks.Task.Yield();
        var model = new DiffSeg<double>(Architecture(64, 3), options: new DiffSegOptions { NumClasses = 3, DropRate = 0.0 });
        Assert.Equal(DiffSeg<double>.StageEnds(new[] { 2, 2, 2, 2 })[3], model.Layers.Count);
        Assert.Equal(model.GetParameterCount(), RawCount(model.Layers));
        AssertTrainingStepMovesPredictions(model, 3, 64);
    }

    [Fact]
    public void DiffSegMerging_KeepsOneMapPerDistinctAttentionPattern()
    {
        // Four queries on a 2x2 grid: the first two attend to the left column, the others to the right.
        int n = 4;
        var left = new[] { 0.49, 0.01, 0.49, 0.01 };
        var right = new[] { 0.01, 0.49, 0.01, 0.49 };
        var attention = left.Concat(left).Concat(right).Concat(right).ToArray();
        var weights = DiffSegAttentionMerging.MergeWeights(attention, 2, 2, refine: true, out int count);
        Assert.Equal(2, count);
        Assert.Equal(new[] { 0.5, 0.5, 0, 0, 0, 0, 0.5, 0.5 }, weights);
        Assert.Equal(n * count, weights.Length);
    }
}
