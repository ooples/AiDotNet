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
/// training-free pipelines of DiffCut and DiffSeg: analytic parameter counts of the paper configurations against the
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
        // The learned tensors only: BatchNorm's running statistics also move in a training forward, so a predictions
        // change alone does not show the optimizer stepped.
        var weightsBefore = TrainableValues(model);
        model.Train(input, OneHotTarget(classes, size));
        Assert.NotEqual(weightsBefore, TrainableValues(model));
        var after = model.Predict(input).ToArray();
        Assert.All(after, v => Assert.True(!double.IsNaN(v) && !double.IsInfinity(v)));
        Assert.NotEqual(before, after);
        Assert.All(model.GetParameters().ToArray(), v => Assert.True(!double.IsNaN(v) && !double.IsInfinity(v)));
    }

    private static double[] TrainableValues(NeuralNetworkBase<double> model)
        => AiDotNet.Training.TapeTrainingStep<double>.CollectParameters(model.Layers, -1).SelectMany(p => p.ToArray()).ToArray();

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

    private static DiffCutOptions TinyDiffCut() => new()
    {
        NumClasses = 6, Seed = 3,
        ImageSize = 64, VaeBaseChannels = 32, BlockChannels = new[] { 32, 64 }, TransformerDepths = new[] { 0, 1 },
        AttentionHeadDimension = 32, ContextDimension = 32, PooledTextDimension = 32, AddTimeDimension = 16, MaskSize = 16,
    };

    private static DiffSegOptions TinyDiffSeg() => new()
    {
        NumClasses = 6, Seed = 3,
        ImageSize = 64, VaeBaseChannels = 32, BaseChannels = 32, ChannelMultipliers = new[] { 1, 2 },
        AttentionHeadCount = 2, ContextDimension = 32, AnchorsPerSide = 4,
    };

    // Two flat halves: something to separate.
    private static Tensor<double> Halves(int size)
    {
        var values = new double[3 * size * size];
        for (int c = 0; c < 3; c++)
            for (int y = 0; y < size; y++)
                for (int x = 0; x < size; x++)
                    values[(c * size + y) * size + x] = x < size / 2 ? 0.1 + 0.2 * c : 0.9 - 0.3 * c + 0.01 * Math.Sin(y);
        return new Tensor<double>(values, new[] { 1, 3, size, size });
    }

    [Fact]
    public void DiffCut_PaperConfig_IsTheSsd1BEncoderAndSdxlVae()
    {
        var c = DiffCut<double>.Configuration(new DiffCutOptions());
        Assert.Equal(413_179_520L, AiDotNet.ComputerVision.Segmentation.Diffusion.DiffCutNetwork<double>.UNetParameterCount(c));
        Assert.Equal(34_163_664L, AiDotNet.ComputerVision.Segmentation.Diffusion.DiffCutNetwork<double>.VaeParameterCount(c));
        Assert.Equal(1024, c.ImageSize);
        Assert.Equal(new[] { 320, 640, 1280 }, c.BlockChannels);
    }

    [Fact(Timeout = 300000)]
    public async System.Threading.Tasks.Task DiffCut_TinyCountIsTheFormula_AndTheOutputScoresSegmentsAtInputResolution()
    {
        await System.Threading.Tasks.Task.Yield();
        using var model = new DiffCut<double>(Architecture(48, 6), options: TinyDiffCut());
        var output = model.Predict(Halves(48));
        Assert.Equal(AiDotNet.ComputerVision.Segmentation.Diffusion.DiffCutNetwork<double>.ParameterCount(DiffCut<double>.Configuration(TinyDiffCut())),
            (long)model.ParameterCount);
        Assert.Equal(new[] { 1, 6, 48, 48 }, output.Shape.ToArray());
        var values = output.ToArray();
        Assert.All(values, v => Assert.False(double.IsNaN(v) || double.IsInfinity(v)));
        // Channel 0 is the largest segment: a cosine of normalized features, never the -2 filler.
        Assert.All(values.Take(48 * 48), v => Assert.InRange(v, -1.0001, 1.0001));
        Assert.False(model.SupportsTraining);
        Assert.Throws<NotSupportedException>(() => model.Train(Halves(48), output));
    }

    [Fact]
    public void DiffSeg_PaperConfig_IsTheSdV14UNetAndVae()
    {
        var c = DiffSeg<double>.Configuration(new DiffSegOptions());
        // diffusers UNet2DConditionModel from the CompVis/stable-diffusion-v1-4 unet config: 859,520,964.
        Assert.Equal(859_520_964L, DiffSegNetwork<double>.UNetParameterCount(c));
        // The SD VAE's encoder (34,163,592) and quant_conv (72).
        Assert.Equal(34_163_664L, DiffSegNetwork<double>.VaeParameterCount(c));
        Assert.Equal(64, c.LatentSize);
        Assert.Equal(300, c.Timestep);
    }

    [Fact(Timeout = 300000)]
    public async System.Threading.Tasks.Task DiffSeg_TinyUNetIsTheLibrarySdUNet_AndItsCountIsTheFormula()
    {
        await System.Threading.Tasks.Task.Yield();
        var c = DiffSeg<double>.Configuration(TinyDiffSeg());
        // The library's SD U-Net at the same tiny widths (attention at the first level and the middle, as SD v1.x).
        var unet = new AiDotNet.Diffusion.NoisePredictors.UNetNoisePredictor<double>(inputChannels: 4, baseChannels: 32,
            channelMultipliers: new[] { 1, 2 }, numResBlocks: 2, attentionResolutions: new[] { 1 }, contextDim: 32, numHeads: 2,
            inputHeight: 8, seed: 3);
        unet.PredictNoise(new Tensor<double>(new[] { 1, 4, 8, 8 }), 300, new Tensor<double>(new[] { 1, 77, 32 }));
        Assert.Equal(DiffSegNetwork<double>.UNetParameterCount(c), unet.ParameterCount);

        using var model = new DiffSeg<double>(Architecture(64, 6), options: TinyDiffSeg());
        var output = model.Predict(Halves(64));
        Assert.Equal(DiffSegNetwork<double>.ParameterCount(c), (long)model.ParameterCount);
        Assert.Equal(new[] { 1, 6, 64, 64 }, output.Shape.ToArray());
        Assert.All(output.ToArray(), v => Assert.False(double.IsNaN(v) || double.IsInfinity(v)));
        Assert.False(model.SupportsTraining);
        Assert.Throws<NotSupportedException>(() => model.Train(Halves(64), output));
    }

    [Fact(Timeout = 300000)]
    public async System.Threading.Tasks.Task DiffSeg_FirstMultiplierAboveOne_OutputLayersTakeTheLastUpBlocksWidth()
    {
        await System.Threading.Tasks.Task.Yield();
        var options = TinyDiffSeg();
        options.ChannelMultipliers = new[] { 2, 4 };
        using var model = new DiffSeg<double>(Architecture(64, 6), options: options);
        var output = model.Predict(Halves(64));
        Assert.Equal(new[] { 1, 6, 64, 64 }, output.Shape.ToArray());
        Assert.Equal(DiffSegNetwork<double>.ParameterCount(DiffSeg<double>.Configuration(options)), (long)model.ParameterCount);
    }

    [Fact(Timeout = 300000)]
    public async System.Threading.Tasks.Task DiffSeg_TapsOneHeadAveragedSelfAttentionMapPerResolution()
    {
        await System.Threading.Tasks.Task.Yield();
        using var model = new DiffSeg<double>(Architecture(64, 6), options: TinyDiffSeg());
        var maps = model.Network.AttentionMaps(Halves(64));
        // Latent 8x8: the first level's five transformers (2 down, 3 up) at 8x8, the middle one at 4x4.
        Assert.Equal(new[] { 64, 16 }, maps.Select(m => m.Shape[1]).ToArray());
        foreach (var map in maps)
        {
            int n = map.Shape[1];
            Assert.Equal(new[] { 1, n, n }, map.Shape.ToArray());
            var values = map.ToArray();
            for (int q = 0; q < n; q++)
                Assert.Equal(1.0, values.Skip(q * n).Take(n).Sum(), 9);
        }
    }

    [Fact(Timeout = 300000)]
    public async System.Threading.Tasks.Task DiffCut_LoadedIntoAnInstanceBuiltWithAnotherTimestep_RunsTheSavedSchedule()
    {
        await System.Threading.Tasks.Task.Yield();
        var saved = TinyDiffCut();
        saved.Timestep = 400;
        saved.Tau = 0.3;
        using var source = new DiffCut<double>(Architecture(48, 6), options: saved);
        var expected = source.Predict(Halves(48)).ToArray();

        var other = TinyDiffCut();
        other.Seed = 11;
        using var target = new DiffCut<double>(Architecture(48, 6), options: other);
        var before = target.Predict(Halves(48)).ToArray();
        target.Deserialize(source.Serialize());

        Assert.Equal(400, target.Network.Configuration.Timestep);
        Assert.Equal(0.3, target.Network.Configuration.Tau);
        Assert.Equal(expected, target.Predict(Halves(48)).ToArray());
        Assert.NotEqual(expected, before);

        // The noise level alone acts: the restored weights at the constructor's timestep answer differently.
        var weightsOnly = TinyDiffCut();
        using var reference = new DiffCut<double>(Architecture(48, 6), options: weightsOnly);
        reference.Deserialize(source.Serialize());
        reference.Network.Reconfigure(DiffCut<double>.Configuration(TinyDiffCut()) with { Tau = 0.3 });
        Assert.NotEqual(expected, reference.Predict(Halves(48)).ToArray());
    }

    [Fact(Timeout = 300000)]
    public async System.Threading.Tasks.Task DiffSeg_LoadedIntoAnInstanceBuiltWithOtherSettings_RunsTheSavedConfiguration()
    {
        await System.Threading.Tasks.Task.Yield();
        var saved = TinyDiffSeg();
        saved.Timestep = 120;
        saved.KlThresholds = new[] { 0.5, 1.5 };
        saved.AnchorsPerSide = 2;
        saved.Refine = false;
        using var source = new DiffSeg<double>(Architecture(64, 6), options: saved);
        var expected = source.Predict(Halves(64)).ToArray();

        var other = TinyDiffSeg();
        other.Seed = 11;
        using var target = new DiffSeg<double>(Architecture(64, 6), options: other);
        target.Deserialize(source.Serialize());

        var c = target.Network.Configuration;
        Assert.Equal(120, c.Timestep);
        Assert.Equal(new[] { 0.5, 1.5 }, c.KlThresholds);
        Assert.Equal(2, c.AnchorsPerSide);
        Assert.False(c.Refine);
        Assert.Equal(expected, target.Predict(Halves(64)).ToArray());
    }

    [Fact]
    public void DiffCutAndDiffSegOptions_RejectInconsistentSizes()
    {
        Assert.Throws<ArgumentException>(() => { var o = TinyDiffCut(); o.BlockChannels = new int[0]; o.TransformerDepths = new int[0]; o.Validate(); });
        Assert.Throws<ArgumentException>(() => { var o = TinyDiffCut(); o.TransformerDepths = new[] { 1 }; o.Validate(); });
        Assert.Throws<ArgumentOutOfRangeException>(() => { var o = TinyDiffCut(); o.Alpha = double.NaN; o.Validate(); });
        Assert.Throws<ArgumentOutOfRangeException>(() => { var o = TinyDiffCut(); o.Tau = double.PositiveInfinity; o.Validate(); });
        Assert.Throws<ArgumentException>(() => { var o = TinyDiffCut(); o.ImageSize = 40; o.Validate(); });
        Assert.Throws<ArgumentException>(() => { var o = TinyDiffCut(); o.AttentionHeadDimension = 48; o.Validate(); });
        Assert.Throws<ArgumentException>(() => { var o = TinyDiffSeg(); o.ChannelMultipliers = new[] { 1 }; o.Validate(); });
        Assert.Throws<ArgumentException>(() => { var o = TinyDiffSeg(); o.ChannelMultipliers = new[] { 1, 0 }; o.Validate(); });
        Assert.Throws<ArgumentException>(() => { var o = TinyDiffSeg(); o.AttentionHeadCount = 3; o.Validate(); });
        Assert.Throws<ArgumentException>(() => { var o = TinyDiffSeg(); o.BaseChannels = 48; o.Validate(); });
        Assert.Throws<ArgumentException>(() => { var o = TinyDiffSeg(); o.ImageSize = 72; o.Validate(); });
        TinyDiffCut().Validate();
        TinyDiffSeg().Validate();
        new DiffCutOptions().Validate();
        new DiffSegOptions().Validate();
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
