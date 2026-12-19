using System;
using System.Linq;
using AiDotNet.ComputerVision.Segmentation.Common;
using AiDotNet.ComputerVision.Segmentation.Foundation;
using AiDotNet.ComputerVision.Segmentation.Video;
using AiDotNet.Enums;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.ComputerVision;

/// <summary>
/// Architecture tests for the query-based mask transformers that share <see cref="MaskQueryArchitecture{T}"/>
/// (#3064 stage 8): Mask DINO, MQ-Former, UNINEXT and UniVS, plus kMaX-DeepLab's shared ResNet-50 backbone.
/// </summary>
/// <remarks>
/// The paper-configuration parameter counts are computed analytically (the formulas mirror the construction and are
/// proven against <c>GetParameterCount()</c> of tiny built models below) and compared with the reference counts that
/// scratch script <c>counts.py</c> (see the PR) computes on PyTorch's meta device from modules mirroring the official
/// implementations: torchvision's ResNet-50 / Swin, IDEA-Research/MaskDINO's <c>MaskDINOEncoder</c> and
/// <c>MaskDINODecoder</c>, and HuggingFace's port of the official Mask2Former. Foundation-size models are never built.
/// </remarks>
public class MaskQueryTransformerArchitectureTests
{
    // torchvision resnet50 without its classifier.
    private const long ResNet50 = 23_508_032;

    // Mask DINO R50 (maskdino_R50_bs16_50ep_3s_dowsample1_2048.yaml) with 80 classes: 52.1M, the paper's "52M".
    private const long MaskDinoR50Official = 52_111_124;

    // Mask DINO's denoising label embedding (num_classes x 256), used only by its denoising training, which is not built.
    private const long MaskDinoLabelEmbedding = 80 * 256;

    // UNINEXT's visual network at R50 (900 queries, 6 decoder layers, per-layer box heads), 80 classes.
    private const long UninextR50Visual = 48_248_748;

    // MQ-Former with its default Swin-B (window 12) and Mask DINO's segmentation encoder and decoder plus 100
    // learnable queries, 133 classes (no CLIP text tower).
    private const long MqFormerSwinB = 112_651_793;

    // UniVS R50: Mask2Former R50 with 200 queries (HuggingFace Mask2FormerForUniversalSegmentation), 80 classes.
    private const long UniVsR50 = 44_074_577;

    private static NeuralNetworkArchitecture<double> Arch(int size, int classes) =>
        new(InputType.ThreeDimensional, NeuralNetworkTaskType.MultiClassClassification, NetworkComplexity.Deep,
            inputSize: 0, inputHeight: size, inputWidth: size, inputDepth: 3, outputSize: classes);

    private static Tensor<double> Pattern(params int[] shape)
    {
        int count = shape.Aggregate(1, (a, b) => a * b);
        var values = new double[count];
        for (int i = 0; i < count; i++) values[i] = 0.5 + 0.5 * Math.Sin(0.1 * i + 0.3);
        return new Tensor<double>(values, shape);
    }

    private static Tensor<double> Labels(int[] shape, int classes)
    {
        int count = shape.Aggregate(1, (a, b) => a * b);
        var values = new double[count];
        for (int i = 0; i < count; i++) values[i] = Math.Floor(i * 7.0 / 5.0 / 64.0) % classes;
        return new Tensor<double>(values, shape);
    }

    private static MaskTransformerArchitectureOptions Tiny(int extraLevels) => new()
    {
        HiddenDimension = 32,
        MaskDimension = 32,
        DecoderFeedForwardDimension = 64,
        PixelDecoderFeedForwardDimension = 48,
        PixelDecoderLayers = 1,
        DecoderLayers = 2,
        NumHeads = 4,
        NumSamplingPoints = 2,
        ExtraFeatureLevels = extraLevels,
        BackboneChannels = new[] { 32, 64, 128, 256 },
        BackboneDepths = new[] { 1, 1, 1, 1 },
    };

    // ---- paper configurations (analytic, never built) ----

    [Fact]
    public void PaperConfigurations_MatchTheReferenceParameterCounts()
    {
        Assert.Equal(ResNet50, QueryBackbone.ResNetParameterCount(3, new[] { 256, 512, 1024, 2048 }, new[] { 3, 4, 6, 3 }));

        var maskDino = MaskDINO<double>.CreateArchitecture(new MaskDINOOptions(), 800, 1333);
        Assert.Equal(MaskDinoR50Official, maskDino.ParameterCount(3) + MaskDinoLabelEmbedding);

        var uninext = UNINEXT<double>.CreateArchitecture(new UNINEXTOptions(), 800, 1333);
        Assert.Equal(UninextR50Visual, uninext.ParameterCount(3));

        var mq = MixedQueryTransformer<double>.CreateArchitecture(new MixedQueryTransformerOptions(), 1024, 1024);
        Assert.Equal(QueryBackboneKind.Swin, mq.Backbone.Kind);
        Assert.Equal(MqFormerSwinB, mq.ParameterCount(3));

        var univs = UniVS<double>.CreateArchitecture(new UniVSOptions(), 512, 512);
        Assert.Equal(UniVsR50, univs.ParameterCount(3));
    }

    [Fact]
    public void PaperConfigurations_UseThePapersDecoders()
    {
        var maskDino = MaskDINO<double>.CreateArchitecture(new MaskDINOOptions(), 800, 1333);
        Assert.Equal(MaskQueryDecoderKind.Deformable, maskDino.Kind);
        Assert.Equal(300, maskDino.Decoder.SelectedQueries);
        Assert.Equal(9, maskDino.Decoder.Layers);
        Assert.Equal(4, maskDino.PixelDecoder.Levels);

        var mq = MixedQueryTransformer<double>.CreateArchitecture(new MixedQueryTransformerOptions(), 1024, 1024);
        Assert.Equal(300, mq.Decoder.SelectedQueries);
        Assert.Equal(100, mq.Decoder.LearnableQueries);

        var uninext = UNINEXT<double>.CreateArchitecture(new UNINEXTOptions(), 800, 1333);
        Assert.Equal(900, uninext.Decoder.SelectedQueries);
        Assert.Equal(6, uninext.Decoder.Layers);
        Assert.True(uninext.Decoder.PerLayerBoxHeads);

        var univs = UniVS<double>.CreateArchitecture(new UniVSOptions(), 512, 512);
        Assert.Equal(MaskQueryDecoderKind.MaskedAttention, univs.Kind);
        Assert.Equal(200, univs.Decoder.LearnableQueries);
        Assert.Equal(3, univs.PixelDecoder.Levels);
        Assert.Equal(1024, univs.PixelDecoder.FeedForwardDim);
    }

    // ---- tiny built configurations ----

    [Fact]
    public void MaskDINO_TinyConfiguration_ShapeCountAndTraining()
    {
        var options = new MaskDINOOptions { NumClasses = 3, NumQueries = 6, Architecture = Tiny(1) };
        var model = new MaskDINO<double>(Arch(64, 3), options: options);
        AssertCountShapeAndTraining(model, MaskDINO<double>.CreateArchitecture(options, 64, 64), 3);
    }

    [Fact]
    public void UNINEXT_TinyConfiguration_ShapeCountAndTraining()
    {
        var options = new UNINEXTOptions { NumClasses = 3, NumQueries = 6, Architecture = Tiny(1) };
        var model = new UNINEXT<double>(Arch(64, 3), options: options);
        AssertCountShapeAndTraining(model, UNINEXT<double>.CreateArchitecture(options, 64, 64), 3);
    }

    [Fact]
    public void MixedQueryTransformer_TinySwinConfiguration_ShapeCountAndTraining()
    {
        var settings = Tiny(1);
        settings.BackboneDepths = new[] { 2, 2, 2, 2 };
        var options = new MixedQueryTransformerOptions
        {
            NumClasses = 3, NumQueries = 4, NumLearnableQueries = 2, ModelSize = MixedQueryTransformerModelSize.SwinBase, Architecture = settings,
        };
        var model = new MixedQueryTransformer<double>(Arch(64, 3), options: options);
        AssertCountShapeAndTraining(model, MixedQueryTransformer<double>.CreateArchitecture(options, 64, 64), 3);
    }

    [Fact]
    public void UniVS_TinyConfiguration_ShapeCountAndTraining()
    {
        var options = new UniVSOptions { NumClasses = 3, NumQueries = 5, Architecture = Tiny(0) };
        var model = new UniVS<double>(Arch(64, 3), options: options);
        AssertCountShapeAndTraining(model, UniVS<double>.CreateArchitecture(options, 64, 64), 3);
    }

    [Fact]
    public void DeformableDecoder_BoxSineEmbedding_MatchesDinoOrdering()
    {
        // gen_sineembed_for_position: (y, x, w, h), each F channels: sin on even, cos on odd, 10000^(2 floor(i/2) / F).
        var boxes = new Tensor<double>(new[] { 0.25, 0.75, 0.5, 0.125 }, new[] { 1, 1, 4 });
        var embedding = DeformableMaskDecoder.BoxSineEmbedding(boxes, 4);
        double[] coords = { 0.75, 0.25, 0.5, 0.125 };
        for (int p = 0; p < 4; p++)
        {
            for (int i = 0; i < 4; i++)
            {
                double phase = coords[p] * 2 * Math.PI / Math.Pow(10000, 2.0 * (i / 2) / 4);
                double expected = i % 2 == 0 ? Math.Sin(phase) : Math.Cos(phase);
                Assert.Equal(expected, embedding[0, 0, p * 4 + i], 12);
            }
        }
    }

    private static void AssertCountShapeAndTraining(NeuralNetworkBase<double> model, MaskQueryArchitecture<double> architecture, int classes)
    {
        Assert.Equal(architecture.ParameterCount(3), model.GetParameterCount());

        var input = Pattern(1, 3, 64, 64);
        var before = model.Predict(input);
        Assert.Equal(new[] { 1, classes, 64, 64 }, before.Shape.ToArray());
        Assert.All(before.ToArray(), v => Assert.False(double.IsNaN(v) || double.IsInfinity(v)));

        model.Train(input, Labels(new[] { 1, 64, 64 }, classes));
        var parameters = model.GetParameters();
        for (int i = 0; i < parameters.Length; i++) Assert.False(double.IsNaN(parameters[i]) || double.IsInfinity(parameters[i]));
        var after = model.Predict(input);
        double change = 0;
        for (int i = 0; i < after.Length; i++) change = Math.Max(change, Math.Abs(after.GetFlat(i) - before.GetFlat(i)));
        Assert.True(change > 0, "A training step must change the predictions.");
    }
}
