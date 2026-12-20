using System;
using System.Linq;
using AiDotNet.ComputerVision.Segmentation.Common;
using AiDotNet.ComputerVision.Segmentation.Foundation;
using AiDotNet.ComputerVision.Segmentation.Interactive;
using AiDotNet.ComputerVision.Segmentation.Medical;
using AiDotNet.ComputerVision.Segmentation.OpenVocabulary;
using AiDotNet.Enums;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.Helpers;
using Xunit;

namespace AiDotNet.Tests.ComputerVision;

/// <summary>
/// The architectures of Open-Vocabulary SAM (HarborYuan/ovsam), SEEM (UX-Decoder/Segment-Everything-Everywhere-All-At-Once)
/// and BiomedParse (microsoft/BiomedParse). The published configurations' parameter counts were taken by instantiating the
/// official module code on PyTorch's meta device: OVSAM (<c>ovsam_coco_rn50x16_point.py</c>: CLIP RN50x16 visual
/// 167,328,912, SAM2CLIP neck 128,844,768, SAM ViT-H prompt encoder 6,220, label-token mask decoder 3,505,280, label MLP
/// 329,216, FPN 3,835,904, RoI projection 196,608); SEEM Focal-T (<c>focal_dw</c> backbone 29,922,288, pixel decoder
/// 31,456,256, SEEM decoder 39,812,608); BiomedParse (<c>focal</c> Focal-L 205,746,936, pixel decoder 32,193,536, SEEM
/// decoder 39,812,608). The small configurations below were counted the same way. The analytic counts mirror the
/// construction and must equal both the published counts and the built networks' counts.
/// </summary>
public class SeemFamilyArchitectureTests
{
    private static NeuralNetworkArchitecture<double> Architecture(int size, int classes) =>
        new(InputType.ThreeDimensional, NeuralNetworkTaskType.MultiClassClassification, NetworkComplexity.Deep,
            inputSize: 0, inputHeight: size, inputWidth: size, inputDepth: 3, outputSize: classes);

    private static Tensor<double> Image(int batch, int size, double phase = 0.3)
    {
        var values = new double[batch * 3 * size * size];
        for (int i = 0; i < values.Length; i++) values[i] = 127.5 + 100 * Math.Sin(0.1 * i + phase);
        return new Tensor<double>(values, new[] { batch, 3, size, size });
    }

    private static Tensor<double> OneHot(int batch, int classes, int size)
    {
        var values = new double[batch * classes * size * size];
        for (int b = 0; b < batch; b++)
            for (int p = 0; p < size * size; p++)
                values[(b * classes + (p / size * classes / size)) * size * size + p] = 1.0;
        return new Tensor<double>(values, new[] { batch, classes, size, size });
    }

    private static void AssertTrainStepLearns(Func<Tensor<double>, Tensor<double>> predict, Action<Tensor<double>, Tensor<double>> train,
        Func<double[]> parameters, Tensor<double> input, Tensor<double> target)
    {
        var before = predict(input).Contiguous().ToArray();
        var weightsBefore = parameters();
        train(input, target);
        var weightsAfter = parameters();
        Assert.All(weightsAfter, v => Assert.True(double.IsFinite(v), "A parameter is not finite after the training step."));
        Assert.Contains(weightsAfter.Select((v, i) => Math.Abs(v - weightsBefore[i])), d => d > 0);
        var after = predict(input).Contiguous().ToArray();
        Assert.All(after, v => Assert.True(double.IsFinite(v)));
        Assert.True(after.Zip(before, (a, b) => Math.Abs(a - b)).Max() > 0, "The training step did not change the predictions.");
    }

    // ------------------------------------------------------------------ SEEM / BiomedParse

    private static SeemConfiguration SmallSeem(FocalNetConfiguration preset, int classes)
        => SeemConfiguration.ForOptions(preset, 64, 64, 3, classes, new[] { 8, 16, 32, 64 }, new[] { 1, 1, 1, 1 }, 2, 32, 6, 2, 1, 4, 64);

    [Fact]
    public void Seem_PaperConfiguration_MatchesReferenceParameterCount()
    {
        var c = SeemConfiguration.ForOptions(FocalNetConfiguration.SeemTiny(), 1024, 1024, 3, 133, null, null, null, null, null, null, null, null, null);
        Assert.Equal(29_922_288L, c.Backbone.ParameterCount());
        Assert.Equal(31_456_256L, c.PixelDecoderParameterCount());
        Assert.Equal(39_812_608L, c.DecoderParameterCount());
        Assert.Equal(101_191_152L, c.ParameterCount() - (133 + 1) * 512 - 1);   // the class-name table stands in for the text encoder
    }

    [Fact]
    public void BiomedParse_PaperConfiguration_MatchesReferenceParameterCount()
    {
        var c = SeemConfiguration.ForOptions(FocalNetConfiguration.Large(), 1024, 1024, 3, 1, null, null, null, null, null, null, null, null, null);
        Assert.Equal(205_746_936L, c.Backbone.ParameterCount());
        Assert.Equal(32_193_536L, c.PixelDecoderParameterCount());
        Assert.Equal(39_812_608L, c.DecoderParameterCount());
        Assert.Equal(277_753_080L, c.ParameterCount() - 2 * 512 - 1);
    }

    [Fact]
    public void SeemFamily_SmallConfigurations_MatchReferenceParameterCounts()
    {
        var seem = SmallSeem(FocalNetConfiguration.SeemTiny(), 3);
        Assert.Equal(99_900L, seem.Backbone.ParameterCount());
        Assert.Equal(58_976L, seem.PixelDecoderParameterCount());
        Assert.Equal(35_584L, seem.DecoderParameterCount());
        Assert.Equal(97_500L, SmallSeem(FocalNetConfiguration.Large(), 3).Backbone.ParameterCount());
    }

    private static SEEM<double> SmallSeemModel(int classes) => new(Architecture(64, classes), options: new SEEMOptions
    {
        NumClasses = classes, ChannelDimensions = new[] { 8, 16, 32, 64 }, StageDepths = new[] { 1, 1, 1, 1 }, FocalLevels = 2,
        DecoderDimension = 32, NumQueries = 6, DecoderLayers = 2, PixelDecoderLayers = 1, AttentionHeads = 4, FeedForwardDimension = 64,
        LearningRate = 1e-3,
    });

    private static BiomedParse<double> SmallBiomedParseModel(int classes) => new(Architecture(64, classes), options: new BiomedParseOptions
    {
        NumClasses = classes, ChannelDimensions = new[] { 8, 16, 32, 64 }, StageDepths = new[] { 1, 1, 1, 1 }, FocalLevels = 2,
        DecoderDimension = 32, NumQueries = 6, DecoderLayers = 2, PixelDecoderLayers = 1, AttentionHeads = 4, FeedForwardDimension = 64,
    });

    [Fact]
    public void Seem_SmallModel_CountShapeAndTraining()
    {
        var model = SmallSeemModel(3);
        Assert.Equal(SmallSeem(FocalNetConfiguration.SeemTiny(), 3).ParameterCount(), model.GetParameterCount());
        Assert.Equal(99_900L + 58_976 + 35_584 + 4 * 32 + 1, model.GetParameterCount());
        var output = model.Predict(Image(2, 64));
        Assert.Equal(new[] { 2, 3, 64, 64 }, output.Shape.ToArray());
        AssertTrainStepLearns(model.Predict, model.Train, () => model.GetParameters().ToArray(), Image(2, 64), OneHot(2, 3, 64));
    }

    [Fact]
    public void Seem_VisualPrompts_ReturnMasksAtImageSize()
    {
        var model = SmallSeemModel(3);
        model.SetImage(Image(1, 64).Reshape(new[] { 3, 64, 64 }));
        var fromPoints = model.SegmentFromPoints(new Tensor<double>(new[] { 20.0, 30.0, 50.0, 10.0 }, new[] { 2, 2 }),
            new Tensor<double>(new[] { 1.0, 0.0 }, new[] { 2 }));
        Assert.Equal(64, fromPoints.Masks.Shape[^1]);
        Assert.Equal(64, fromPoints.Masks.Shape[^2]);
        var fromBox = model.SegmentFromBox(new Tensor<double>(new[] { 8.0, 8.0, 40.0, 40.0 }, new[] { 4 }));
        Assert.Equal(64, fromBox.Masks.Shape[^1]);
        Assert.NotEmpty(model.SegmentEverything());
    }

    [Fact]
    public void Seem_TextEncoder_ProjectsClassNamesAndGroundsTextPrompts()
    {
        var options = new SEEMOptions
        {
            NumClasses = 3, ChannelDimensions = new[] { 8, 16, 32, 64 }, StageDepths = new[] { 1, 1, 1, 1 }, FocalLevels = 2,
            DecoderDimension = 32, NumQueries = 6, DecoderLayers = 2, PixelDecoderLayers = 1, AttentionHeads = 4, FeedForwardDimension = 64,
            ClassNames = new[] { "cat", "dog", "sky" },
        };
        var model = new SEEM<double>(Architecture(64, 3), new DeterministicTextEncoder<double>(8), null, null, options);
        // lang_proj [8, 32] and logit_scale replace the learned class table.
        Assert.Equal((SmallSeem(FocalNetConfiguration.SeemTiny(), 3) with { TextDim = 8 }).ParameterCount(), model.GetParameterCount());
        Assert.Equal(99_900L + 58_976 + 35_584 + 8 * 32 + 1, model.GetParameterCount());
        Assert.True(model.SupportsTextPrompts);
        Assert.Equal(new[] { 1, 3, 64, 64 }, model.Predict(Image(1, 64)).Shape.ToArray());
        model.SetImage(Image(1, 64).Reshape(new[] { 3, 64, 64 }));
        var result = model.SegmentFromText("a dog on the grass");
        Assert.Equal(64, result.Masks.Shape[^1]);
        AssertTrainStepLearns(model.Predict, model.Train, () => model.GetParameters().ToArray(), Image(1, 64), OneHot(1, 3, 64));
    }

    [Fact]
    public void Seem_WithoutTextEncoder_TextPromptNamesAClass()
    {
        var model = SmallSeemModel(3);
        model.SetImage(Image(1, 64).Reshape(new[] { 3, 64, 64 }));
        Assert.Equal(64, model.SegmentFromText("class 1").Masks.Shape[^1]);
        Assert.Throws<ArgumentException>(() => model.SegmentFromText("a dog"));
    }

    [Fact]
    public void BiomedParse_SmallModel_CountShapeAndTraining()
    {
        var model = SmallBiomedParseModel(2);
        Assert.Equal(SmallSeem(FocalNetConfiguration.Large(), 2).ParameterCount(), model.GetParameterCount());
        Assert.Equal(97_500L + 58_976 + 35_584 + 3 * 32 + 1, model.GetParameterCount());
        var output = model.Predict(Image(2, 64));
        Assert.Equal(new[] { 2, 2, 64, 64 }, output.Shape.ToArray());
        var slice = model.SegmentSlice(Image(1, 64).Reshape(new[] { 3, 64, 64 }));
        Assert.Equal(new[] { 64, 64 }, slice.Labels.Shape.ToArray());
        AssertTrainStepLearns(model.Predict, model.Train, () => model.GetParameters().ToArray(), Image(2, 64), OneHot(2, 2, 64));
    }

    [Fact]
    public void BiomedParse_TextEncoder_GroundsTextPrompts()
    {
        var model = new BiomedParse<double>(Architecture(64, 2), new DeterministicTextEncoder<double>(8), null, null, new BiomedParseOptions
        {
            NumClasses = 2, ChannelDimensions = new[] { 8, 16, 32, 64 }, StageDepths = new[] { 1, 1, 1, 1 }, FocalLevels = 2,
            DecoderDimension = 32, NumQueries = 6, DecoderLayers = 2, PixelDecoderLayers = 1, AttentionHeads = 4, FeedForwardDimension = 64,
            ClassNames = new[] { "liver", "tumor" },
        });
        Assert.Equal(97_500L + 58_976 + 35_584 + 8 * 32 + 1, model.GetParameterCount());
        var result = model.SegmentWithText(Image(1, 64).Reshape(new[] { 3, 64, 64 }), "tumor in liver CT");
        Assert.Equal(new[] { 64, 64 }, result.Labels.Shape.ToArray());
    }

    [Fact]
    public void SeemFamily_DefaultsAreTheReferences()
    {
        Assert.Equal(SEEMModelSize.Tiny, new SEEMOptions().ModelSize);
        var large = FocalNetConfiguration.Large();
        Assert.Equal(192, large.EmbedDim);
        Assert.Equal(new[] { 2, 2, 18, 2 }, large.Depths);
        Assert.Equal(4, large.FocalLevel);
        Assert.False(large.DepthwiseResidual);
        var tiny = FocalNetConfiguration.SeemTiny();
        Assert.Equal(96, tiny.EmbedDim);
        Assert.Equal(new[] { 2, 2, 6, 2 }, tiny.Depths);
        Assert.Equal(3, tiny.FocalLevel);
        Assert.True(tiny.DepthwiseResidual);
    }

    // ------------------------------------------------------------------ Open-Vocabulary SAM

    private static SamConfiguration OvSamPaperConfiguration() => new()
    {
        ImageSize = 1024,
        Channels = 3,
        EncoderDim = 1280,
        EncoderDepth = 5,
        EncoderHeads = 16,
        WindowSize = 14,
        GlobalAttention = new[] { 4 },
        OutChannels = 256,
        MultimaskOutputs = 0,
        IouPrediction = false,
        Encoder = SamEncoderKind.OvSamClip,
        OvSam = new OvSamEncoderConfiguration { ClipWidth = 96, ClipLayers = new[] { 6, 8, 18, 8 }, EmbedDim = 768, FpnChannels = 256 },
    };

    [Fact]
    public void OpenVocabSam_PaperConfiguration_MatchesReferenceParameterCount()
    {
        var options = new OpenVocabSAMOptions();
        Assert.Equal(new[] { 384, 768, 1536, 3072 }, options.ChannelDimensions);
        Assert.Equal(new[] { 6, 8, 18, 8 }, options.StageDepths);
        Assert.Equal(1280, options.NeckEmbeddingDimension);
        Assert.Equal(256, options.DecoderDimension);
        Assert.Equal(304_046_908L, OvSamNetwork<double>.ParameterCount(OvSamPaperConfiguration()));
    }

    private static OpenVocabSAM<double> SmallOvSam(int classes) => new(Architecture(64, classes), new DeterministicTextEncoder<double>(8),
        options: new OpenVocabSAMOptions
        {
            NumClasses = classes, ChannelDimensions = new[] { 16, 32, 64, 128 }, StageDepths = new[] { 1, 1, 1, 1 },
            NeckEmbeddingDimension = 32, DecoderDimension = 16,
        });

    [Fact]
    public void OpenVocabSam_SmallModel_CountShapeAndTraining()
    {
        var model = SmallOvSam(3);
        long analytic = OvSamNetwork<double>.ParameterCount(model.BuildConfiguration());
        long trainable = model.Layers.OfType<LayerBase<double>>().Sum(l => (long)l.GetTrainableParameters().Sum(t => t.Length));
        Assert.Equal(analytic, trainable);
        long buffers = model.Layers.OfType<BatchNormalizationLayer<double>>().Sum(n => 2L * n.GetGamma().Length);
        Assert.Equal(analytic + buffers, model.GetParameterCount());
        var output = model.Predict(Image(2, 64));
        Assert.Equal(new[] { 2, 3, 64, 64 }, output.Shape.ToArray());
        AssertTrainStepLearns(model.Predict, model.Train, () => model.GetParameters().ToArray(), Image(2, 64), OneHot(2, 3, 64));
    }

    // Reference: tools/reference-data/ovsam_reference.py runs HarborYuan/ovsam's OVSAM detector (OpenCLIPBackbone's CLIP
    // ResNet, the SAM2CLIP MultiLayerTransformerNeck, SAMPromptEncoder, OVSAMHead with its label token, gen_box and FPN
    // RoI features, open_voc_inference) and mmdet's FPN and SingleRoIExtractor at pinned commits, with mmengine/mmcv
    // shimmed and mmcv's compiled RoIAlign replaced by torchvision's implementation of the same algorithm, in float64 on a
    // tiny configuration with the whole-image box prompt. Every state-dict tensor is regenerated here from its name.

    private static OpenVocabSAM<double> ReferenceOvSam(SegmentationReferenceData reference)
    {
        int size = reference.Root.GetProperty("image_size").GetInt32();
        string[] names = (reference.Root.GetProperty("class_names").GetString() ?? string.Empty).Split(',');
        var text = new DeterministicTextEncoder<double>(8);
        foreach (var name in names) text.With(name, SegmentationReferenceData.Weights($"text.{name}", new[] { 8 }));
        return new OpenVocabSAM<double>(Architecture(size, names.Length), text, options: new OpenVocabSAMOptions
        {
            NumClasses = names.Length, ClassNames = names, ChannelDimensions = new[] { 16, 32, 64, 128 }, StageDepths = new[] { 2, 1, 1, 2 },
            NeckEmbeddingDimension = 32, DecoderDimension = 32,
        });
    }

    // The generator's per-prefix gains (1 for any other name), keyed by the OVSAM state-dict names.
    private static AiDotNet.ModelLoading.TorchTensorSource OvSamReferenceWeights(SegmentationReferenceData reference)
    {
        var gains = reference.Root.GetProperty("gains").EnumerateObject().Select(p => (Prefix: p.Name, Gain: p.Value.GetDouble())).ToArray();
        return AiDotNet.ModelLoading.TorchTensorSource.From((name, shape) => SegmentationReferenceData.Weights(name, shape,
            gains.Where(g => name.StartsWith(g.Prefix, StringComparison.Ordinal)).Select(g => g.Gain).DefaultIfEmpty(1.0).First()));
    }

    private static Tensor<double> ReferenceOvSamImages(int size)
    {
        var unit = SegmentationReferenceData.Input(new[] { 2, 3, size, size });
        return new Tensor<double>(unit.Contiguous().ToArray().Select(v => 255.0 * v).ToArray(), new[] { 2, 3, size, size });
    }

    [Fact]
    public void OpenVocabSam_OfficialWeights_MatchOfficialOvSamForward()
    {
        var reference = SegmentationReferenceData.Load("ovsam_reference.json");
        var model = ReferenceOvSam(reference);
        Assert.Equal(reference.Root.GetProperty("parameter_count").GetInt64(), OvSamNetwork<double>.ParameterCount(model.BuildConfiguration()));
        var network = model.Network;
        network.LoadTorchWeights(OvSamReferenceWeights(reference));
        model.SetTrainingMode(false);   // BatchNorm running statistics, as Predict runs the network
        var images = ReferenceOvSamImages(reference.Root.GetProperty("image_size").GetInt32());
        const double tolerance = 1e-8;

        // SAM2CLIP: the CLIP ResNet's stages through the transformer neck to SAM's image embedding.
        var embedding = network.Sam.EncodeImage(network.Sam.Preprocess(images));
        reference.AssertMatches("SAM2CLIP embedding", reference.Case("embedding"), embedding, tolerance);

        // Prompt -> mask (SAM's prompt encoder and the label-token decoder), CLIP2SAM's query embedding (gen_box RoI on the
        // FPN) and CLIP's attention-pool embedding of the box.
        var (masks, query, clip, valid) = network.Forward(images);
        reference.AssertMatches("mask logits", reference.Case("masks"), masks, tolerance);
        foreach (var (key, actual) in new[] { ("query", query), ("clip", clip) })
        {
            var expected = reference.Root.GetProperty("embeddings").GetProperty(key);
            Assert.Equal(SegmentationReferenceData.Ints(expected.GetProperty("shape")), actual.Shape.ToArray());
            double[] want = SegmentationReferenceData.Values(expected.GetProperty("samples")), got = actual.Contiguous().ToArray();
            double scale = Math.Max(1.0, want.Max(v => Math.Abs(v)));
            for (int i = 0; i < want.Length; i++)
                Assert.True(Math.Abs(want[i] - got[i]) <= tolerance * scale, $"{key}[{i}]: reference {want[i]:R}, AiDotNet {got[i]:R}.");
        }
        Assert.Equal(SegmentationReferenceData.Ints(reference.Root.GetProperty("valid")), valid.Select(v => v ? 1 : 0).ToArray());

        // The public model: open_voc_inference's fused class scores spread over the mask, log(p(class) · sigmoid(mask) + 1e-8).
        var scores = model.Predict(images);
        reference.AssertMatches("class log scores", reference.Case("scores"), scores, tolerance);
    }
}
