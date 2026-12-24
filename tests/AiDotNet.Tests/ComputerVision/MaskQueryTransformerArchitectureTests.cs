using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;
using AiDotNet.ActivationFunctions;
using AiDotNet.ComputerVision.Segmentation.Common;
using AiDotNet.ComputerVision.Segmentation.Diffusion;
using AiDotNet.ComputerVision.Segmentation.Foundation;
using AiDotNet.ComputerVision.Segmentation.Panoptic;
using AiDotNet.ComputerVision.Segmentation.Video;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Training;
using Xunit;

namespace AiDotNet.Tests.ComputerVision;

/// <summary>
/// Architecture tests for #3064 stage 8's query-based mask transformers: Mask DINO, MQ-Former and UNINEXT on
/// <see cref="MaskDinoNetwork{T}"/>, UniVS on <see cref="Mask2FormerNetwork{T}"/>, and kMaX-DeepLab's pixel decoder.
/// </summary>
/// <remarks>
/// The paper-configuration parameter counts are computed analytically (the formulas mirror the construction and are
/// proven against <c>GetParameterCount()</c> of tiny built models below) and compared with reference counts computed on
/// PyTorch's meta device from modules mirroring the official implementations: torchvision's ResNet-50 / Swin,
/// IDEA-Research/MaskDINO's <c>MaskDINOEncoder</c> and <c>MaskDINODecoder</c>, HuggingFace's port of Mask2Former, and
/// bytedance/kmax-deeplab's <c>kMaXPixelDecoder</c>. Foundation-size models are never built.
/// </remarks>
public class MaskQueryTransformerArchitectureTests
{
    private const int Size = 64;
    private const int Classes = 3;

    // Mask DINO R50 (maskdino_R50_bs16_50ep_3s_dowsample1_2048.yaml) with 80 classes: 52.1M, the paper's "52M"; it
    // includes the denoising label embedding label_enc (80 x 256).
    private const long MaskDinoR50Official = 52_111_124;

    // UNINEXT image_joint_r50 without its BERT tower, 80 classes: MasterBin-IIAU/UNINEXT's DDETRSegmUniDN counts
    // 57,522,016 (backbone 23,508,032, input_proj 5,639,168, VL fusion 6,303,744, encoder 7,693,056, decoder 9,472,256,
    // six VL_Align 1,185,804, seven box MLPs 928,284, controller 175,017, CondInst mask head 1,922,376, the IoU branch
    // 1,542 and the two FeatureResizers 197,376 each (the transformer's ref_feat resizer and the dynamic denoising label
    // encoder), ...).
    private const long UninextR50Visual = 57_522_016;

    // MQ-Former with its default Swin-B (window 12) and Mask DINO's segmentation encoder and decoder (with its denoising
    // label embedding, 133 x 256) plus 100 learnable queries; its text-space class head (class_embed 256 x 512 into
    // CLIP-B's text space, bias-free, and logit_scale) replaces Mask DINO's 133-way linear head:
    // 112,685,841 - (256 * 133 + 133) + (256 * 512 + 1). MQ-Former releases no code, so the count is Mask DINO's
    // reference count with that head (the frozen CLIP text tower excluded).
    private const long MqFormerSwinB = 112_782_733;

    // UniVS R50: Mask2Former R50 with 200 queries (HuggingFace Mask2FormerForUniversalSegmentation), 80 classes.
    private const long UniVsR50 = 44_074_577;

    // kMaX-DeepLab R50, COCO panoptic (133 classes), bytedance/kmax-deeplab's kmax_r50.yaml: the torchvision ResNet-50,
    // the pixel decoder (DEC_LAYERS [1, 5, 1, 1], DEC_CHANNELS [512, 256, 128, 64]), the transformer decoder with its
    // heads (DEC_LAYERS [2, 2, 2], 128 cluster centers, 134-way class head) and the auxiliary semantic head (134 outputs).
    private const long KMaXR50Backbone = 23_508_032;
    private const long KMaXR50PixelDecoder = 21_151_040;
    private const long KMaXR50TransformerDecoder = 11_921_048;
    private const long KMaXR50AuxiliarySemantic = 15_856_742;

    // The reference total (72,436,862) less the training-only auxiliary semantic head: the paper's 57M (Table 1).
    private const long KMaXR50Inference = 56_580_120;

    private static NeuralNetworkArchitecture<double> Arch(int size = Size, List<ILayer<double>>? layers = null) =>
        new(InputType.ThreeDimensional, NeuralNetworkTaskType.MultiClassClassification, NetworkComplexity.Deep,
            inputSize: 0, inputHeight: size, inputWidth: size, inputDepth: 3, outputSize: Classes, layers: layers);

    // The smallest ResNet the library's torchvision backbone builds: ResNet-18 (basic blocks).
    internal static MultiScaleBackboneConfiguration TinyResNet() => MultiScaleBackboneConfiguration.ResNet(new[] { 2, 2, 2, 2 }, bottleneck: false);

    private static MultiScaleBackboneConfiguration TinySwin()
        => MultiScaleBackboneConfiguration.Swin(8, new[] { 1, 1, 2, 1 }, new[] { 1, 2, 2, 4 }, 2, Size, Size, 0.0);

    private static Mask2FormerNetworkConfiguration TinyPixel(MultiScaleBackboneConfiguration backbone, int extraLevels) => new()
    {
        Backbone = backbone,
        Dim = 16,
        EncoderLayers = 1,
        EncoderFeedForward = 24,
        ExtraLevels = extraLevels,
        Classes = Classes,
    };

    // Mask DINO and MQ-Former train with denoising and look-forward-twice boxes; UNINEXT (per-layer box heads) without.
    internal static MaskDinoNetworkConfiguration TinyMaskDino(MultiScaleBackboneConfiguration backbone, int selected, int learnable, bool perLayerBoxHeads)
        => new(TinyPixel(backbone, 1), DecoderLayers: 2, DecoderFeedForward: 32, DecoderHeads: 4, DecoderPoints: 2,
            SelectedQueries: selected, LearnableQueries: learnable, Classes: Classes, PerLayerBoxHeads: perLayerBoxHeads,
            DenoisingQueries: perLayerBoxHeads ? 0 : 4, LookForwardTwice: !perLayerBoxHeads, MaskBoxInitialization: !perLayerBoxHeads);

    /// <summary>A tiny UNINEXT: width 32 (CondInst's mask branch narrows to D / 32), 16-wide prompts, 4 fusion heads.</summary>
    internal static MaskDinoNetworkConfiguration TinyUninext(int textDim = 16)
    {
        var tiny = TinyMaskDino(TinyResNet(), 6, 0, true);
        return tiny with
        {
            Pixel = tiny.Pixel with { Dim = 32, MaskFeaturePyramid = false },
            LookForwardTwice = true,
            DenoisingQueries = 4,
            Uninext = new UninextHeadConfiguration(textDim, 32, 4),
        };
    }

    private static Tensor<double> Image(int seed)
    {
        var random = new Random(seed);
        var x = new Tensor<double>(new[] { 1, 3, Size, Size });
        for (int i = 0; i < x.Length; i++) x[i] = random.NextDouble() * 2 - 1;
        return x;
    }

    /// <summary>A one-hot target: left half class 0, right half class 1, a bottom band class 2.</summary>
    private static Tensor<double> Target()
    {
        var y = new Tensor<double>(new[] { 1, Classes, Size, Size });
        for (int r = 0; r < Size; r++)
            for (int c = 0; c < Size; c++)
                y[0, r >= 3 * Size / 4 ? 2 : c < Size / 2 ? 0 : 1, r, c] = 1;
        return y;
    }

    // ---- paper configurations (analytic, never built) ----

    [Fact]
    public void PaperConfigurations_MatchTheReferenceParameterCounts()
    {
        var maskDino = MaskDINO<double>.CreateConfiguration(new MaskDINOOptions { NumClasses = 80 }, 800, 1333);
        Assert.Equal(MaskDinoR50Official, maskDino.ParameterCount());

        var uninext = UNINEXT<double>.CreateConfiguration(new UNINEXTOptions { NumClasses = 80 }, 800, 1333);
        Assert.Equal(UninextR50Visual, uninext.ParameterCount());
        // Per component, against the PyTorch modules' counts (tools/reference-data/uninext_reference.py).
        var counts = UninextFixture().GetProperty("parameter_counts");
        var heads = uninext.Uninext ?? throw new InvalidOperationException("UNINEXT's configuration has no prompt heads.");
        Assert.Equal(23_508_032, uninext.Pixel.Backbone.ParameterCount());
        Assert.Equal(counts.GetProperty("fusion").GetInt64(), BiAttentionFusionBlock<double>.ParameterCount(uninext.Dim, heads.TextDim, heads.FusionDim));
        Assert.Equal(counts.GetProperty("retrieval_heads").GetInt64(), uninext.DecoderLayers * PromptRetrievalHead<double>.ParameterCount(uninext.Dim, heads.TextDim));
        Assert.Equal(counts.GetProperty("mask_head").GetInt64(), CondInstMaskHead<double>.ParameterCount(uninext.Dim));
        long resizer = counts.GetProperty("feature_resizer").GetInt64();
        Assert.Equal(resizer, UninextHeadConfiguration.ResizerParameterCount(heads.TextDim, uninext.Dim));
        Assert.Equal(counts.GetProperty("iou_branch").GetInt64(),
            uninext.ParameterCount() - (uninext with { Uninext = heads with { IouBranch = false } }).ParameterCount());
        // The dynamic denoising label encoder is the second resizer (the transformer's ref_feat resizer is the first).
        Assert.Equal(resizer, uninext.ParameterCount() - (uninext with { DenoisingQueries = 0 }).ParameterCount());

        var mq = MixedQueryTransformer<double>.CreateConfiguration(new MixedQueryTransformerOptions { NumClasses = 133 }, 1024, 1024);
        Assert.Equal(MultiScaleBackboneKind.Swin, mq.Pixel.Backbone.Kind);
        Assert.Equal(MqFormerSwinB, mq.ParameterCount());

        var univs = UniVS<double>.CreateConfiguration(new UniVSOptions { NumClasses = 80 }, 512, 512);
        Assert.Equal(UniVsR50, univs.ParameterCount());
    }

    [Fact]
    public void PaperConfigurations_UseThePapersDecoders()
    {
        var maskDino = MaskDINO<double>.CreateConfiguration(new MaskDINOOptions(), 800, 1333);
        Assert.Equal(300, maskDino.SelectedQueries);
        Assert.Equal(0, maskDino.LearnableQueries);
        Assert.Equal(9, maskDino.DecoderLayers);
        Assert.Equal(4, maskDino.Levels);
        Assert.Equal(2048, maskDino.Pixel.EncoderFeedForward);
        Assert.Equal(100, maskDino.DenoisingQueries);
        Assert.True(maskDino.LookForwardTwice);

        var mq = MixedQueryTransformer<double>.CreateConfiguration(new MixedQueryTransformerOptions(), 1024, 1024);
        Assert.Equal(300, mq.SelectedQueries);
        Assert.Equal(100, mq.LearnableQueries);

        var uninext = UNINEXT<double>.CreateConfiguration(new UNINEXTOptions(), 800, 1333);
        Assert.Equal(900, uninext.SelectedQueries);
        Assert.Equal(6, uninext.DecoderLayers);
        Assert.True(uninext.PerLayerBoxHeads);
        Assert.Equal(100, uninext.DenoisingQueries);
        Assert.True(uninext.LookForwardTwice);
        Assert.True(uninext.Uninext?.IouBranch);
        Assert.Equal(0.1, uninext.Uninext?.FusionDropout);

        var univs = UniVS<double>.CreateConfiguration(new UniVSOptions(), 512, 512);
        Assert.Equal(200, univs.Queries);
        Assert.Equal(9, univs.DecoderLayers);
        Assert.Equal(0, univs.ExtraLevels);
        Assert.Equal(1024, univs.EncoderFeedForward);
    }

    [Fact]
    public void KMaXDeepLab_PaperConfiguration_MatchesTheReferenceParameterCount()
    {
        var options = new KMaXDeepLabOptions { NumClasses = 133 };
        Assert.Equal(128, options.NumClusterCenters);
        Assert.Equal(6, options.NumKMeansIterations);
        var (backbone, pixelDecoder, transformerDecoder, semantic) = KMaXDeepLab<double>.ParameterCountBreakdown(options);
        Assert.Equal(KMaXR50Backbone, backbone);
        Assert.Equal(KMaXR50PixelDecoder, pixelDecoder);
        Assert.Equal(KMaXR50TransformerDecoder, transformerDecoder);
        Assert.Equal(KMaXR50AuxiliarySemantic, semantic);
        Assert.Equal(KMaXR50Inference, backbone + pixelDecoder + transformerDecoder);
    }

    // ---- tiny built configurations ----

    [Fact]
    public void MaskDINO_TinyConfiguration_CountShapeAndTraining()
    {
        var configuration = TinyMaskDino(TinyResNet(), 6, 0, false);
        var model = new MaskDINO<double>(Arch(), options: new MaskDINOOptions { NumClasses = Classes, ArchitectureOverride = configuration, Seed = 7 });
        AssertCountShapeAndTraining(model, configuration.ParameterCount() + configuration.BatchNormStatistics());
    }

    [Fact]
    public void UNINEXT_TinyConfiguration_CountShapeAndTraining()
    {
        var configuration = TinyUninext();
        var model = new UNINEXT<double>(Arch(), options: new UNINEXTOptions { NumClasses = Classes, ArchitectureOverride = configuration, Seed = 7 });
        AssertCountShapeAndTraining(model, configuration.ParameterCount() + configuration.BatchNormStatistics());
    }

    // The deformable encoder and decoder layers' dropout layers take their seeds from the model's construction scope, so
    // two models built with the same seed draw the same masks: their training-step losses are identical. A model with the
    // same seed and a negligible rate builds the same weights (the dropout layers draw the same seeds) and gives another
    // loss, so the masks are applied.
    [Theory]
    [InlineData("MaskDINO")]
    [InlineData("UNINEXT")]
    [InlineData("MixedQueryTransformer")]
    public void DropRate_SameSeed_GivesIdenticalTrainingLosses(string name)
    {
        double Loss(double dropRate)
        {
            var x = Image(3);
            var y = Target();
            switch (name)
            {
                case "MaskDINO":
                {
                    var model = new MaskDINO<double>(Arch(), options: new MaskDINOOptions
                    {
                        NumClasses = Classes, ArchitectureOverride = TinyMaskDino(TinyResNet(), 6, 0, false), Seed = 7, DropRate = dropRate,
                    });
                    model.SetTrainingMode(true);
                    return model.SetPredictionLoss(x, y).ToArray()[0];
                }
                case "UNINEXT":
                {
                    var model = new UNINEXT<double>(Arch(), options: new UNINEXTOptions
                    {
                        NumClasses = Classes, ArchitectureOverride = TinyUninext(), Seed = 7, DropRate = dropRate,
                    });
                    model.SetTrainingMode(true);
                    return model.SetPredictionLoss(x, y).ToArray()[0];
                }
                default:
                {
                    var model = new MixedQueryTransformer<double>(Arch(), options: new MixedQueryTransformerOptions
                    {
                        NumClasses = Classes, ArchitectureOverride = TinyMaskDino(TinySwin(), 4, 2, false) with { TextDim = 12 }, Seed = 7,
                        DropRate = dropRate,
                    });
                    model.SetTrainingMode(true);
                    return model.SetPredictionLoss(x, y).ToArray()[0];
                }
            }
        }

        double first = Loss(0.3), second = Loss(0.3), negligible = Loss(1e-12);
        Assert.False(double.IsNaN(first) || double.IsInfinity(first));
        Assert.Equal(first, second);
        Assert.NotEqual(first, negligible);
    }

    [Fact]
    public void UNINEXT_TextEncoderPrompts_TrainAndSegmentFromExpression()
    {
        var configuration = TinyUninext();
        var encoder = new AiDotNet.Tests.Helpers.DeterministicTextEncoder<double>(16);
        var model = new UNINEXT<double>(Arch(), encoder, null, null, new UNINEXTOptions
        {
            NumClasses = Classes, ClassNames = new[] { "left", "right", "bottom" }, ArchitectureOverride = configuration, Seed = 7,
        });
        Assert.Equal(Classes, encoder.EncodeCount);
        AssertCountShapeAndTraining(model, configuration.ParameterCount() + configuration.BatchNormStatistics());

        var image = Image(5);
        var first = model.SegmentFromExpression(image, "the object on the left");
        var second = model.SegmentFromExpression(image, "the band along the bottom");
        Assert.Equal(new[] { 1, Size, Size }, first.Masks.Shape.ToArray());
        Assert.Contains("matching 'the object on the left'", first.TextResponse);
        Assert.True(first.Masks.ToArray().Zip(second.Masks.ToArray(), (a, b) => a != b).Any() || first.Confidence != second.Confidence,
            "The referred mask ignored the expression.");
        Assert.Equal(first.Masks.ToArray(), model.SegmentFromExpression(image, "the object on the left").Masks.ToArray());
    }

    // Pads on the left, which the token layout (classification token first, padding last) does not allow.
    private sealed class LeftPaddingTokenEncoder : AiDotNet.VisionLanguage.Interfaces.ITextEncoder<double>,
        AiDotNet.VisionLanguage.Interfaces.ITokenTextEncoder<double>
    {
        private readonly AiDotNet.Tests.Helpers.DeterministicTextEncoder<double> _pooled = new(16);

        public int MaxSequenceLength => _pooled.MaxSequenceLength;

        public int TextEmbeddingDimension => _pooled.TextEmbeddingDimension;

        public Tensor<double> EncodeText(string text) => _pooled.EncodeText(text);

        public Tensor<double>[] EncodeTexts(string[] texts) => _pooled.EncodeTexts(texts);

        public (Tensor<double> tokens, Tensor<double> mask) EncodeTokens(string text)
            => (new Tensor<double>(new[] { 4, 16 }), new Tensor<double>(new[] { 0.0, 1.0, 1.0, 1.0 }, new[] { 4 }));
    }

    [Fact]
    public void UNINEXT_RejectsATokenEncoderThatPadsBeforeTheText()
        => Assert.Throws<InvalidOperationException>(() => new UNINEXT<double>(Arch(), new LeftPaddingTokenEncoder(), null, null,
            new UNINEXTOptions { NumClasses = Classes, ClassNames = new[] { "a", "b", "c" }, ArchitectureOverride = TinyUninext(), Seed = 7 }));

    [Fact]
    public void ClassEmbeddingColumns_StripsDatasetSuffixesOnlyWhenAsked()
    {
        double[] Columns(bool strip) => TextEmbeddingClassifier.ClassEmbeddingColumns<double>(
            new AiDotNet.Tests.Helpers.DeterministicTextEncoder<double>(16), new[] { "sky", "sky-other" }, 2, "{0}", null, 16,
            new Random(1), strip).ToArray();                                                              // [16, 2]
        var given = Columns(false);
        var stripped = Columns(true);
        Assert.Contains(Enumerable.Range(0, 16), i => given[2 * i] != given[2 * i + 1]);
        Assert.All(Enumerable.Range(0, 16), i => Assert.Equal(stripped[2 * i], stripped[2 * i + 1]));
    }

    [Fact]
    public void UninextCloneRetainsExpressionEncoderBeforeAnyOptimizerIsCreated()
    {
        using var source = new UNINEXT<double>(Arch(), new AiDotNet.Tests.Helpers.DeterministicTextEncoder<double>(16),
            null, null, new UNINEXTOptions { NumClasses = Classes, ArchitectureOverride = TinyUninext(), Seed = 7 });
        using var clone = Assert.IsType<UNINEXT<double>>(source.Clone());
        var image = Image(5);
        Assert.Equal(source.SegmentFromExpression(image, "left object").Masks.ToArray(),
            clone.SegmentFromExpression(image, "left object").Masks.ToArray());
    }

    [Fact]
    public void MixedQueryCloneRetainsNondefaultPromptWidth()
    {
        using var source = TinyMqFormer(new AiDotNet.Tests.Helpers.DeterministicTextEncoder<double>(10),
            new[] { "person", "car", "sky" });
        using var clone = Assert.IsType<MixedQueryTransformer<double>>(source.Clone());
        Assert.Equal(10, clone.Network?.Configuration.TextDim);
        var image = Image(4);
        Assert.Equal(source.Predict(image).ToArray(), clone.Predict(image).ToArray());
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void UninextRejectsReorderedPromptsBeforeRestoringLayers(bool tokenLevel)
    {
        UNINEXT<double> Create(string[] names, int seed)
        {
            AiDotNet.VisionLanguage.Interfaces.ITextEncoder<double> encoder = tokenLevel
                ? new AiDotNet.VisionLanguage.Encoders.BertTextEncoder<double>(TinyBertOptions())
                : new AiDotNet.Tests.Helpers.DeterministicTextEncoder<double>(16);
            return new UNINEXT<double>(Arch(), encoder, null, null, new UNINEXTOptions
            {
                NumClasses = Classes, Seed = seed, ClassNames = names, ArchitectureOverride = TinyUninext(encoder.TextEmbeddingDimension),
            });
        }
        using var source = Create(new[] { "person", "bicycle", "traffic light" }, 7);
        using var target = Create(new[] { "bicycle", "person", "traffic light" }, 8);
        var before = target.GetParameters().ToArray();
        var error = Assert.Throws<InvalidDataException>(() => target.Deserialize(source.Serialize()));
        Assert.Contains("class names", error.Message);
        Assert.Equal(before, target.GetParameters().ToArray());
    }

    [Fact]
    public void UNINEXT_SegmentFromExpression_NeedsATextEncoder()
    {
        var model = new UNINEXT<double>(Arch(), options: new UNINEXTOptions { NumClasses = Classes, ArchitectureOverride = TinyUninext(), Seed = 7 });
        Assert.Throws<InvalidOperationException>(() => model.SegmentFromExpression(Image(5), "anything"));
    }

    // ---- UNINEXT components against MasterBin-IIAU/UNINEXT (tools/reference-data/uninext_reference.py) ----

    private static JsonElement UninextFixture()
    {
        const string name = "uninext_reference.json";
        string relative = Path.Combine("ComputerVision", "ReferenceData", name);
        string path = Path.Combine(AppContext.BaseDirectory, relative);
        if (!File.Exists(path))
        {
            var dir = new DirectoryInfo(AppContext.BaseDirectory);
            while (dir is not null && !File.Exists(Path.Combine(dir.FullName, "tests", "AiDotNet.Tests", relative))) dir = dir.Parent;
            path = Path.Combine(dir?.FullName ?? throw new FileNotFoundException(name), "tests", "AiDotNet.Tests", relative);
        }
        return JsonDocument.Parse(File.ReadAllText(path)).RootElement;
    }

    private static double[] Values(JsonElement e) => e.EnumerateArray().Select(v => v.GetDouble()).ToArray();

    private static Tensor<double> Values(JsonElement e, params int[] shape) => new(shape, new Vector<double>(Values(e)));

    /// <summary>Writes a torch <c>weight [out, in]</c> (and bias) into a dense layer, bias-free layers included.</summary>
    private static void LoadLinear(DenseLayer<double> layer, int inputs, int outputs, double[] weight, double[]? bias)
    {
        using (new NoGradScope<double>())
            layer.Forward(new Tensor<double>(new[] { 1, inputs }));
        var w = layer.GetWeights();
        for (int o = 0; o < outputs; o++)
            for (int i = 0; i < inputs; i++) w[i * outputs + o] = weight[o * inputs + i];
        AiDotNetEngine.Current.InvalidatePersistentTensor(w);
        if (bias is null) return;
        var b = layer.GetBiases();
        for (int o = 0; o < outputs; o++) b[o] = bias[o];
        AiDotNetEngine.Current.InvalidatePersistentTensor(b);
    }

    private static void AssertClose(double[] expected, Tensor<double> actual, double tolerance, string what)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
            Assert.True(Math.Abs(expected[i] - actual[i]) <= tolerance * Math.Max(1, Math.Abs(expected[i])), $"{what}[{i}]: {expected[i]} vs {actual[i]}");
    }

    [Fact]
    public void UninextFusionBlock_MatchesTheReferenceBiAttentionBlock()
    {
        var f = UninextFixture().GetProperty("fusion");
        int b = f.GetProperty("batch").GetInt32(), s = f.GetProperty("visual_tokens").GetInt32(), dv = f.GetProperty("visual_dim").GetInt32();
        int l = f.GetProperty("text_tokens").GetInt32(), dl = f.GetProperty("text_dim").GetInt32(), e = f.GetProperty("embed_dim").GetInt32();
        var w = f.GetProperty("weights");
        double[] W(string name) => Values(w.GetProperty(name));
        var engine = AiDotNetEngine.Current;
        var block = new BiAttentionFusionBlock<double>(engine, new List<LayerBase<double>>(), dv, dl, e, f.GetProperty("heads").GetInt32());
        AiDotNet.TextToSpeech.CodecBased.TorchParameters.LayerNorm(engine, block.VisualNorm, W("layer_norm_v.weight"), W("layer_norm_v.bias"));
        AiDotNet.TextToSpeech.CodecBased.TorchParameters.LayerNorm(engine, block.TextNorm, W("layer_norm_l.weight"), W("layer_norm_l.bias"));
        LoadLinear(block.VisualQuery, dv, e, W("attn.v_proj.weight"), W("attn.v_proj.bias"));
        LoadLinear(block.TextKey, dl, e, W("attn.l_proj.weight"), W("attn.l_proj.bias"));
        LoadLinear(block.VisualValue, dv, e, W("attn.values_v_proj.weight"), W("attn.values_v_proj.bias"));
        LoadLinear(block.TextValue, dl, e, W("attn.values_l_proj.weight"), W("attn.values_l_proj.bias"));
        LoadLinear(block.VisualOutput, e, dv, W("attn.out_v_proj.weight"), W("attn.out_v_proj.bias"));
        LoadLinear(block.TextOutput, e, dl, W("attn.out_l_proj.weight"), W("attn.out_l_proj.bias"));
        LoadLinear(block.VisualScale, 1, dv, W("gamma_v"), null);
        LoadLinear(block.TextScale, 1, dl, W("gamma_l"), null);
        using (new NoGradScope<double>())
        {
            var (visual, text) = block.Forward(Values(f.GetProperty("visual"), b, s, dv), Values(f.GetProperty("text"), b, l, dl));
            AssertClose(Values(f.GetProperty("fused_visual")), visual, 1e-10, "fused visual");
            AssertClose(Values(f.GetProperty("fused_text")), text, 1e-10, "fused text");
        }

        Assert.Equal(6_303_744, BiAttentionFusionBlock<double>.ParameterCount(256, 768, 2048));
    }

    // ---- Token prompts: the fusion mask, masked pooling and the class map ----

    [Fact]
    public void UninextFusion_MaskedTokensHaveNoEffect_AndAllValidTokensMatchThePooledPath()
    {
        var engine = AiDotNetEngine.Current;
        var block = new BiAttentionFusionBlock<double>(engine, new List<LayerBase<double>>(), 8, 6, 16, 4);
        block.Initialize(new Random(3), 0.5);
        var random = new Random(11);
        Tensor<double> Draw(params int[] shape)
        {
            var x = new Tensor<double>(shape);
            for (int i = 0; i < x.Length; i++) x[i] = random.NextDouble() * 2 - 1;
            return x;
        }

        var visual = Draw(1, 5, 8);
        var text = Draw(1, 2, 6);
        var padded = engine.TensorConcatenate(new[] { text, Draw(1, 1, 6) }, 1);
        var mask = new Tensor<double>(new[] { 1.0, 1.0, 0.0 }, new[] { 1, 3 });
        using (new NoGradScope<double>())
        {
            var (plainVisual, plainText) = block.Forward(visual, text);
            // A padding token (attention_mask_l = 0) reaches no visual token and leaves the valid tokens' updates alone.
            var (maskedVisual, maskedText) = block.Forward(visual, padded, keyMask: mask);
            AssertClose(plainVisual.ToArray(), maskedVisual, 1e-12, "visual update with a padding token");
            AssertClose(plainText.ToArray(), engine.TensorSlice(maskedText, new[] { 0, 0, 0 }, new[] { 1, 2, 6 }), 1e-12, "valid tokens' update");
            // An all-valid mask is the unmasked (pooled-prompt) path.
            var (allValid, _) = block.Forward(visual, text, keyMask: new Tensor<double>(new[] { 1.0, 1.0 }, new[] { 1, 2 }));
            AssertClose(plainVisual.ToArray(), allValid, 1e-15, "all-valid mask");

            // agg_lang_feat: the padding token is left out of the average; without a layout every token counts.
            var tokens = new PromptTokens<double>(mask, null);
            var mean = engine.ReduceMean(text, new[] { 1 }, true).ToArray();
            AssertClose(mean, PromptTokens<double>.Pool(engine, padded, tokens), 1e-12, "masked pooling");
            AssertClose(mean, PromptTokens<double>.Pool(engine, text, null), 1e-15, "pooling without a layout");
        }

        // convert_grounding_to_od_logits: class 0 averages tokens 0 and 1, class 1 is token 2.
        var map = new Tensor<double>(new[] { 0.5, 0.0, 0.5, 0.0, 0.0, 1.0 }, new[] { 3, 2 });
        var logits = new Tensor<double>(new[] { 1.0, 3.0, 7.0 }, new[] { 1, 1, 3 });
        var classes = PromptTokens<double>.ToClasses(engine, logits, new PromptTokens<double>(new Tensor<double>(new[] { 1.0, 1.0, 1.0 }, new[] { 1, 3 }), map));
        Assert.Equal(new[] { 1, 1, 2 }, classes.Shape.ToArray());
        Assert.Equal(new[] { 2.0, 7.0 }, classes.ToArray());
        Assert.Same(logits, PromptTokens<double>.ToClasses(engine, logits, null));
    }

    // compute_cost (matcher.py): a class split into several tokens costs the mean of its tokens' focal costs.
    [Fact]
    public void SimOtaClassCost_OfATokenCaption_IsTheMeanOverTheClassTokens()
    {
        double[] logits = { 0.3, -1.2, 2.0 };
        var map = new[] { 0.0, 0.5, 0.5 };   // [L = 3, K = 1]: the class is tokens 1 and 2
        double Cost(double x)
        {
            double p = 1 / (1 + Math.Exp(-x));
            return 0.25 * (1 - p) * (1 - p) * -Math.Log(p + 1e-8) - 0.75 * p * p * -Math.Log(1 - p + 1e-8);
        }

        Assert.Equal((Cost(-1.2) + Cost(2.0)) / 2, SimOtaMatcher.FocalClassCost(logits, 3, 0, 0, map), 12);
        Assert.Equal(Cost(2.0), SimOtaMatcher.FocalClassCost(logits, 3, 0, 2, null), 12);
    }

    // ---- BertTextEncoder against Hugging Face BertModel (tools/reference-data/bert_text_encoder_reference.py) ----

    private static string ReferenceFile(string name)
    {
        string relative = Path.Combine("ComputerVision", "ReferenceData", name);
        string path = Path.Combine(AppContext.BaseDirectory, relative);
        if (File.Exists(path)) return path;
        var dir = new DirectoryInfo(AppContext.BaseDirectory);
        while (dir is not null && !File.Exists(Path.Combine(dir.FullName, "tests", "AiDotNet.Tests", relative))) dir = dir.Parent;
        return Path.Combine(dir?.FullName ?? throw new FileNotFoundException(name), "tests", "AiDotNet.Tests", relative);
    }

    /// <summary>The fixture's tiny BERT: hidden 32, 2 layers, 4 heads, its 40-token vocabulary, length 12.</summary>
    private static AiDotNet.VisionLanguage.Encoders.BertTextEncoderOptions TinyBertOptions() => new()
    {
        TokenizerPath = ReferenceFile("bert_text_encoder_vocab.txt"),
        WeightsPath = ReferenceFile("bert_text_encoder_reference.safetensors"),
        Hidden = 32,
        Layers = 2,
        Heads = 4,
        MaxLength = 12,
    };

    [Fact]
    public void BertTextEncoder_MatchesHuggingFaceBertModel_WithPaddingSpecialTokensAndTruncation()
    {
        var fixture = JsonDocument.Parse(File.ReadAllText(ReferenceFile("bert_text_encoder_reference.json"))).RootElement;
        var encoder = new AiDotNet.VisionLanguage.Encoders.BertTextEncoder<double>(TinyBertOptions());
        Assert.Equal(32, encoder.TextEmbeddingDimension);
        Assert.Equal(12, encoder.MaxSequenceLength);
        foreach (var c in fixture.GetProperty("cases").EnumerateArray())
        {
            string text = c.GetProperty("text").GetString() ?? string.Empty;
            var ids = c.GetProperty("ids").EnumerateArray().Select(v => v.GetInt32()).ToArray();
            var mask = Values(c.GetProperty("mask"));
            var hidden = Values(c.GetProperty("hidden"));
            // [CLS] ... [SEP] then [PAD] up to 12, truncated at 12 (BertTokenizer, padding="max_length").
            Assert.Equal(ids, encoder.Tokenize(text).Ids);
            var (tokens, tokenMask) = encoder.EncodeTokens(text);
            Assert.Equal(new[] { 12, 32 }, tokens.Shape.ToArray());
            Assert.Equal(mask, tokenMask.ToArray());
            AssertClose(hidden, tokens, 1e-9, $"last_hidden_state of '{text}'");
            // The pooled embedding averages the valid tokens (agg_lang_feat).
            int valid = mask.Count(m => m > 0.5);
            var pooled = encoder.EncodeText(text).ToArray();
            Assert.Equal(32, pooled.Length);
            for (int d = 0; d < 32; d++)
                Assert.Equal(Enumerable.Range(0, 12).Where(i => mask[i] > 0.5).Sum(i => hidden[i * 32 + d]) / valid, pooled[d], 9);
        }
    }

    [Fact]
    public void BertTextEncoder_RejectsAMissingOrMismatchedCheckpoint()
    {
        var wrongWidth = TinyBertOptions();
        wrongWidth.Hidden = 64;
        Assert.ThrowsAny<InvalidDataException>(() => new AiDotNet.VisionLanguage.Encoders.BertTextEncoder<double>(wrongWidth));
        var missing = TinyBertOptions();
        missing.WeightsPath = Path.Combine(Path.GetTempPath(), Guid.NewGuid().ToString("N") + ".safetensors");
        Assert.Throws<FileNotFoundException>(() => new AiDotNet.VisionLanguage.Encoders.BertTextEncoder<double>(missing));
        var heads = TinyBertOptions();
        heads.Heads = 5;
        Assert.Throws<ArgumentException>(() => new AiDotNet.VisionLanguage.Encoders.BertTextEncoder<double>(heads));
    }

    [Fact]
    public void BertTextEncoder_CreateNetwork_CopiesTheLoadedWeightsWithoutTheCheckpoint()
    {
        var options = TinyBertOptions();
        string checkpoint = Path.Combine(Path.GetTempPath(), Guid.NewGuid().ToString("N") + ".safetensors");
        File.Copy(ReferenceFile("bert_text_encoder_reference.safetensors"), checkpoint);
        AiDotNet.VisionLanguage.Encoders.BertTextEncoder<double> encoder;
        try
        {
            options.WeightsPath = checkpoint;
            encoder = new AiDotNet.VisionLanguage.Encoders.BertTextEncoder<double>(options);
        }
        finally
        {
            File.Delete(checkpoint);
        }

        double[] Weights(AiDotNet.NeuralNetworks.BertNetwork<double> network)
            => network.OwnedLayers.SelectMany(layer => layer.GetParameters().ToArray()).ToArray();
        AiDotNet.NeuralNetworks.BertNetwork<double> Copy()
            => encoder.CreateNetwork(AiDotNet.Tensors.Engines.AiDotNetEngine.Current, new List<AiDotNet.NeuralNetworks.Layers.LayerBase<double>>());
        var original = new AiDotNet.VisionLanguage.Encoders.BertTextEncoder<double>(TinyBertOptions());
        var expected = Weights(original.CreateNetwork(AiDotNet.Tensors.Engines.AiDotNetEngine.Current,
            new List<AiDotNet.NeuralNetworks.Layers.LayerBase<double>>()));
        var hidden = encoder.EncodeTokens("person").tokens.ToArray();
        Assert.Equal(original.EncodeTokens("person").tokens.ToArray(), hidden);

        var copy = Copy();
        Assert.Contains(expected, v => v != 0);
        Assert.Equal(expected, Weights(copy));
        // The copy has its own storage: changing it changes neither the encoder nor a later copy.
        foreach (var layer in copy.OwnedLayers)
            layer.SetParameters(new AiDotNet.Tensors.LinearAlgebra.Vector<double>(layer.GetParameters().ToArray().Select(v => v + 1).ToArray()));
        Assert.Equal(hidden, encoder.EncodeTokens("person").tokens.ToArray());
        Assert.Equal(expected, Weights(Copy()));
    }

    // Through the facade: UNINEXT with BERT token prompts (the class-name caption, its mask and positive map) trains.
    [Fact(Timeout = 600000)]
    public async System.Threading.Tasks.Task UNINEXT_BertTokenPrompts_TrainThroughTheBuilder()
    {
        var encoder = new AiDotNet.VisionLanguage.Encoders.BertTextEncoder<double>(TinyBertOptions());
        var model = new UNINEXT<double>(Arch(), encoder, null, null, new UNINEXTOptions
        {
            NumClasses = Classes, ClassNames = new[] { "person", "bicycle", "traffic light" }, ArchitectureOverride = TinyUninext(32), Seed = 7,
        });
        // UNINEXT owns a trainable copy of BERT (FREEZE_TEXT_ENCODER = False), appended to its parameters: the tiny BERT's
        // embeddings 40*32 + 512*32 + 2*32 + LayerNorm 64, and per layer Q/K/V/O 4*(32*32+32), FFN 32*128+128 + 128*32+32
        // and two LayerNorms.
        const int bertParameters = 40 * 32 + 512 * 32 + 2 * 32 + 64 + 2 * (4 * (32 * 32 + 32) + 32 * 128 + 128 + 128 * 32 + 32 + 2 * 64);
        var configuration = TinyUninext(32);
        Assert.Equal(configuration.ParameterCount() + configuration.BatchNormStatistics() + bertParameters, model.GetParameterCount());
        Assert.Equal(new[] { 1, Classes, Size, Size }, model.Predict(Image(1)).Shape.ToArray());
        var encoderBefore = encoder.EncodeTokens("person").tokens.ToArray();
        var before = model.GetParameters().ToArray();
        var result = await new AiDotNet.AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureModel(model)
            .ConfigureDataLoader(new AiDotNet.Data.Loaders.InMemoryDataLoader<double, Tensor<double>, Tensor<double>>(Image(3), Target()))
            .BuildAsync();
        Assert.NotNull(result);
        var trained = (result.Model as NeuralNetworkBase<double>) ?? model;
        var after = trained.GetParameters().ToArray();
        Assert.Equal(before.Length, after.Length);
        Assert.All(after, v => Assert.True(!double.IsNaN(v) && !double.IsInfinity(v)));
        Assert.True(before.Zip(after, (a, b) => Math.Abs(a - b)).Max() > 1e-12, "The builder left UNINEXT's parameters unchanged.");
        // BERT (the last parameters) trained with the model, at LANG_LR; the supplied encoder itself is untouched.
        Assert.True(before.Skip(before.Length - bertParameters).Zip(after.Skip(after.Length - bertParameters), (a, b) => Math.Abs(a - b)).Max() > 1e-12,
            "BERT's weights did not change in the training step.");
        Assert.Equal(encoderBefore, encoder.EncodeTokens("person").tokens.ToArray());

        // A referring expression is scored by its [CLS] token.
        var referred = model.SegmentFromExpression(Image(5), "the man in the red shirt");
        Assert.Equal(new[] { 1, Size, Size }, referred.Masks.Shape.ToArray());
    }

    [Fact]
    public void UninextRetrievalHead_MatchesTheReferenceVlAlign()
    {
        var f = UninextFixture().GetProperty("retrieval");
        int n = f.GetProperty("queries_count").GetInt32(), d = f.GetProperty("dim").GetInt32(), dl = f.GetProperty("text_dim").GetInt32();
        var queries = Values(f.GetProperty("queries"));
        int b = queries.Length / (n * d), l = Values(f.GetProperty("prompts")).Length / (b * dl);
        var w = f.GetProperty("weights");
        double[] W(string name) => Values(w.GetProperty(name));
        var head = new PromptRetrievalHead<double>(AiDotNetEngine.Current, new List<ILayer<double>>(), d, dl);
        LoadLinear(head.TextProjection, dl, d, W("dot_product_projection_text.weight"), W("dot_product_projection_text.bias"));
        LoadLinear(head.PromptBias, dl, 1, W("bias_lang"), W("bias0"));
        LoadLinear(head.LogScale, 1, 1, W("log_scale"), null);
        using (new NoGradScope<double>())
            AssertClose(Values(f.GetProperty("logits")), head.Forward(Values(f.GetProperty("queries"), b, n, d), Values(f.GetProperty("prompts"), b, l, dl)),
                1e-10, "retrieval logits");
        Assert.Equal(197_634, PromptRetrievalHead<double>.ParameterCount(256, 768));
    }

    [Fact]
    public void UninextCondInstMaskHead_MatchesTheReferenceDynamicMaskHead()
    {
        var f = UninextFixture().GetProperty("condinst");
        int dim = f.GetProperty("dim").GetInt32(), q = f.GetProperty("queries").GetInt32(), image = f.GetProperty("image").GetInt32();
        var w = f.GetProperty("weights");
        var head = new CondInstMaskHead<double>(AiDotNetEngine.Current, new List<LayerBase<double>>(), dim);
        foreach (var (conv, name) in new[] { (head.Lay3, "lay3"), (head.Lay4, "lay4"), (head.Lay5, "jia_dcn"), (head.Lay1, "lay1"), (head.Lay2, "lay2") })
            conv.SetParameters(new Vector<double>(Values(w.GetProperty(name + ".weight")).Concat(Values(w.GetProperty(name + ".bias"))).ToArray()));
        int b = Values(f.GetProperty("centers")).Length / (q * 2);
        using (new NoGradScope<double>())
        {
            var features = head.Features(Values(f.GetProperty("stride32"), b, dim, image / 32, image / 32),
                Values(f.GetProperty("stride16"), b, dim, image / 16, image / 16), Values(f.GetProperty("stride8"), b, dim, image / 8, image / 8));
            AssertClose(Values(f.GetProperty("features")), features, 1e-10, "mask-branch features");
            var parameters = Values(f.GetProperty("parameters"));
            var masks = head.Masks(features, new Tensor<double>(new[] { b, q, parameters.Length / (b * q) }, new Vector<double>(parameters)),
                Values(f.GetProperty("centers"), b, q, 2), image, image);
            Assert.Equal(new[] { b, q, f.GetProperty("mask_height").GetInt32(), f.GetProperty("mask_width").GetInt32() }, masks.Shape.ToArray());
            AssertClose(Values(f.GetProperty("masks")), masks, 1e-9, "dynamic masks");
        }

        Assert.Equal(169, CondInstMaskHead<double>.DynamicParameterCount(256));
        Assert.Equal(1_922_376, CondInstMaskHead<double>.ParameterCount(256));
    }

    [Fact]
    public void UninextSimOta_MatchesTheReferenceForwardOta()
    {
        foreach (var c in UninextFixture().GetProperty("simota").EnumerateArray())
        {
            var (queries, objects) = SimOtaMatcher.Match(Values(c.GetProperty("logits")), c.GetProperty("classes").GetInt32(),
                Values(c.GetProperty("boxes")), c.GetProperty("labels").EnumerateArray().Select(v => v.GetInt32()).ToArray(),
                Values(c.GetProperty("targets")));
            Assert.Equal(c.GetProperty("matched_queries").EnumerateArray().Select(v => v.GetInt32()), queries);
            Assert.Equal(c.GetProperty("matched_objects").EnumerateArray().Select(v => v.GetInt32()), objects);
        }
    }

    [Fact]
    public void UninextContrastiveDenoising_MatchesTheReferencePrepareForCdn()
    {
        var f = UninextFixture().GetProperty("denoising");
        var labels = f.GetProperty("labels").EnumerateArray().Select(l => l.EnumerateArray().Select(v => v.GetInt32()).ToArray()).ToArray();
        var boxes = f.GetProperty("boxes").EnumerateArray().Select(e => Values(e)).ToArray();
        var signs = f.GetProperty("signs").EnumerateArray().Select(v => v.GetInt32()).ToArray();
        var parts = Values(f.GetProperty("parts"));
        int nextSign = 0, nextPart = 0;
        var denoising = MaskDinoDenoising.CreateContrastive(labels, boxes, f.GetProperty("dn_number").GetInt32(), 1.0,
            () => parts[nextPart++], _ => signs[nextSign++]);
        Assert.NotNull(denoising);
        if (denoising is null) return;
        Assert.Equal(signs.Length, nextSign);
        Assert.Equal(parts.Length, nextPart);
        Assert.Equal(f.GetProperty("single_padding").GetInt32(), denoising.SinglePad);
        Assert.Equal(f.GetProperty("dn_num").GetInt32(), denoising.Groups);
        AssertClose(Values(f.GetProperty("query_boxes")), new Tensor<double>(denoising.UnsigmoidBoxes, new[] { denoising.UnsigmoidBoxes.Length }),
            1e-12, "denoising boxes");
        int total = denoising.PadSize + f.GetProperty("matching_queries").GetInt32();
        var attend = denoising.AttendMask(1, total);
        var blocked = f.GetProperty("blocked").EnumerateArray().Select(v => v.GetInt32()).ToArray();
        for (int i = 0; i < total * total; i++) Assert.Equal(blocked[i] == 0, attend[i]);
        // Only the positive copies are supervised: copy g of object t is query g * 2 * max + t.
        var (segment, prediction) = denoising.Pairs(0);
        Assert.Equal(new[] { 0, 1, 0, 1 }, segment);
        Assert.Equal(new[] { 0, 1, 4, 5 }, prediction);
    }

    [Fact]
    public void MixedQueryTransformer_TinySwinConfiguration_CountShapeAndTraining()
    {
        var options = new MixedQueryTransformerOptions
        {
            NumClasses = Classes, ArchitectureOverride = TinyMaskDino(TinySwin(), 4, 2, false) with { TextDim = 12 }, Seed = 7,
        };
        var model = new MixedQueryTransformer<double>(Arch(), options: options);
        var configuration = MixedQueryTransformer<double>.CreateConfiguration(options, Size, Size);
        Assert.Equal(12, configuration.TextDim);
        AssertCountShapeAndTraining(model, configuration.ParameterCount() + configuration.BatchNormStatistics());
    }

    private static MixedQueryTransformer<double> TinyMqFormer(AiDotNet.Tests.Helpers.DeterministicTextEncoder<double>? encoder, string[]? names)
    {
        var options = new MixedQueryTransformerOptions
        {
            NumClasses = Classes, ArchitectureOverride = TinyMaskDino(TinyResNet(), 4, 2, false), Seed = 7, ClassNames = names,
        };
        return encoder is null
            ? new MixedQueryTransformer<double>(Arch(), options: options)
            : new MixedQueryTransformer<double>(Arch(), encoder, null, null, options);
    }

    [Fact]
    public void MixedQueryTransformer_ClassifiesQueriesAgainstTheLabelTextEmbeddings()
    {
        var encoder = new AiDotNet.Tests.Helpers.DeterministicTextEncoder<double>(10);
        var names = new[] { "person", "a person wearing a red shirt", "sky" };
        using var model = TinyMqFormer(encoder, names);
        var network = model.Network ?? throw new InvalidOperationException("native network expected");
        var head = network.TextClassifier ?? throw new InvalidOperationException("text-space head expected");

        // The labels are encoded as given (no template, no background column); the text space is the encoder's width.
        Assert.Equal(10, network.Configuration.TextDim);
        Assert.Equal(new[] { 10, Classes }, head.ClassEmbeddings.Shape.ToArray());
        var table = head.ClassEmbeddings.ToArray();
        for (int col = 0; col < Classes; col++)
        {
            var raw = encoder.EncodeText(names[col]).ToArray();
            double norm = Math.Sqrt(raw.Sum(x => x * x));
            for (int j = 0; j < 10; j++) Assert.Equal(raw[j] / norm, table[j * Classes + col], 12);
        }

        // exp(logit_scale) * cos(q @ class_embed, t_c), computed independently.
        const int n = 4, d = 16;
        var random = new Random(9);
        var q = new Tensor<double>(new[] { 2, n, d });
        for (int i = 0; i < q.Length; i++) q[i] = random.NextDouble() * 2 - 1;
        head.LogitScale.SetParameters(new Vector<double>(new[] { -0.3 }));
        var expected = Mask2FormerFamilyReferenceTests.ReferenceTextSpaceLogits(q.ToArray(), 2 * n, d,
            head.Projection.GetWeights().ToArray(), 10, table, Classes, -0.3);
        var actual = head.Logits(q).ToArray();
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++) Assert.Equal(expected[i], actual[i], 10);

        // The linear class head is gone: class_embed [16, 10] and logit_scale replace it.
        var configuration = MixedQueryTransformer<double>.CreateConfiguration(new MixedQueryTransformerOptions
        { NumClasses = Classes, ArchitectureOverride = TinyMaskDino(TinyResNet(), 4, 2, false) }, Size, Size, 3, 10);
        Assert.Equal(16L * 10 + 1, configuration.ClassHeadParameterCount());
        Assert.Equal(configuration.ParameterCount() + configuration.BatchNormStatistics(), model.GetParameterCount());
    }

    [Fact]
    public void MixedQueryTransformer_RenamingTheLabels_ChangesThePrediction()
    {
        using var a = TinyMqFormer(new AiDotNet.Tests.Helpers.DeterministicTextEncoder<double>(10), new[] { "person", "car", "sky" });
        using var b = TinyMqFormer(new AiDotNet.Tests.Helpers.DeterministicTextEncoder<double>(10), new[] { "person", "bus", "sky" });
        Assert.Equal(a.GetParameters().ToArray(), b.GetParameters().ToArray());
        Assert.NotEqual(a.Predict(Image(2)).ToArray(), b.Predict(Image(2)).ToArray());
    }

    [Fact]
    public void MixedQueryTransformer_LabelEmbeddings_SurviveSerializationAndClone()
    {
        using var model = TinyMqFormer(new AiDotNet.Tests.Helpers.DeterministicTextEncoder<double>(512), new[] { "person", "car", "sky" });
        var image = Image(4);
        var embeddings = (model.Network?.TextClassifier ?? throw new InvalidOperationException()).ClassEmbeddings.ToArray();
        var prediction = model.Predict(image).ToArray();

        // Without an encoder the model holds the fixed table (CLIP-B's 512 wide) until the saved embeddings replace it.
        using var restored = TinyMqFormer(null, null);
        var restoredHead = restored.Network?.TextClassifier ?? throw new InvalidOperationException();
        Assert.NotEqual(embeddings, restoredHead.ClassEmbeddings.ToArray());
        restored.Deserialize(model.Serialize());
        Assert.Equal(embeddings, restoredHead.ClassEmbeddings.ToArray());
        Assert.Equal(prediction, restored.Predict(image).ToArray());

        using var clone = Assert.IsType<MixedQueryTransformer<double>>(model.Clone());
        Assert.Equal(embeddings, (clone.Network?.TextClassifier ?? throw new InvalidOperationException()).ClassEmbeddings.ToArray());
        Assert.Equal(prediction, clone.Predict(image).ToArray());
    }

    [Fact]
    public void UniVS_TinyConfiguration_CountShapeAndTraining()
    {
        var configuration = new Mask2FormerNetworkConfiguration
        {
            Backbone = TinyResNet(), Dim = 16, EncoderLayers = 1, EncoderFeedForward = 24, FeedForward = 32, DecoderLayers = 3,
            Queries = 5, Classes = Classes,
        };
        var model = new UniVS<double>(Arch(), options: new UniVSOptions { NumClasses = Classes, ArchitectureOverride = configuration, Seed = 7 });
        AssertCountShapeAndTraining(model, configuration.ParameterCount() + configuration.BatchNormStatistics());
    }

    [Fact]
    public void KMaXDeepLab_TinyPixelDecoder_CountShapeAndTraining()
    {
        // Five stride-2 convolutions: the decoder reads the stride-4 to stride-32 stages (8, 8, 16 and 16 channels).
        IActivationFunction<double> identity = new IdentityActivation<double>();
        var backbone = new List<ILayer<double>>
        {
            new ConvolutionalLayer<double>(8, 3, 2, 1, identity), new ConvolutionalLayer<double>(8, 3, 2, 1, identity),
            new ConvolutionalLayer<double>(8, 3, 2, 1, identity), new ConvolutionalLayer<double>(16, 3, 2, 1, identity),
            new ConvolutionalLayer<double>(16, 3, 2, 1, identity),
        };
        var options = new KMaXDeepLabOptions
        {
            NumClasses = Classes, NumClusterCenters = 3, PixelEmbeddingDimension = 4, NumKMeansIterations = 2, QueryDimension = 8,
            NumAttentionHeads = 2, FeedForwardDimension = 16, PixelHeadDimension = 6, Seed = 7,
            SemanticAsppDimension = 4, SemanticAtrousRates = [1, 2], SemanticDecoderDimension = 4,
            SemanticLowLevelProjections = [3, 2], SemanticHeadDimension = 4,
            PixelDecoderLayers = [1, 2, 1, 1], PixelDecoderChannels = [8, 8, 4, 2],
        };
        var model = new KMaXDeepLab<double>(Arch(Size, backbone), options: options);
        var before = model.Predict(Image(3));
        Assert.Equal(Size, before.Shape[before.Rank - 1]);
        Assert.Equal(Size, before.Shape[before.Rank - 2]);

        var pixelDecoder = model.GetPixelDecoderLayers();
        var shape = new KMaXPixelDecoderShape(options.PixelDecoderLayers, options.PixelDecoderChannels);
        Assert.Equal(shape.ParameterCount(new[] { 8, 8, 16, 16 }),
            TapeTrainingStep<double>.CollectParameters(pixelDecoder, -1).Sum(p => p.Length));

        // Two stages over the stride-32 and stride-16 outputs (32 channels each); the final predictor reads 8 channels.
        var decoder = model.GetDecoderLayers();
        var decoderShape = new KMaXDecoderShape(4, 8, 2, 16, Classes + 1, 6, options.VoidPriorProbability);
        Assert.Equal(KMaXTransformerDecoder.ParameterCount(decoderShape, 3, new[] { 32, 32 }, 8),
            TapeTrainingStep<double>.CollectParameters(decoder, -1).Sum(p => p.Length));

        AssertTrainingStepMoves(model.Predict, (x, y) => model.Train(x, y), KMaXTarget());
    }

    /// <summary>kMaX-DeepLab's semantic target <c>[1, H, W]</c>: the same three regions as <see cref="Target"/>.</summary>
    private static Tensor<double> KMaXTarget()
    {
        var y = new Tensor<double>(new[] { 1, Size, Size });
        for (int r = 0; r < Size; r++)
            for (int c = 0; c < Size; c++)
                y[0, r, c] = r >= 3 * Size / 4 ? 2 : c < Size / 2 ? 0 : 1;
        return y;
    }

    [Fact]
    public void MaskDinoDecoder_BoxSineEmbedding_MatchesDinoOrdering()
    {
        // gen_sineembed_for_position: (y, x, w, h), each F channels: sin on even, cos on odd, 10000^(2 floor(i/2) / F).
        var boxes = new Tensor<double>(new[] { 0.25, 0.75, 0.5, 0.125 }, new[] { 1, 1, 4 });
        var embedding = MaskDinoNetwork<double>.BoxSineEmbedding(boxes, 4);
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

    [Fact]
    public void MaskDinoDecoder_MaskToBoxInitialization_MatchesMasksToBoxes()
    {
        // box_ops.masks_to_boxes on logits > 0, then box_xyxy_to_cxcywh / (w, h, w, h) and inverse_sigmoid (eps 1e-5).
        int h = 4, w = 5;
        var logits = Enumerable.Repeat(-1.0, 2 * h * w).ToArray();
        logits[1 * w + 1] = 2;   // (x 1, y 1)
        logits[2 * w + 3] = 0.5; // (x 3, y 2)
        logits[3 * w + 2] = 0;   // not foreground (logit 0)
        var boxes = MaskDinoNetwork<double>.MaskBoxes(logits, 2, h, w);
        double Logit(double p) => Math.Log(Math.Max(p, 1e-5) / Math.Max(1 - p, 1e-5));
        double[] expected = { Logit(2.0 / w), Logit(1.5 / h), Logit(2.0 / w), Logit(1.0 / h) };
        for (int j = 0; j < 4; j++) Assert.Equal(expected[j], boxes[j], 12);
        // An empty mask: x1 = y1 = 1e8 and x2 = y2 = 0, so cx, cy clamp to 1 and w, h to 0.
        Assert.Equal(new[] { Logit(1), Logit(1), Logit(0), Logit(0) }, boxes.Skip(4).ToArray());
    }

    // ---- Mask DINO criterion, point sampling and denoising (tools/reference-data/maskdino_loss_reference.py) ----

    private static JsonElement LossFixture(string name = "maskdino_loss_reference.json")
    {
        string relative = Path.Combine("ComputerVision", "ReferenceData", name);
        string path = Path.Combine(AppContext.BaseDirectory, relative);
        if (!File.Exists(path))
        {
            var dir = new DirectoryInfo(AppContext.BaseDirectory);
            while (dir is not null && !File.Exists(Path.Combine(dir.FullName, "tests", "AiDotNet.Tests", relative))) dir = dir.Parent;
            path = Path.Combine(dir?.FullName ?? throw new FileNotFoundException(name), "tests", "AiDotNet.Tests", relative);
        }
        return JsonDocument.Parse(File.ReadAllText(path)).RootElement;
    }

    private static int[] Integers(JsonElement e) => e.EnumerateArray().Select(v => v.GetInt32()).ToArray();

    /// <summary>prepare_for_dn on the fixture's segments with the reference's recorded torch.rand / randint draws.</summary>
    private static MaskDinoDenoising? FixtureDenoising(JsonElement k)
    {
        var uniform = new Queue<double>(Values(k.GetProperty("u_label")).Concat(Values(k.GetProperty("u_box"))));
        var integer = new Queue<int>(Integers(k.GetProperty("new_labels")));
        var labels = k.GetProperty("gt_labels").EnumerateArray().Select(Integers).ToArray();
        var boxes = k.GetProperty("gt_boxes").EnumerateArray().Select(e => Values(e)).ToArray();
        var plan = MaskDinoDenoising.Create(labels, boxes, k.GetProperty("classes").GetInt32(), k.GetProperty("dn_num").GetInt32(),
            k.GetProperty("noise_scale").GetDouble(), uniform.Dequeue, _ => integer.Dequeue());
        Assert.Empty(uniform);
        Assert.Empty(integer);
        return plan;
    }

    [Fact]
    public void MaskDinoDenoising_MatchesTheReferenceQueriesAndAttentionMask()
    {
        var k = LossFixture();
        var plan = FixtureDenoising(k) ?? throw new InvalidOperationException("No denoising group was built.");
        Assert.Equal(k.GetProperty("groups").GetInt32(), plan.Groups);
        Assert.Equal(k.GetProperty("single_pad").GetInt32(), plan.SinglePad);
        Assert.Equal(k.GetProperty("pad_size").GetInt32(), plan.PadSize);
        Assert.Equal(Integers(k.GetProperty("slot_labels")), plan.Labels);
        var boxes = Values(k.GetProperty("slot_boxes"));
        Assert.Equal(boxes.Length, plan.UnsigmoidBoxes.Length);
        for (int i = 0; i < boxes.Length; i++) Assert.True(Math.Abs(boxes[i] - plan.UnsigmoidBoxes[i]) < 1e-12, $"box[{i}]");

        // The reference mask is true where attention is blocked; the engine's is true where it is allowed.
        int total = plan.PadSize + k.GetProperty("queries").GetInt32();
        var blocked = Integers(k.GetProperty("attn_mask_blocked"));
        var attend = plan.AttendMask(2, total);
        Assert.Equal(new[] { plan.Batch, 2, total, total }, attend.Shape.ToArray());
        for (int b = 0; b < plan.Batch; b++)
            for (int h = 0; h < 2; h++)
                for (int q = 0; q < total; q++)
                    for (int key = 0; key < total; key++)
                        Assert.Equal(blocked[q * total + key] == 0, attend[b, h, q, key]);
    }

    [Fact]
    public void MaskDinoCriterion_MatchesTheReferenceLossAndGradients()
    {
        var k = LossFixture();
        int batch = k.GetProperty("batch").GetInt32(), classes = k.GetProperty("classes").GetInt32();
        int height = k.GetProperty("height").GetInt32(), width = k.GetProperty("width").GetInt32();
        int maskHeight = k.GetProperty("mask_height").GetInt32(), maskWidth = k.GetProperty("mask_width").GetInt32();
        var plan = FixtureDenoising(k);
        var draws = new Queue<double>(Values(k.GetProperty("point_draws")));
        var weights = MaskDinoLossWeights.MaskDino with
        {
            Points = new MaskPointSamplingSettings(k.GetProperty("points").GetInt32(), k.GetProperty("oversample_ratio").GetDouble(),
                k.GetProperty("importance_sample_ratio").GetDouble()),
        };
        var target = new Tensor<double>(new[] { batch, height, width }, new Vector<double>(Values(k.GetProperty("labels"))));

        var leaves = new List<(Tensor<double> Tensor, double[] Grad)>();
        Tensor<double> Leaf(JsonElement part, string key, int queries, int columns)
        {
            var e = part.GetProperty(key);
            var tensor = new Tensor<double>(new[] { batch, queries, columns }, new Vector<double>(Values(e.GetProperty("value"))));
            leaves.Add((tensor, Values(e.GetProperty("grad"))));
            return tensor;
        }

        MaskDinoPrediction<double> Prediction(JsonElement part, MaskDinoPrediction<double>? denoising)
        {
            int queries = part.GetProperty("pred_boxes").GetProperty("value").GetArrayLength() / (batch * 4);
            return new MaskDinoPrediction<double>(Leaf(part, "pred_logits", queries, classes),
                Leaf(part, "pred_masks", queries, maskHeight * maskWidth), Leaf(part, "pred_boxes", queries, 4), maskHeight, maskWidth, denoising);
        }

        var predictions = new List<MaskDinoPrediction<double>>();
        foreach (var stage in k.GetProperty("stages").EnumerateArray())
        {
            var parts = stage.EnumerateArray().ToArray();
            var denoising = parts.Length > 1 ? Prediction(parts[1], null) : null;
            predictions.Add(Prediction(parts[0], denoising));
        }

        Tensor<double> loss;
        Dictionary<Tensor<double>, Tensor<double>> grads;
        using (var tape = new GradientTape<double>())
        {
            loss = MaskDinoSetLoss.Loss(predictions, target, classes, 255, weights, plan, draws.Dequeue);
            grads = tape.ComputeGradients(loss, sources: leaves.Select(l => l.Tensor).ToArray());
        }

        Assert.Empty(draws);

        double expected = k.GetProperty("loss").GetDouble();
        Assert.True(Math.Abs(expected - loss[0]) < 1e-9 * Math.Max(1, Math.Abs(expected)), $"{expected} vs {loss[0]}");
        for (int l = 0; l < leaves.Count; l++)
        {
            var grad = grads[leaves[l].Tensor];
            for (int i = 0; i < leaves[l].Grad.Length; i++)
                Assert.True(Math.Abs(leaves[l].Grad[i] - grad[i]) < 1e-9, $"leaf {l} grad[{i}]: {leaves[l].Grad[i]} vs {grad[i]}");
        }
    }

    // ---- Mask2Former criterion with point sampling (tools/reference-data/mask2former_loss_reference.py) ----

    [Fact]
    public void Mask2FormerCriterion_WithPointSampling_MatchesTheReferenceLossAndGradients()
    {
        var k = LossFixture("mask2former_loss_reference.json");
        int batch = k.GetProperty("batch").GetInt32(), classes = k.GetProperty("classes").GetInt32();
        int queries = k.GetProperty("queries").GetInt32();
        int height = k.GetProperty("height").GetInt32(), width = k.GetProperty("width").GetInt32();
        var draws = new Queue<double>(Values(k.GetProperty("point_draws")));
        var points = new MaskPointSamplingSettings(k.GetProperty("points").GetInt32(), k.GetProperty("oversample_ratio").GetDouble(),
            k.GetProperty("importance_sample_ratio").GetDouble());
        var classLogits = new Tensor<double>(new[] { batch, queries, classes + 1 },
            new Vector<double>(Values(k.GetProperty("class_logits").GetProperty("value"))));
        var maskLogits = new Tensor<double>(new[] { batch, queries, height * width },
            new Vector<double>(Values(k.GetProperty("mask_logits").GetProperty("value"))));
        var gtClasses = k.GetProperty("gt_classes").EnumerateArray().Select(Integers).ToArray();
        var gtMasks = k.GetProperty("gt_masks").EnumerateArray().Select(Values).ToArray();
        var segments = Enumerable.Range(0, batch).Select(i => new MaskSetPredictionLoss.Segments<double>(
            new Tensor<double>(new[] { gtClasses[i].Length, height * width }, new Vector<double>(gtMasks[i])), gtClasses[i])).ToArray();

        Tensor<double> loss;
        Dictionary<Tensor<double>, Tensor<double>> grads;
        using (var tape = new GradientTape<double>())
        {
            loss = MaskSetPredictionLoss.Mask2Former(classLogits, maskLogits, segments, points, height, width, draws.Dequeue);
            grads = tape.ComputeGradients(loss, sources: new[] { classLogits, maskLogits });
        }

        Assert.Empty(draws);
        double expected = k.GetProperty("loss").GetDouble();
        Assert.True(Math.Abs(expected - loss[0]) < 1e-9 * Math.Max(1, Math.Abs(expected)), $"{expected} vs {loss[0]}");
        foreach (var (leaf, key) in new[] { (classLogits, "class_logits"), (maskLogits, "mask_logits") })
        {
            var reference = Values(k.GetProperty(key).GetProperty("grad"));
            var grad = grads[leaf];
            for (int i = 0; i < reference.Length; i++)
                Assert.True(Math.Abs(reference[i] - grad[i]) < 1e-9, $"{key} grad[{i}]: {reference[i]} vs {grad[i]}");
        }
    }

    [Fact]
    public void MaskDinoTraining_ReachesTheProposalProjectionBoxHeadAndLabelEmbedding()
    {
        var configuration = TinyMaskDino(TinyResNet(), 6, 0, false);
        var layers = new List<LayerBase<double>>();
        var network = new MaskDinoNetwork<double>(AiDotNetEngine.Current, layers, configuration, new Random(7));
        var heads = network.HeadLayers;
        // enc_output, enc_output_norm, the shared box head's last layer (zero-initialized) and label_enc.
        var watched = new[] { heads[0], heads[1], heads[11], heads[heads.Count - 1] };
        var parameters = watched.Select(h => TapeTrainingStep<double>.CollectParameters(new[] { h }, -1)).ToArray();
        Dictionary<Tensor<double>, Tensor<double>> grads;
        using (var tape = new GradientTape<double>())
        {
            var loss = MaskDinoSetLoss.Loss(network, Image(3), KMaXTarget(), Classes, null, MaskDinoLossWeights.MaskDino);
            grads = tape.ComputeGradients(loss, sources: parameters.SelectMany(p => p).ToArray());
        }

        for (int i = 0; i < watched.Length; i++)
        {
            Assert.NotEmpty(parameters[i]);
            double largest = parameters[i].Max(p => grads.TryGetValue(p, out var g) ? g.ToArray().Max(Math.Abs) : 0.0);
            Assert.True(largest > 0, $"Head {i} received no gradient.");
        }
    }

    private static void AssertCountShapeAndTraining(NeuralNetworkBase<double> model, long expectedParameters)
    {
        Assert.Equal(expectedParameters, model.GetParameterCount());
        var output = model.Predict(Image(1));
        Assert.Equal(new[] { 1, Classes, Size, Size }, output.Shape.ToArray());
        AssertTrainingStepMoves(model.Predict, (x, y) => model.Train(x, y), Target());
    }

    private static void AssertTrainingStepMoves(Func<Tensor<double>, Tensor<double>> predict, Action<Tensor<double>, Tensor<double>> train,
        Tensor<double> target)
    {
        var x = Image(3);
        var before = predict(x).ToArray();
        Assert.All(before, v => Assert.True(!double.IsNaN(v) && !double.IsInfinity(v)));
        train(x, target);
        var after = predict(x).ToArray();
        Assert.All(after, v => Assert.True(!double.IsNaN(v) && !double.IsInfinity(v)));
        Assert.True(before.Zip(after, (a, b) => Math.Abs(a - b)).Max() > 1e-9, "The training step left the prediction unchanged.");
    }

    [Theory]
    [InlineData("MaskDINO")]
    [InlineData("MixedQueryTransformer")]
    [InlineData("UNINEXT")]
    public void SetPrediction_ReplaysEvaluationAndAccumulatesItsNativeLoss(string name)
    {
        using var model = ClipModel(name, null, false);
        var a = Image(3);
        var b = Image(4);
        var y = Target();
        var objective = (ITrainingObjectiveProvider<double>)model;
        Assert.Equal(objective.EvaluateTrainingObjective(a, y), objective.EvaluateTrainingObjective(a, y));

        // Accumulation over two parts with different numbers of target masks (3 and 2) trains the set-prediction loss with
        // the whole batch's normalizers (5 masks; for UNINEXT each prediction's matched pairs over both images), the
        // denoising slots of the batch's largest image and each image's own draws, so its gradient is the gradient of one
        // step on the whole batch. On c0ee09d4a1 each part normalized by its own masks and the step averaged the parts
        // (0.5 * (g3 / 3 + g2 / 2) instead of (g3 + g2) / 5), sized the second part's denoising groups by its own 2 masks,
        // and drew both parts' noise and points from one shared stream in part order.
        var engine = AiDotNetEngine.Current;
        var x = engine.TensorConcatenate(new[] { a, b }, 0);
        var targets = engine.TensorConcatenate(new[] { y, TwoSegmentTarget() }, 0);
        using var whole = DropoutFreeModel(name);
        using var parts = DropoutFreeModel(name);
        Assert.Equal(whole.GetParameters().ToArray(), parts.GetParameters().ToArray());

        whole.Train(x, targets);
        parts.TrainWithGradientAccumulation(x, targets, batchSize: 1);

        var expected = whole.GetParameterGradients().ToArray();
        var actual = parts.GetParameterGradients().ToArray();
        Assert.Equal(expected.Length, actual.Length);
        Assert.Contains(expected, v => v != 0);
        for (int i = 0; i < expected.Length; i++)
            Assert.True(Math.Abs(expected[i] - actual[i]) <= 1e-10 * Math.Max(1.0, Math.Abs(expected[i])),
                $"Gradient {i}: one step {expected[i]}, accumulated {actual[i]}.");
        var before = whole.GetParameters().ToArray();
        var after = parts.GetParameters().ToArray();
        for (int i = 0; i < before.Length; i++)
            Assert.True(Math.Abs(before[i] - after[i]) <= 1e-10 * Math.Max(1.0, Math.Abs(before[i])),
                $"Parameter {i}: one step {before[i]}, accumulated {after[i]}.");
        Assert.Equal(whole.GetLastLoss(), parts.GetLastLoss(), 10);
    }

    // Evaluating the training objective between steps puts back every draw it made (the loss's sampled points and
    // denoising noise, the fusion dropout), so three steps with an evaluation before each train the same weights as
    // three steps without. Before the owner's c0ee09d4a1 the evaluation advanced the network's training generator
    // without BeginObjectiveEvaluation, and the next step drew different values.
    [Theory]
    [InlineData("MaskDINO")]
    [InlineData("MixedQueryTransformer")]
    [InlineData("UNINEXT")]
    public void EvaluatingTheObjective_BetweenSteps_LeavesTheTrainingUnchanged(string name)
    {
        double[] Trained(bool evaluate)
        {
            using var model = ClipModel(name, null, false);
            var x = Image(3);
            var y = Target();
            var provider = (ITrainingObjectiveProvider<double>)model;
            for (int step = 0; step < 3; step++)
            {
                if (evaluate)
                {
                    double objective = provider.EvaluateTrainingObjective(x, y);
                    Assert.False(double.IsNaN(objective) || double.IsInfinity(objective));
                }
                model.Train(x, y);
            }

            return model.GetParameters().ToArray();
        }

        Assert.Equal(Trained(evaluate: false), Trained(evaluate: true));
    }

    // Supplied whole-network layers build no native network, so the set-prediction rule steps aside and the standard step
    // trains the layers. Before the owner's c0ee09d4a1, LearningRuleTakesStep still reported the rule on supplied layers
    // and the step refused to train them.
    [Theory]
    [InlineData("MaskDINO")]
    [InlineData("MixedQueryTransformer")]
    [InlineData("UNINEXT")]
    public void SuppliedWholeNetworkLayers_TrainWithTheStandardStep(string name)
    {
        using var model = ClipModel(name, null, suppliedLayers: true);
        var before = model.GetParameters().ToArray();
        model.Train(Image(3), Target());
        var after = model.GetParameters().ToArray();
        Assert.All(after, v => Assert.False(double.IsNaN(v) || double.IsInfinity(v)));
        Assert.NotEqual(before, after);
    }

    /// <summary>A model of the family with every dropout off (the deformable layers' and UNINEXT's fusion dropout) and
    /// no gradient clip, so two training paths differ only in the gradient they compute.</summary>
    private static SegmentationModelBase<double> DropoutFreeModel(string name)
    {
        switch (name)
        {
            case "MaskDINO":
                return new MaskDINO<double>(Arch(), options: new MaskDINOOptions
                {
                    NumClasses = Classes, ArchitectureOverride = TinyMaskDino(TinyResNet(), 4, 0, false), Seed = 7, DropRate = 0,
                    MaxGradNorm = 0,
                });
            case "MixedQueryTransformer":
                return new MixedQueryTransformer<double>(Arch(), options: new MixedQueryTransformerOptions
                {
                    NumClasses = Classes, ArchitectureOverride = TinyMaskDino(TinyResNet(), 4, 2, false) with { TextDim = 12 }, Seed = 7,
                    DropRate = 0, MaxGradNorm = 0,
                });
            case "UNINEXT":
                return new UNINEXT<double>(Arch(), options: new UNINEXTOptions
                {
                    NumClasses = Classes,
                    ArchitectureOverride = TinyUninext() with { Uninext = new UninextHeadConfiguration(16, 32, 4, FusionDropout: 0) },
                    Seed = 7, DropRate = 0, MaxGradNorm = 0,
                });
            default:
                throw new ArgumentOutOfRangeException(nameof(name));
        }
    }

    /// <summary>A one-hot target with two segments: left half class 0, right half class 1.</summary>
    private static Tensor<double> TwoSegmentTarget()
    {
        var y = new Tensor<double>(new[] { 1, Classes, Size, Size });
        for (int r = 0; r < Size; r++)
            for (int c = 0; c < Size; c++)
                y[0, c < Size / 2 ? 0 : 1, r, c] = 1;
        return y;
    }

    [Fact]
    // U2Seg's panoptic objective cannot be split over accumulated parts (its FPN's BatchNorms, and its unfrozen backbone's,
    // normalize with the whole batch's statistics, and no setting freezes the FPN's), so gradient accumulation refuses it,
    // naming the model and the reason, before any update. On c0ee09d4a1 each part trained the cascade objective with its
    // own one-image BatchNorm statistics and the step went ahead.
    [Fact]
    public void U2Seg_AccumulationRefusesThePanopticObjectiveBeforeUpdating()
    {
        using var model = Mask2FormerFamilyReferenceTests.TinyPanopticU2Seg();
        Assert.NotNull(model.Network?.InstanceHead);
        var y = Mask2FormerFamilyReferenceTests.PanopticTarget();
        var engine = AiDotNetEngine.Current;
        var x = engine.TensorConcatenate(new[] { Mask2FormerFamilyReferenceTests.FloatImage(3),
            Mask2FormerFamilyReferenceTests.FloatImage(4) }, 0);
        var before = model.GetParameters().ToArray();
        var prediction = model.Predict(Mask2FormerFamilyReferenceTests.FloatImage(3)).ToArray();

        var error = Assert.Throws<NotSupportedException>(
            () => model.TrainWithGradientAccumulation(x, engine.TensorConcatenate(new[] { y, y }, 0), batchSize: 1));

        Assert.Contains("U2Seg", error.Message);
        Assert.Contains("BatchNorm", error.Message);
        Assert.Equal(before, model.GetParameters().ToArray());
        Assert.Equal(prediction, model.Predict(Mask2FormerFamilyReferenceTests.FloatImage(3)).ToArray());
    }

    private sealed class SemanticPairProbe : U2Seg<double>
    {
        public SemanticPairProbe() : base(Arch(), options: new U2SegOptions
        {
            NumClasses = Classes, Seed = 13, NumInstanceClasses = 0,
            ArchitectureOverride = new U2SegConfiguration
            {
                Backbone = TinyResNet(), FpnDim = 16, SemanticDim = 8, Groups = 4,
                SemanticClasses = Classes, InstanceClasses = 0,
            }
        }) { }

        public (Tensor<double> Input, Tensor<double>? Target) Prepare(Tensor<double> input, Tensor<double> target)
            => PrepareTrainingPair(input, target, 0);
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void U2Seg_SemanticOnlyTrainingDropsJustTheInstancePlanes(bool batched)
    {
        using var model = new SemanticPairProbe();
        var engine = AiDotNetEngine.Current;
        var semantic = Target();
        var x = Image(3);
        var y = engine.TensorConcatenate(new[] { semantic, new Tensor<double>(new[] { 1, 2, Size, Size }) }, 1);
        if (!batched)
        {
            x = engine.Reshape(x, new[] { 3, Size, Size });
            semantic = engine.Reshape(semantic, new[] { Classes, Size, Size });
            y = engine.Reshape(y, new[] { Classes + 2, Size, Size });
        }
        // Scoring projects only the class axis and preserves the caller's rank.
        var projected = ((IPredictionTargetProjection<double>)model).PredictionTarget(y);
        Assert.Equal(semantic.Shape.ToArray(), projected.Shape.ToArray());
        Assert.Equal(semantic.ToArray(), projected.ToArray());

        // Training batches a single image together with its target before the projection.
        foreach (var target in new[] { y, semantic })
        {
            var pair = model.Prepare(x, target);
            Assert.Equal(new[] { 1, 3, Size, Size }, pair.Input.Shape.ToArray());
            Assert.Equal(x.ToArray(), pair.Input.ToArray());
            Assert.NotNull(pair.Target);
            Assert.Equal(new[] { 1, Classes, Size, Size }, pair.Target.Shape.ToArray());
            Assert.Equal(semantic.ToArray(), pair.Target.ToArray());
        }
    }

    [Theory]
    [InlineData("MaskDINO")]
    [InlineData("MixedQueryTransformer")]
    [InlineData("UNINEXT")]
    public void NativeDecoder_ChecksComponentStateBeforeRestoring(string name)
    {
        using var saved = ClipModel(name, null, false);
        using var restored = ClipModel(name, null, false);
        saved.Train(Image(3), Target());
        var image = Image(1);
        var expected = saved.Predict(image).ToArray();
        Assert.NotEqual(expected, restored.Predict(image).ToArray());
        RestoreAfterComponentChecks(restored, saved.Serialize());
        Assert.Equal(expected, restored.Predict(image).ToArray());
    }

    // Run the same rejection and recovery checks for the deformable decoders and the U2Seg cascade.
    internal static void RestoreAfterComponentChecks<T>(NeuralNetworkBase<T> restored, byte[] checkpoint)
    {
        var before = restored.GetParameters().ToArray();
        var first = restored.Layers[0];
        using var stream = new MemoryStream(checkpoint, writable: false);
        int end = checked((int)AiDotNet.Models.ModelStateEnvelope.ReadOwned(
            new AiDotNet.Models.ModelStateRegistry<T>(), stream, restoreAfterParameters: false));
        Assert.True(BitConverter.ToInt32(checkpoint, end - 8) > 0);

        // A missing trailer models a pre-component checkpoint. Retaining the trailer with zero
        // values must also fail when this native graph actually owns decoder/cascade parameters.
        foreach (int offset in new[] { end - 4, end - 8 })
        {
            var invalid = (byte[])checkpoint.Clone();
            Array.Clear(invalid, offset, sizeof(int));
            var error = Assert.Throws<InvalidDataException>(() => restored.Deserialize(invalid));
            Assert.Contains("registered-component", error.Message);
            Assert.Same(first, restored.Layers[0]);
            Assert.Equal(before, restored.GetParameters().ToArray());
        }

        restored.Deserialize(checkpoint);
        Assert.Same(first, restored.Layers[0]);
    }

    /// <summary>A Mask DINO with a declared marker of its own, and a rejection after its layers on request.</summary>
    private sealed class CheckpointProbe : MaskDINO<double>
    {
        public CheckpointProbe() : base(Arch(), options: new MaskDINOOptions
        {
            NumClasses = Classes, ArchitectureOverride = TinyMaskDino(TinyResNet(), 4, 0, false), Seed = 7,
        })
        {
            DeclaredState.DeclareString("checkpoint-probe-marker", () => Marker, value => Marker = value);
        }

        public string? Marker { get; set; }

        /// <summary>Rejects the next load once its layers are written (in the network-specific data).</summary>
        public bool RejectAfterLayers { get; set; }

        protected override void DeserializeNetworkSpecificData(BinaryReader reader)
        {
            base.DeserializeNetworkSpecificData(reader);
            if (!RejectAfterLayers) return;
            RejectAfterLayers = false;
            throw new InvalidDataException("The probe rejects the checkpoint after its layers.");
        }
    }

    // A rejected checkpoint leaves the whole model as it was: its parameters, its declared state and its predictions are
    // those from before the load, whether the load fails before the layers are written (a registered-component count
    // that does not fit, found by the inspect pass), in the layer loop (the last trained layer's saved shape is changed,
    // so earlier layers are written before it fails), or after it (in the network-specific data). On c0ee09d4a1 the
    // "before" case already held; "in" kept the checkpoint's declared state (installed before the layer loop) and
    // "after" kept every loaded layer and the declared state, because nothing after the layer loop was rolled back.
    [Theory]
    [InlineData("before")]
    [InlineData("in")]
    [InlineData("after")]
    public void RejectedCheckpoint_LeavesTheModelAsItWas(string where)
    {
        using var saved = new CheckpointProbe { Marker = "trained" };
        saved.Train(Image(3), Target());
        var checkpoint = saved.Serialize();
        using var restored = new CheckpointProbe();
        var corrupt = (byte[])checkpoint.Clone();

        // The payload ends with the declared-state block and its trailer (length, magic); the registered-component
        // block (values, count, magic) ends where the declared state begins.
        int blockLength = BitConverter.ToInt32(corrupt, corrupt.Length - 2 * sizeof(int));
        int innerEnd = corrupt.Length - 2 * sizeof(int) - blockLength;
        int countAt = innerEnd - 2 * sizeof(int);
        int components = BitConverter.ToInt32(corrupt, countAt);
        Assert.True(components > 0, "The checkpoint holds no registered-component values.");
        switch (where)
        {
            case "before":
                BitConverter.GetBytes(components + 1).CopyTo(corrupt, countAt);
                break;
            case "in":
                int last = Enumerable.Range(0, restored.Layers.Count).Last(i => restored.Layers[i].ParameterCount > 0);
                var type = restored.Layers[last].GetType();
                string identity = AiDotNet.Helpers.DeserializationHelper.GetLayerTypeIdentity(type.IsGenericType ? type.GetGenericTypeDefinition() : type);
                byte[] encoded;
                using (var buffer = new MemoryStream())
                {
                    using (var writer = new BinaryWriter(buffer, System.Text.Encoding.UTF8, leaveOpen: true)) writer.Write(identity);
                    encoded = buffer.ToArray();
                }

                int valuesStart = countAt - components * sizeof(double);
                int at = -1;
                for (int i = valuesStart - encoded.Length; i >= 0 && at < 0; i--)
                    if (corrupt.AsSpan(i, encoded.Length).SequenceEqual(encoded)) at = i;
                Assert.True(at > 0, "The checkpoint does not hold the layer's record.");
                int shapeAt = at + encoded.Length, rank = BitConverter.ToInt32(corrupt, shapeAt);
                Assert.True(rank > 0);
                for (int d = 0; d < rank; d++)
                {
                    int offset = shapeAt + sizeof(int) * (d + 1);
                    BitConverter.GetBytes(BitConverter.ToInt32(corrupt, offset) * 2 + 1).CopyTo(corrupt, offset);
                }
                break;
            case "after":
                restored.RejectAfterLayers = true;
                break;
            default:
                throw new ArgumentOutOfRangeException(nameof(where));
        }

        var image = Image(1);
        var prediction = restored.Predict(image).ToArray();
        var parameters = restored.GetParameters().ToArray();
        var state = restored.Serialize();
        Assert.NotEqual(parameters, saved.GetParameters().ToArray());

        Assert.ThrowsAny<Exception>(() => restored.Deserialize(corrupt));

        Assert.Null(restored.Marker);
        Assert.Equal(parameters, restored.GetParameters().ToArray());
        Assert.Equal(prediction, restored.Predict(image).ToArray());
        Assert.Equal(state, restored.Serialize());

        // The model still loads the intact checkpoint.
        restored.Deserialize(checkpoint);
        Assert.Equal("trained", restored.Marker);
        Assert.Equal(saved.GetParameters().ToArray(), restored.GetParameters().ToArray());
    }

    private static SegmentationModelBase<double> ClipModel(string name, double? userNorm, bool suppliedLayers)
    {
        var layers = suppliedLayers
            ? new List<ILayer<double>> { new ConvolutionalLayer<double>(Classes, 3, 1, 1, (IActivationFunction<double>)new IdentityActivation<double>()) }
            : null;
        switch (name)
        {
            case "MaskDINO":
                var maskDino = new MaskDINOOptions { NumClasses = Classes, ArchitectureOverride = TinyMaskDino(TinyResNet(), 4, 0, false), Seed = 7 };
                if (userNorm is { } a) maskDino.MaxGradNorm = a;
                return new MaskDINO<double>(Arch(layers: layers), options: maskDino);
            case "MixedQueryTransformer":
                var mq = new MixedQueryTransformerOptions
                { NumClasses = Classes, ArchitectureOverride = TinyMaskDino(TinyResNet(), 4, 2, false) with { TextDim = 12 }, Seed = 7 };
                if (userNorm is { } b) mq.MaxGradNorm = b;
                return new MixedQueryTransformer<double>(Arch(layers: layers), options: mq);
            case "UNINEXT":
                var uninext = new UNINEXTOptions { NumClasses = Classes, ArchitectureOverride = TinyUninext(), Seed = 7 };
                if (userNorm is { } c) uninext.MaxGradNorm = c;
                return new UNINEXT<double>(Arch(layers: layers), options: uninext);
            default:
                throw new ArgumentOutOfRangeException(nameof(name));
        }
    }

    /// <summary>
    /// One clip norm per step: the network and the detectron2 solver (or, on supplied layers, the default optimizer)
    /// both clip at <c>MaxGradNorm</c>, which defaults to the official full-model CLIP_VALUE (Mask DINO 0.01, UNINEXT 0.1;
    /// MQ-Former has no official code and takes Mask DINO's), and a user's value (0 turns clipping off) reaches both.
    /// </summary>
    [Theory]
    [InlineData("MaskDINO", null, 0.01, false)]
    [InlineData("MaskDINO", 0.5, 0.5, true)]
    [InlineData("MixedQueryTransformer", null, 0.01, false)]
    [InlineData("MixedQueryTransformer", 0.5, 0.5, false)]
    [InlineData("MixedQueryTransformer", 0.5, 0.5, true)]
    [InlineData("MixedQueryTransformer", 0.0, 0.0, false)]
    [InlineData("UNINEXT", null, 0.1, false)]
    [InlineData("UNINEXT", 0.25, 0.25, true)]
    public void GradientClip_IsOneNormOnTheNetworkAndTheSolver(string name, double? userNorm, double expected, bool suppliedLayers)
    {
        using var model = ClipModel(name, userNorm, suppliedLayers);
        var optimizer = model.TrainingOptimizer as AiDotNet.Optimizers.GradientBasedOptimizerBase<double, Tensor<double>, Tensor<double>>
            ?? throw new InvalidOperationException("The model built no gradient-based optimizer.");
        Assert.Equal(expected, model.MaxGradNormValue, 12);
        Assert.Equal(expected, optimizer.TapeStepGradientClipNorm, 12);
        Assert.Equal(expected, NeuralNetworkBase<double>.EffectiveGlobalGradNormClip(optimizer, model.MaxGradNormValue), 12);
    }

    /// <summary>
    /// ODISE's paper states no gradient clipping and its official code is not readable here (non-commercial licence),
    /// so the library's 1.0 stays; the network and the default optimizer both clip at <c>MaxGradNorm</c>, so a user's
    /// value (0 turns clipping off) reaches both, for the panoptic model and the shared semantic network.
    /// </summary>
    [Theory]
    [InlineData(null, 1.0)]
    [InlineData(0.25, 0.25)]
    [InlineData(0.0, 0.0)]
    public void ODISE_GradientClip_IsOneNormOnTheNetworkAndTheOptimizer(double? userNorm, double expected)
    {
        var panoptic = ODISEAndOMGLLaVAArchitectureTests.TinyPanopticODISE(3);
        var semantic = ODISEAndOMGLLaVAArchitectureTests.TinyODISE(3);
        if (userNorm is { } norm)
        {
            panoptic.MaxGradNorm = norm;
            semantic.MaxGradNorm = norm;
        }

        var architecture = new NeuralNetworkArchitecture<double>(InputType.ThreeDimensional, NeuralNetworkTaskType.MultiClassClassification,
            inputHeight: 32, inputWidth: 32, inputDepth: 3, outputSize: 3);
        using var odise = new ODISE<double>(architecture, new AiDotNet.Tests.Helpers.DeterministicTextEncoder<double>(16),
            new AiDotNet.Tests.Helpers.DeterministicVisualEncoder<double>(16), options: panoptic);
        using var segmentation = new ODISESegmentation<double>(architecture, options: semantic);
        foreach (SegmentationModelBase<double> model in new SegmentationModelBase<double>[] { odise, segmentation })
        {
            var optimizer = model.TrainingOptimizer as AiDotNet.Optimizers.GradientBasedOptimizerBase<double, Tensor<double>, Tensor<double>>
                ?? throw new InvalidOperationException("The model built no gradient-based optimizer.");
            Assert.Equal(expected, model.MaxGradNormValue, 12);
            Assert.Equal(expected, optimizer.TapeStepGradientClipNorm, 12);
            Assert.Equal(expected, NeuralNetworkBase<double>.EffectiveGlobalGradNormClip(optimizer, model.MaxGradNormValue), 12);
        }
    }

    [Fact]
    public void ODISE_MemorizesBothRegionsOfOneTrainingImage()
    {
        const int size = 32, pixels = size * size;
        var architecture = new NeuralNetworkArchitecture<double>(InputType.ThreeDimensional, NeuralNetworkTaskType.MultiClassClassification,
            inputHeight: size, inputWidth: size, inputDepth: 3, outputSize: 2);
        using var model = new ODISESegmentation<double>(architecture, options: ODISEAndOMGLLaVAArchitectureTests.TinyODISE(2));
        var image = new Tensor<double>(Enumerable.Range(0, 3 * pixels).Select(i => 0.5 + 0.5 * Math.Sin(0.29 * i + 0.1)).ToArray(),
            new[] { 1, 3, size, size });
        var target = new Tensor<double>(new[] { 1, size, size });
        for (int i = pixels / 2; i < pixels; i++) target[i] = 1.0;

        // Exercise the same set-prediction objective as the full model. A uniform classifier cannot
        // pass by learning only the majority class or reducing the training loss without fitting the mask.
        double initialLoss = model.SetPredictionLoss(image, target).ToArray()[0];
        for (int step = 0; step < 12; step++) model.Train(image, target);
        Assert.True(model.SetPredictionLoss(image, target).ToArray()[0] < initialLoss);

        var scores = model.Predict(image).ToArray();
        Assert.Equal(2 * pixels, scores.Length);
        int top = 0, bottom = 0;
        for (int i = 0; i < pixels; i++)
        {
            if (i < pixels / 2 && scores[i] > scores[i + pixels]) top++;
            if (i >= pixels / 2 && scores[i + pixels] > scores[i]) bottom++;
        }
        Assert.True(top >= 0.95 * (pixels / 2), $"Only {top} correct pixels in the top half.");
        Assert.True(bottom >= 0.95 * (pixels / 2), $"Only {bottom} correct pixels in the bottom half.");
    }


    [Fact]
    public void UniVS_PromptMemory_RejectsInvalidUpdatesAndCanShrink()
    {
        var first = new Tensor<double>(new[] { 1, 2 });
        var second = new Tensor<double>(new[] { 1, 2 });
        var latest = new Tensor<double>(new[] { 1, 2 });
        var pool = new List<Tensor<double>> { first, second };
        Assert.Throws<ArgumentNullException>(() => UniVS<double>.AppendToMemory(pool, null!, 1));
        var error = Assert.Throws<ArgumentOutOfRangeException>(() => UniVS<double>.AppendToMemory(pool, latest, 0));
        Assert.Equal(0, error.ActualValue);
        Assert.Equal(2, pool.Count);
        Assert.Same(first, pool[0]);
        Assert.Same(second, pool[1]);

        UniVS<double>.AppendToMemory(pool, latest, 1);
        Assert.Same(latest, Assert.Single(pool));
    }
}

public class SegmentationHeadOptionsTests
{
    [Theory]
    [InlineData(null, 0.1)]
    [InlineData(0.25, 0.25)]
    [InlineData(0.0, 0.0)]
    public void UninextCopyPreservesGradientClipping(double? norm, double expected)
    {
        var original = new UNINEXTOptions();
        if (norm is { } value) original.MaxGradNorm = value;

        var copy = new UNINEXTOptions(original);
        Assert.Equal(expected, copy.MaxGradNorm);
    }

    [Theory]
    [InlineData(double.NaN)]
    [InlineData(double.NegativeInfinity)]
    [InlineData(double.PositiveInfinity)]
    public void GradientClipRejectsNonFiniteValues(double value)
    {
        Assert.Throws<ArgumentOutOfRangeException>(() => new ODISESegmentationOptions { MaxGradNorm = value }.Validate());
        Assert.Throws<ArgumentOutOfRangeException>(() => new UniVSOptions { MaxGradNorm = value }.Validate());
    }

    [Fact]
    public void NegativeFiniteGradientClipIsValid()
    {
        new ODISESegmentationOptions { MaxGradNorm = -1 }.Validate();
        new UniVSOptions { MaxGradNorm = -1 }.Validate();
    }

    [Fact]
    public void U2SegInstanceCountPreservesSemanticOnlyChoice()
    {
        var options = new U2SegOptions();
        Assert.Equal(800, options.NumInstanceClasses);
        options.NumInstanceClasses = 0;
        var copy = new U2SegOptions(options);
        copy.Validate();
        Assert.Equal(0, copy.NumInstanceClasses);
        options.NumInstanceClasses = -1;
        Assert.Throws<ArgumentOutOfRangeException>(options.Validate);
    }
}
