using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.ActivationFunctions;
using AiDotNet.ComputerVision.Segmentation.Common;
using AiDotNet.ComputerVision.Segmentation.Foundation;
using AiDotNet.ComputerVision.Segmentation.Panoptic;
using AiDotNet.ComputerVision.Segmentation.Video;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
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

    // Mask DINO R50 (maskdino_R50_bs16_50ep_3s_dowsample1_2048.yaml) with 80 classes: 52.1M, the paper's "52M".
    private const long MaskDinoR50Official = 52_111_124;

    // Mask DINO's denoising label embedding (num_classes x 256), used only by its denoising training, which is not built.
    private const long MaskDinoLabelEmbedding = 80 * 256;

    // UNINEXT's visual network at R50 (900 queries, 6 decoder layers, per-layer box heads), 80 classes.
    private const long UninextR50Visual = 48_248_748;

    // MQ-Former with its default Swin-B (window 12) and Mask DINO's segmentation encoder and decoder plus 100
    // learnable queries; its text-space class head (class_embed 256 x 512 into CLIP-B's text space, bias-free, and
    // logit_scale) replaces Mask DINO's 133-way linear head: 112,651,793 - (256 * 133 + 133) + (256 * 512 + 1). MQ-Former
    // releases no code, so the count is Mask DINO's reference count with that head (the frozen CLIP text tower excluded).
    private const long MqFormerSwinB = 112_748_685;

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
    private static MultiScaleBackboneConfiguration TinyResNet() => MultiScaleBackboneConfiguration.ResNet(new[] { 2, 2, 2, 2 }, bottleneck: false);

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

    private static MaskDinoNetworkConfiguration TinyMaskDino(MultiScaleBackboneConfiguration backbone, int selected, int learnable, bool perLayerBoxHeads)
        => new(TinyPixel(backbone, 1), DecoderLayers: 2, DecoderFeedForward: 32, DecoderHeads: 4, DecoderPoints: 2,
            SelectedQueries: selected, LearnableQueries: learnable, Classes: Classes, PerLayerBoxHeads: perLayerBoxHeads);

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
        Assert.Equal(MaskDinoR50Official, maskDino.ParameterCount() + MaskDinoLabelEmbedding);

        var uninext = UNINEXT<double>.CreateConfiguration(new UNINEXTOptions { NumClasses = 80 }, 800, 1333);
        Assert.Equal(UninextR50Visual, uninext.ParameterCount());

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

        var mq = MixedQueryTransformer<double>.CreateConfiguration(new MixedQueryTransformerOptions(), 1024, 1024);
        Assert.Equal(300, mq.SelectedQueries);
        Assert.Equal(100, mq.LearnableQueries);

        var uninext = UNINEXT<double>.CreateConfiguration(new UNINEXTOptions(), 800, 1333);
        Assert.Equal(900, uninext.SelectedQueries);
        Assert.Equal(6, uninext.DecoderLayers);
        Assert.True(uninext.PerLayerBoxHeads);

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
        var configuration = TinyMaskDino(TinyResNet(), 6, 0, true);
        var model = new UNINEXT<double>(Arch(), options: new UNINEXTOptions { NumClasses = Classes, ArchitectureOverride = configuration, Seed = 7 });
        AssertCountShapeAndTraining(model, configuration.ParameterCount() + configuration.BatchNormStatistics());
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
}
