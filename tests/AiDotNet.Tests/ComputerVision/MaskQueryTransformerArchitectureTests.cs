using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;
using AiDotNet.ActivationFunctions;
using AiDotNet.ComputerVision.Segmentation.Common;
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

    // UNINEXT's visual network at R50 (900 queries, 6 decoder layers, per-layer box heads), 80 classes.
    private const long UninextR50Visual = 48_248_748;

    // MQ-Former with its default Swin-B (window 12) and Mask DINO's segmentation encoder and decoder (with its denoising
    // label embedding, 133 x 256) plus 100 learnable queries, 133 classes (no CLIP text tower).
    private const long MqFormerSwinB = 112_685_841;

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

    // Mask DINO and MQ-Former train with denoising and look-forward-twice boxes; UNINEXT (per-layer box heads) without.
    private static MaskDinoNetworkConfiguration TinyMaskDino(MultiScaleBackboneConfiguration backbone, int selected, int learnable, bool perLayerBoxHeads)
        => new(TinyPixel(backbone, 1), DecoderLayers: 2, DecoderFeedForward: 32, DecoderHeads: 4, DecoderPoints: 2,
            SelectedQueries: selected, LearnableQueries: learnable, Classes: Classes, PerLayerBoxHeads: perLayerBoxHeads,
            DenoisingQueries: perLayerBoxHeads ? 0 : 4, LookForwardTwice: !perLayerBoxHeads, MaskBoxInitialization: !perLayerBoxHeads);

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
        Assert.Equal(0, uninext.DenoisingQueries);
        Assert.False(uninext.LookForwardTwice);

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
        var configuration = TinyMaskDino(TinySwin(), 4, 2, false);
        var model = new MixedQueryTransformer<double>(Arch(), options: new MixedQueryTransformerOptions
        {
            NumClasses = Classes, ArchitectureOverride = configuration, Seed = 7,
        });
        AssertCountShapeAndTraining(model, configuration.ParameterCount() + configuration.BatchNormStatistics());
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

    private static JsonElement LossFixture()
    {
        const string name = "maskdino_loss_reference.json";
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

    private static int[] Integers(JsonElement e) => e.EnumerateArray().Select(v => v.GetInt32()).ToArray();

    /// <summary>prepare_for_dn on the fixture's segments with the reference's recorded torch.rand / randint draws.</summary>
    private static MaskDinoDenoising? FixtureDenoising(JsonElement k)
    {
        var uniform = new Queue<double>(Values(k.GetProperty("u_label")).Concat(Values(k.GetProperty("u_box"))));
        var integer = new Queue<int>(Integers(k.GetProperty("new_labels")));
        var labels = k.GetProperty("gt_labels").EnumerateArray().Select(Integers).ToArray();
        var boxes = k.GetProperty("gt_boxes").EnumerateArray().Select(Values).ToArray();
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
}
