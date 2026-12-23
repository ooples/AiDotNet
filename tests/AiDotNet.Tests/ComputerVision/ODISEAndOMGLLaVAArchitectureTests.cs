using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.ActivationFunctions;
using AiDotNet.ComputerVision.Segmentation.Common;
using AiDotNet.ComputerVision.Segmentation.Diffusion;
using AiDotNet.ComputerVision.Segmentation.Panoptic;
using AiDotNet.ComputerVision.Segmentation.Referring;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.Helpers;
using Xunit;

namespace AiDotNet.Tests.ComputerVision;

/// <summary>
/// ODISE (Xu et al., CVPR 2023; NVlabs/ODISE <c>odise_with_label.py</c>) and OMG-LLaVA (Zhang et al., NeurIPS 2024;
/// lxtGH/OMG-Seg <c>omg_llava_7b_finetune_8gpus.py</c>) as their papers' networks (#3064 stage 7). Paper-size counts are
/// computed analytically from the construction and checked against the published/released counts; each formula is
/// proven against a built test-width model.
/// </summary>
public class ODISEAndOMGLLaVAArchitectureTests
{
    private static NeuralNetworkArchitecture<double> Architecture(int size, int outputs) => new(
        inputType: InputType.ThreeDimensional, taskType: NeuralNetworkTaskType.MultiClassClassification,
        inputHeight: size, inputWidth: size, inputDepth: 3, outputSize: outputs);

    /// <summary>ODISE at test width: every stage and tap of the paper's network, 32 wide.</summary>
    internal static ODISESegmentationOptions TinyODISE(int classes = 3) => new()
    {
        NumClasses = classes, Seed = 7, DropRate = 0,
        ImageSize = 64, VaeBaseChannels = 32, VaeChannelMultipliers = new[] { 1, 1, 1, 1 },
        UNetBaseChannels = 32, UNetChannelMultipliers = new[] { 1, 1, 1, 1 }, UNetAttentionHeads = 4, ContextDimension = 32,
        ClipImageSize = 28, ClipPatchSize = 14, ClipHiddenDimension = 32, ClipLayers = 1, ClipHeads = 4, ClipIntermediateDimension = 64,
        ClipEmbeddingDimension = 32, ProjectionDimension = 128, HiddenDimension = 32, NumQueries = 4, DecoderLayers = 2,
        DecoderFeedForwardDimension = 64, PixelDecoderLayers = 1, PixelDecoderFeedForwardDimension = 64,
    };

    /// <summary>Panoptic ODISE on the same test-width network (its text width is the text encoder's).</summary>
    internal static ODISEOptions TinyPanopticODISE(int classes = 3) => new()
    {
        NumClasses = classes, Seed = 7, DropRate = 0,
        ArchitectureOverride = ODISESegmentation<double>.Configuration(TinyODISE(classes), classes),
    };

    /// <summary>OMG-LLaVA at test width: OMG-Seg on a 32-wide ConvNeXt, a 1-layer InternLM2-shaped LLM with LoRA.</summary>
    internal static OMGLLaVAOptions TinyOMGLLaVA(int classes = 2) => new()
    {
        NumClasses = classes, Seed = 5, DropRate = 0,
        ImageSize = 128, SegBackboneWidth = 32, SegBackboneDepths = new[] { 1, 1, 1, 1 }, SegHiddenDimension = 32, SegQueries = 4,
        SegDecoderLayers = 2, SegFeedForwardDimension = 64, SegPixelDecoderLayers = 1, SegPixelDecoderFeedForwardDimension = 64,
        PerceptionClasses = 5,
        LlmVocabSize = 300, LlmHidden = 32, LlmLayers = 1, LlmHeads = 4, LlmKeyValueHeads = 2, LlmIntermediate = 64,
        LoraRank = 4, LoraAlpha = 8, LoraDropout = 0,
    };

    private static Tensor<double> Pattern(params int[] shape)
    {
        int count = shape.Aggregate(1, (a, b) => a * b);
        var values = new double[count];
        for (int i = 0; i < count; i++) values[i] = 0.5 + 0.5 * Math.Sin(0.29 * i + 0.1);
        return new Tensor<double>(values, shape);
    }

    private static Tensor<double> HalfTarget(int classes, int size)
    {
        var target = new Tensor<double>(new[] { 1, classes, size, size });
        for (int i = 0; i < target.Length; i++)
        {
            int k = i / (size * size), y = (i / size) % size;
            target[i] = (y < size / 2) == (k % 2 == 0) ? 1 : 0;
        }
        return target;
    }

    [Fact]
    public void ODISE_PaperConfiguration_MatchesTheReference()
    {
        var c = ODISESegmentation<double>.Configuration(new ODISESegmentationOptions(), 133);
        // Frozen Stable Diffusion v1 (diffusers from_config of the SD v1 U-Net and VAE).
        Assert.Equal(859_520_964L, ODISENetwork<double>.FullUNetParameterCount(c));
        Assert.Equal(83_653_863L, ODISENetwork<double>.FullVaeParameterCount(c));
        // open_clip ViT-L-14-336 visual tower with its projection.
        Assert.Equal(304_293_888L, ODISENetwork<double>.ClipParameterCount(c));
        // The tapped features: VAE encoder 5 and 7, U-Net output blocks 2, 5, 8, 11, VAE decoder 2 and 5.
        Assert.Equal(new[] { (512, 4), (512, 8), (2560, 32), (1920, 32), (960, 16), (640, 8), (512, 8), (512, 4) }, c.Taps().ToArray());
        // The trainable modules, counted from the reference's modules.
        Assert.Equal(5_873_664L, ODISENetwork<double>.ProjectionParameterCount(c));
        Assert.Equal(1_695_744L, ODISENetwork<double>.CaptionerParameterCount(c));
        Assert.Equal(5_577_152L, c.Decoder.PixelDecoderParameterCount());
        Assert.Equal(14_458_624L, c.Decoder.DecoderSpec.ParameterCount());
        Assert.Equal(264_193L + 197_632L, ODISENetwork<double>.HeadParameterCount(c));
        long trainable = ODISENetwork<double>.TrainableParameterCount(c);
        Assert.Equal(28_067_009L, trainable);
        Assert.Equal(28.1, Math.Round(trainable / 1e6, 1));   // published: 28.1M trainable parameters
    }

    [Fact]
    public void ODISE_TinyConfiguration_ParameterCountFollowsTheFormula()
    {
        using var model = new ODISESegmentation<double>(Architecture(32, 3), options: TinyODISE());
        var c = ODISESegmentation<double>.Configuration(TinyODISE(), 3);
        Assert.Equal(ODISENetwork<double>.ParameterCount(c), (long)model.GetParameterCount());
    }

    [Fact]
    public void ODISE_WithATextEncoder_ClassifiesAgainstTheEncodedClassNames()
    {
        var options = TinyODISE();
        options.ClassNames = new[] { "sky", "road", "car" };
        var encoder = new DeterministicTextEncoder<double>(24);
        using var model = new ODISESegmentation<double>(Architecture(32, 3), encoder, null, null, options);
        // The category head reads the encoder's (normalized) embeddings of the names.
        var expected = AiDotNet.ComputerVision.Segmentation.Common.TextEmbeddingClassifier.EncodeNormalized(encoder, options.ClassNames);
        Assert.Equal(expected.ToArray(), model.Heads!.ClassEmbeddings.ToArray());
        Assert.Equal(ODISENetwork<double>.ParameterCount(ODISESegmentation<double>.Configuration(options, 3, 24)),
            (long)model.GetParameterCount());
        var output = model.Predict(Pattern(1, 3, 32, 32));
        Assert.Equal(new[] { 1, 3, 32, 32 }, output.Shape.ToArray());
        Assert.All(output.ToArray(), v => Assert.False(double.IsNaN(v) || double.IsInfinity(v)));
    }

    [Fact]
    public void ODISE_Predict_ReturnsClassScoresAtTheInputResolution()
    {
        using var model = new ODISESegmentation<double>(Architecture(48, 3), options: TinyODISE());
        var output = model.Predict(Pattern(1, 3, 48, 48));
        Assert.Equal(new[] { 1, 3, 48, 48 }, output.Shape.ToArray());
        Assert.All(output.ToArray(), v => Assert.False(double.IsNaN(v) || double.IsInfinity(v)));
    }

    [Fact]
    public void ODISE_Train_UpdatesTheTrainableModules_AndLeavesTheDiffusionModelAlone()
    {
        using var model = new ODISESegmentation<double>(Architecture(32, 3), options: TinyODISE());
        var image = Pattern(1, 3, 32, 32);
        var target = new Tensor<double>(new[] { 1, 32, 32 });
        for (int i = 0; i < target.Length; i++) target[i] = (i / 32) < 16 ? 0 : 2;
        var before = model.Predict(image).ToArray();
        var unet = model.Network!.UNetIn.GetParameters().ToArray();
        var clip = model.Network.ClipProjection.GetParameters().ToArray();
        var projection = model.Network.Projections[0].Conv1.GetParameters().ToArray();
        model.Train(image, target);
        var after = model.Predict(image).ToArray();
        Assert.All(after, v => Assert.False(double.IsNaN(v) || double.IsInfinity(v)));
        Assert.NotEqual(before, after);
        Assert.NotEqual(projection, model.Network.Projections[0].Conv1.GetParameters().ToArray());
        Assert.Equal(unet, model.Network.UNetIn.GetParameters().ToArray());
        Assert.Equal(clip, model.Network.ClipProjection.GetParameters().ToArray());
    }

    [Fact]
    public void ODISE_Clone_KeepsTheSetPredictionTrainingObjective()
    {
        using var model = new ODISESegmentation<double>(Architecture(32, 3), options: TinyODISE());
        using var clone = Assert.IsType<ODISESegmentation<double>>(model.Clone());
        Assert.True(model.UsesSetPredictionLoss);
        Assert.True(clone.UsesSetPredictionLoss);

        // The same objective from the same weights takes the same step.
        var image = Pattern(1, 3, 32, 32);
        var target = new Tensor<double>(new[] { 1, 32, 32 });
        for (int i = 0; i < target.Length; i++) target[i] = (i / 32) < 16 ? 0 : 2;
        Assert.Equal(model.SetPredictionLoss(image, target).ToArray(), clone.SetPredictionLoss(image, target).ToArray());
        model.Train(image, target);
        clone.Train(image, target);
        Assert.Equal(model.Predict(image).ToArray(), clone.Predict(image).ToArray());
    }

    [Fact]
    public void ODISEPanoptic_DefaultOptions_BuildTheSharedPaperNetwork()
    {
        // The panoptic model's default options are the paper's network, the one ODISESegmentation builds.
        var c = ODISE<double>.NetworkConfiguration(new ODISEOptions(), Architecture(512, 133), new DeterministicTextEncoder<double>(768));
        var reference = ODISESegmentation<double>.Configuration(new ODISESegmentationOptions(), 133, 768);
        Assert.Equal(ODISENetwork<double>.ParameterCount(reference), ODISENetwork<double>.ParameterCount(c));
        Assert.Equal(ODISENetwork<double>.FrozenParameterCount(reference), ODISENetwork<double>.FrozenParameterCount(c));
        Assert.Equal(28_067_009L, ODISENetwork<double>.TrainableParameterCount(c));   // published: 28.1M trainable
        Assert.Equal(reference.Decoder.DecoderSpec, c.Decoder.DecoderSpec);
        Assert.Equal(0.07, c.Temperature);
    }

    [Fact]
    public void ODISEPanoptic_TinyNetwork_PredictsAndSegmentsPanoptically()
    {
        var encoder = new DeterministicTextEncoder<double>(16);
        var options = TinyPanopticODISE(3);
        using var model = new ODISE<double>(Architecture(32, 3), encoder, new DeterministicVisualEncoder<double>(16), options: options);
        Assert.Equal(ODISENetwork<double>.ParameterCount(ODISE<double>.NetworkConfiguration(options, Architecture(32, 3), encoder)),
            (long)model.GetParameterCount());

        var probabilities = model.Predict(Pattern(1, 3, 32, 32));
        Assert.Equal(new[] { 1, 3, 32, 32 }, probabilities.Shape.ToArray());
        Assert.All(probabilities.ToArray(), v => Assert.False(double.IsNaN(v) || double.IsInfinity(v)));

        var closedSet = model.SegmentPanoptic(Pattern(3, 32, 32));
        Assert.Equal(new[] { 32, 32 }, closedSet.SemanticMap.Shape.ToArray());
        Assert.Equal(new[] { 32, 32 }, closedSet.PanopticMap.Shape.ToArray());
        Assert.All(closedSet.SemanticMap.ToArray(), v => Assert.InRange(v, -1, 2));

        // Open vocabulary: four categories the model was not built with.
        var open = model.SegmentPanoptic(Pattern(1, 3, 32, 32), new[] { "sky" }, new[] { "car", "person", "dog" });
        Assert.Equal(new[] { 32, 32 }, open.SemanticMap.Shape.ToArray());
        Assert.All(open.SemanticMap.ToArray(), v => Assert.InRange(v, -1, 3));
    }

    [Fact]
    public void ODISEPanoptic_Train_MovesPredictions_AndLeavesTheDiffusionModelAlone()
    {
        using var model = new ODISE<double>(Architecture(32, 3), new DeterministicTextEncoder<double>(16),
            new DeterministicVisualEncoder<double>(16), options: TinyPanopticODISE(3));
        var network = model.Network ?? throw new InvalidOperationException("ODISE built no native network.");
        var image = Pattern(1, 3, 32, 32);
        var target = new Tensor<double>(new[] { 1, 32, 32 });
        for (int i = 0; i < target.Length; i++) target[i] = (i / 32) < 16 ? 0 : 2;
        var before = model.Predict(image).ToArray();
        var unet = network.UNetIn.GetParameters().ToArray();
        var projection = network.Projections[0].Conv1.GetParameters().ToArray();
        model.Train(image, target);
        var after = model.Predict(image).ToArray();
        Assert.All(after, v => Assert.False(double.IsNaN(v) || double.IsInfinity(v)));
        Assert.NotEqual(before, after);
        Assert.NotEqual(projection, network.Projections[0].Conv1.GetParameters().ToArray());
        Assert.Equal(unet, network.UNetIn.GetParameters().ToArray());
    }

    private static ConvolutionalLayer<double> Conv(int channels, int stride)
        => new(channels, 3, stride, 1, (IActivationFunction<double>)new IdentityActivation<double>());

    private static ODISE<double> CustomODISE(CustomLayerRole role, params ILayer<double>[] layers)
    {
        var options = TinyPanopticODISE(3);
        options.CustomLayerRole = role;
        return new ODISE<double>(
            new NeuralNetworkArchitecture<double>(inputType: InputType.ThreeDimensional,
                taskType: NeuralNetworkTaskType.MultiClassClassification, inputHeight: 32, inputWidth: 32, inputDepth: 3, outputSize: 3,
                layers: layers.ToList()),
            new DeterministicTextEncoder<double>(16), new DeterministicVisualEncoder<double>(16), options: options);
    }

    // One full-resolution map; a pyramid of three; the class scores themselves.
    private static ODISE<double> CustomODISE(string layers) => layers switch
    {
        "one map" => CustomODISE(CustomLayerRole.Backbone, Conv(6, 1)),
        "pyramid" => CustomODISE(CustomLayerRole.Backbone, Conv(4, 2), Conv(6, 2), Conv(8, 2)),
        "whole network" => CustomODISE(CustomLayerRole.WholeNetwork, Conv(6, 1), Conv(3, 1)),
        _ => throw new ArgumentOutOfRangeException(nameof(layers)),
    };

    [Theory]
    [InlineData(CustomLayerRole.Backbone)]
    [InlineData(CustomLayerRole.WholeNetwork)]
    public void ODISEPanoptic_SuppliedLayers_MayReadAnyChannelCount(CustomLayerRole role)
    {
        var options = TinyPanopticODISE(3);
        // Without an override the paper's configuration is read, which only the whole network can afford here.
        if (role == CustomLayerRole.WholeNetwork) options.ArchitectureOverride = null;
        options.CustomLayerRole = role;
        NeuralNetworkArchitecture<double> Gray(List<ILayer<double>>? layers) => new(inputType: InputType.ThreeDimensional,
            taskType: NeuralNetworkTaskType.MultiClassClassification, inputHeight: 32, inputWidth: 32, inputDepth: 1, outputSize: 3,
            layers: layers);
        using var model = new ODISE<double>(Gray(new List<ILayer<double>> { Conv(3, 1) }),
            new DeterministicTextEncoder<double>(16), new DeterministicVisualEncoder<double>(16, channels: 1), options: options);
        Assert.Equal(new[] { 1, 3, 32, 32 }, model.Predict(Pattern(1, 1, 32, 32)).Shape.ToArray());

        // The diffusion backbone still reads RGB only.
        Assert.Throws<ArgumentException>(() => new ODISE<double>(Gray(null),
            new DeterministicTextEncoder<double>(16), new DeterministicVisualEncoder<double>(16, channels: 1), options: options));
    }

    [Fact]
    public void ODISEOptions_RejectDropout()
    {
        new ODISEOptions().Validate();
        new ODISESegmentationOptions().Validate();
        Assert.Throws<ArgumentException>(() => new ODISEOptions { DropRate = 0.1 }.Validate());
        Assert.Throws<ArgumentException>(() => new ODISESegmentationOptions { DropRate = 0.1 }.Validate());
    }

    [Fact]
    public void ODISEOptions_CustomLayersReplaceTheBackboneByDefault()
    {
        Assert.Equal(CustomLayerRole.Backbone, new ODISEOptions().CustomLayerRole);
        Assert.Equal(CustomLayerRole.WholeNetwork,
            new ODISEOptions(new ODISEOptions { CustomLayerRole = CustomLayerRole.WholeNetwork }).CustomLayerRole);
    }

    [Fact]
    public void SuppliedLayersBackbone_GivesEachStrideTheCoarsestMapThatIsFineEnough()
    {
        // 32x32 passes through 16x16 (4 channels), 8x8 (6) and 4x4 (8): stride 4 needs 8x8, the others at most 4x4.
        var layers = new List<ILayer<double>> { Conv(4, 2), Conv(6, 2), Conv(8, 2) };
        var backbone = new SuppliedLayersBackbone<double>(layers, 3, new Tensor<double>(new[] { 1, 3, 32, 32 }));
        Assert.Equal(new[] { 6, 8, 8, 8 }, backbone.Channels);
        var maps = backbone.Forward(Pattern(2, 3, 32, 32));
        Assert.Equal(new[] { 8, 4, 2, 1 }, maps.Select(map => map.Shape[2]));
        Assert.Equal(new[] { 6, 8, 8, 8 }, maps.Select(map => map.Shape[1]));

        // A single map finer than every stride, and one coarser than most, each serve all four.
        foreach (var only in new[] { Conv(5, 1), Conv(5, 16) })
        {
            var single = new SuppliedLayersBackbone<double>(new List<ILayer<double>> { only }, 1, new Tensor<double>(new[] { 1, 3, 32, 32 }));
            Assert.Equal(new[] { 5, 5, 5, 5 }, single.Channels);
            Assert.Equal(new[] { 8, 4, 2, 1 }, single.Forward(Pattern(1, 3, 32, 32)).Select(map => map.Shape[2]));
        }
    }

    [Theory]
    [InlineData("one map")]
    [InlineData("pyramid")]
    public void ODISEPanoptic_CustomBackbone_KeepsTheQueryDecoderAndTrains(string layers)
    {
        using var model = CustomODISE(layers);
        Assert.Null(model.Network); // no diffusion model is built
        var heads = model.Heads ?? throw new InvalidOperationException("ODISE built no decoder on the supplied backbone.");
        var image = Pattern(1, 3, 32, 32);
        var target = new Tensor<double>(new[] { 1, 32, 32 });
        for (int i = 0; i < target.Length; i++) target[i] = (i / 32) < 16 ? 0 : 2;

        var scores = model.Predict(image);
        Assert.Equal(new[] { 1, 3, 32, 32 }, scores.Shape.ToArray());
        var open = model.SegmentPanoptic(image, new[] { "sky" }, new[] { "car", "person", "dog" });
        Assert.All(open.SemanticMap.ToArray(), v => Assert.InRange(v, -1, 3));

        var supplied = model.Layers[0].GetParameters().ToArray();
        var decoder = heads.PoolProjection.GetParameters().ToArray();
        model.Train(image, target);
        Assert.NotEqual(supplied, model.Layers[0].GetParameters().ToArray());
        Assert.NotEqual(decoder, heads.PoolProjection.GetParameters().ToArray());
        Assert.All(model.Predict(image).ToArray(), v => Assert.False(double.IsNaN(v) || double.IsInfinity(v)));
    }

    [Fact]
    public void ODISEPanoptic_CustomWholeNetwork_SegmentsFromItsClassScores()
    {
        using var model = CustomODISE("whole network");
        Assert.Null(model.Heads);
        Assert.Equal(2, model.Layers.Count);
        var image = Pattern(1, 3, 32, 32);
        var scores = model.Predict(image);
        Assert.Equal(new[] { 1, 3, 32, 32 }, scores.Shape.ToArray());

        var semantic = model.SegmentPanoptic(image).SemanticMap;
        for (int i = 0; i < 32 * 32; i++)
        {
            int best = 0;
            for (int c = 1; c < 3; c++)
                if (scores[0, c, i / 32, i % 32] > scores[0, best, i / 32, i % 32]) best = c;
            Assert.Equal(best, (int)semantic[i / 32, i % 32]);
        }

        Assert.Throws<NotSupportedException>(() => model.SegmentPanoptic(image, new[] { "sky" }, new[] { "car" }));

        var target = new Tensor<double>(new[] { 1, 32, 32 });
        for (int i = 0; i < target.Length; i++) target[i] = (i / 32) < 16 ? 0 : 2;
        var before = model.Layers[0].GetParameters().ToArray();
        model.Train(image, target);
        Assert.NotEqual(before, model.Layers[0].GetParameters().ToArray());
    }

    [Theory]
    [InlineData("one map")]
    [InlineData("pyramid")]
    [InlineData("whole network")]
    public void ODISEPanoptic_CustomLayers_SurviveSerializationAndClone(string layers)
    {
        using var model = CustomODISE(layers);
        var image = Pattern(1, 3, 32, 32);
        var prediction = model.Predict(image).ToArray();

        using var restored = CustomODISE(layers);
        Assert.NotSame(model.Layers[0], restored.Layers[0]);
        restored.Deserialize(model.Serialize());
        Assert.Equal(prediction, restored.Predict(image).ToArray());

        using var clone = Assert.IsType<ODISE<double>>(model.Clone());
        Assert.Equal(prediction, clone.Predict(image).ToArray());
        Assert.Equal(model.Heads is null, clone.Heads is null);

        // The clone has its own layers: training it leaves the original as it was.
        var target = new Tensor<double>(new[] { 1, 32, 32 });
        clone.Train(image, target);
        Assert.NotEqual(prediction, clone.Predict(image).ToArray());
        Assert.Equal(prediction, model.Predict(image).ToArray());
    }

    [Fact]
    public void ODISEPanoptic_CustomLayersThatDoNotFitTheirRole_AreRejectedAtConstruction()
    {
        var flat = Assert.Throws<ArgumentException>(() => CustomODISE(CustomLayerRole.Backbone,
            Conv(4, 2), new FlattenLayer<double>()));
        Assert.Contains("[B, C, H, W]", flat.Message, StringComparison.Ordinal);

        var pooled = Assert.Throws<ArgumentException>(() => new SuppliedLayersBackbone<double>(
            new List<ILayer<double>> { Conv(4, 64) }, 1, new Tensor<double>(new[] { 1, 3, 64, 64 })));
        Assert.Contains("no positions left", pooled.Message, StringComparison.Ordinal);

        var channels = Assert.Throws<ArgumentException>(() => CustomODISE(CustomLayerRole.WholeNetwork, Conv(4, 1)));
        Assert.Contains("[B, 3, H, W]", channels.Message, StringComparison.Ordinal);

        Assert.Throws<ArgumentException>(() => CustomODISE((CustomLayerRole)7, Conv(3, 1)));
    }

    [Fact]
    public void ODISEPanoptic_TestWidthNetwork_SurvivesSerializationAndClone()
    {
        // A non-paper configuration (the test-width override): the saved state, the unconditional context among it, is
        // sized for the network that was built, and a clone must rebuild that network rather than the paper's.
        var architecture = Architecture(32, 3);
        using var model = new ODISE<double>(architecture, new DeterministicTextEncoder<double>(16),
            new DeterministicVisualEncoder<double>(16), options: TinyPanopticODISE(3));
        var network = model.Network ?? throw new InvalidOperationException("ODISE built no native network.");
        var image = Pattern(1, 3, 32, 32);
        var context = network.UnconditionalContext.ToArray();
        var prediction = model.Predict(image).ToArray();

        using var restored = new ODISE<double>(architecture, new DeterministicTextEncoder<double>(16),
            new DeterministicVisualEncoder<double>(16), options: TinyPanopticODISE(3));
        restored.Deserialize(model.Serialize());
        var restoredNetwork = restored.Network ?? throw new InvalidOperationException("The restored ODISE has no native network.");
        Assert.Equal(context, restoredNetwork.UnconditionalContext.ToArray());
        Assert.Equal(prediction, restored.Predict(image).ToArray());

        using var clone = Assert.IsType<ODISE<double>>(model.Clone());
        var cloneNetwork = clone.Network ?? throw new InvalidOperationException("The cloned ODISE has no native network.");
        Assert.Equal(model.GetParameterCount(), clone.GetParameterCount());
        Assert.Equal(context, cloneNetwork.UnconditionalContext.ToArray());
        Assert.Equal(prediction, clone.Predict(image).ToArray());
    }

    [Fact]
    public void OMGLLaVA_PaperConfiguration_MatchesTheReference()
    {
        var c = OMGLLaVA<double>.Configuration(new OMGLLaVAOptions());
        Assert.Equal(89_155_584L, OMGLLaVANetwork<double>.ProjectorParameterCount(c));     // Naive_Proj
        Assert.Equal(2_360_320L, OMGLLaVANetwork<double>.TextToVisionParameterCount(c));    // projector_text2vision
        // InternLM2-chat-7B: 7,737,708,544 in the released weights (HF index total_size / 2), plus the four added tokens'
        // rows in the resized token table and output head.
        Assert.Equal(7_737_708_544L + 2L * 4 * 4096, OMGLLaVANetwork<double>.LlmParameterCount(c.Llm));
        Assert.Equal(7_737_708_544L, OMGLLaVANetwork<double>.LlmParameterCount(c.Llm with { VocabSize = 92544 }));
        // LoRA r 512 on wqkv (4096 -> 6144), wo, w1, w3 and w2 of 32 layers.
        Assert.Equal(32L * 512 * ((4096 + 6144) + (4096 + 4096) + 2 * (4096 + 14336) + (14336 + 4096)),
            OMGLLaVANetwork<double>.LoraParameterCount(c.Llm));
        Assert.Equal(1536 * 4, c.ShuffledWidth);
        Assert.Equal(16, c.Grid);
        Assert.Equal(92544, c.SegTokenId);
    }

    [Fact]
    public void OMGLLaVA_TinyConfiguration_ParameterCountFollowsTheFormula()
    {
        using var model = new OMGLLaVA<double>(Architecture(32, 2), new DeterministicTextEncoder<double>(), options: TinyOMGLLaVA());
        Assert.Equal(OMGLLaVANetwork<double>.ParameterCount(OMGLLaVA<double>.Configuration(TinyOMGLLaVA(), 16)), (long)model.GetParameterCount());
    }

    [Fact]
    public void OMGLLaVA_Options_RejectInvalidLoraAndRotarySettings_AndCopyTheTokenizerBytes()
    {
        void Rejects(Action<OMGLLaVAOptions> change)
        {
            var options = TinyOMGLLaVA();
            options.Validate();
            change(options);
            Assert.Throws<ArgumentException>(options.Validate);
        }

        Rejects(o => o.LoraAlpha = double.NaN);
        Rejects(o => o.LoraRank = -1);
        Rejects(o => o.LoraDropout = -0.1);
        Rejects(o => o.LoraDropout = 1);
        Rejects(o => o.LoraDropout = double.NaN);
        Rejects(o => o.LlmRopeTheta = 0);
        Rejects(o => o.LlmRopeTheta = double.PositiveInfinity);

        var original = TinyOMGLLaVA();
        original.TokenizerModel = new byte[] { 1, 2, 3 };
        var copy = new OMGLLaVAOptions(original);
        original.TokenizerModel[0] = 9;
        Assert.Equal(new byte[] { 1, 2, 3 }, copy.TokenizerModel);
    }

    [Fact]
    public void OMGLLaVA_Predict_ReturnsOneMaskPerClassName_AtTheInputResolution()
    {
        using var model = new OMGLLaVA<double>(Architecture(40, 2), new DeterministicTextEncoder<double>(), options: TinyOMGLLaVA());
        var output = model.Predict(Pattern(1, 3, 40, 40));
        Assert.Equal(new[] { 1, 2, 40, 40 }, output.Shape.ToArray());
        Assert.All(output.ToArray(), v => Assert.False(double.IsNaN(v) || double.IsInfinity(v)));

        var result = model.SegmentFromExpression(Pattern(3, 40, 40), "the red car");
        Assert.Equal(new[] { 1, 40, 40 }, result.Masks.Shape.ToArray());
    }

    [Fact]
    public void OMGLLaVA_Train_UpdatesTheProjectors_AndLeavesOMGSegAlone()
    {
        using var model = new OMGLLaVA<double>(Architecture(32, 2), new DeterministicTextEncoder<double>(), options: TinyOMGLLaVA());
        var image = Pattern(1, 3, 32, 32);
        var target = HalfTarget(2, 32);
        var before = model.Predict(image).ToArray();
        var seg = model.Network.SegLayers[0].GetParameters().ToArray();
        var projector = model.Network.TextToVision2.GetParameters().ToArray();
        model.Train(image, target);
        var after = model.Predict(image).ToArray();
        Assert.All(after, v => Assert.False(double.IsNaN(v) || double.IsInfinity(v)));
        Assert.NotEqual(before, after);
        Assert.NotEqual(projector, model.Network.TextToVision2.GetParameters().ToArray());
        Assert.Equal(seg, model.Network.SegLayers[0].GetParameters().ToArray());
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
        var panoptic = TinyPanopticODISE(3);
        var semantic = TinyODISE(3);
        if (userNorm is { } norm)
        {
            panoptic.MaxGradNorm = norm;
            semantic.MaxGradNorm = norm;
        }

        using var odise = new ODISE<double>(Architecture(32, 3), new DeterministicTextEncoder<double>(16),
            new DeterministicVisualEncoder<double>(16), options: panoptic);
        using var segmentation = new ODISESegmentation<double>(Architecture(32, 3), options: semantic);
        AssertOneClipNorm(odise, expected);
        AssertOneClipNorm(segmentation, expected);
    }

    // The network's own clip, the default optimizer's clip, and the bound a tape step applies (the smaller positive one).
    private static void AssertOneClipNorm(SegmentationModelBase<double> model, double expected)
    {
        var optimizer = model.TrainingOptimizer as AiDotNet.Optimizers.GradientBasedOptimizerBase<double, Tensor<double>, Tensor<double>>
            ?? throw new InvalidOperationException("The model built no gradient-based optimizer.");
        Assert.Equal(expected, model.MaxGradNormValue, 12);
        Assert.Equal(expected, optimizer.TapeStepGradientClipNorm, 12);
        Assert.Equal(expected, NeuralNetworkBase<double>.EffectiveGlobalGradNormClip(optimizer, model.MaxGradNormValue), 12);
    }
}
