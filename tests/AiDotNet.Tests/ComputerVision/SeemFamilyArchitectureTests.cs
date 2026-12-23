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
using AiDotNet.Optimizers;
using AiDotNet.Models.Options;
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
        Assert.All(weightsAfter, v => Assert.True(!double.IsNaN(v) && !double.IsInfinity(v), "A parameter is not finite after the training step."));
        Assert.Contains(weightsAfter.Select((v, i) => Math.Abs(v - weightsBefore[i])), d => d > 0);
        var after = predict(input).Contiguous().ToArray();
        Assert.All(after, v => Assert.True(!double.IsNaN(v) && !double.IsInfinity(v)));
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

    // ------------------------------------------------------------------ SEEM / BiomedParse against the official code

    // tools/reference-data/seem_reference.py runs the official modules (SEEM: UX-Decoder/Segment-Everything-Everywhere-
    // All-At-Once focal_dw.py, transformer_encoder_fpn.py, seem_v1.py; BiomedParse: microsoft/BiomedParse focal.py,
    // transformer_encoder_fpn.py, seem_demo.py) with detectron2 shimmed, on small configurations with every state-dict
    // tensor filled from the shared formula. The language encoder is not run: logit_scale, lang_proj (SEEM) and the
    // class-name embeddings (a table for BiomedParse) stand in for it, and text prompts enter as token embeddings.
    private const double ReferenceTolerance = 1e-8;

    private static readonly Lazy<SegmentationReferenceData> SeemReference = new(() => SegmentationReferenceData.Load("seem_reference.json"));

    private const int ReferenceHeight = 64, ReferenceWidth = 96, ReferenceClasses = 3, ReferenceTextDim = 16;

    private static SeemConfiguration ReferenceConfiguration(bool biomedParse)
        => SeemConfiguration.ForOptions(biomedParse ? FocalNetConfiguration.Large() : FocalNetConfiguration.SeemTiny(), ReferenceHeight,
            ReferenceWidth, 3, ReferenceClasses, new[] { 8, 16, 32, 64 }, new[] { 1, 1, 2, 1 }, biomedParse ? 4 : 3, 32, 6, 3, 2, 4, 64,
            biomedParse ? (int?)null : ReferenceTextDim) with { GroundingUsesObjectQueries = biomedParse };

    private static Tensor<double> FormulaTensor(string name, int[] shape) => new(SegmentationReferenceData.Weights(name, shape), shape);

    // 255 * sample_input([1, 3, 64, 96]): raw pixel values, which the network normalizes by the pixel mean and std.
    private static Tensor<double> ReferenceImage()
    {
        var shape = new[] { 1, 3, ReferenceHeight, ReferenceWidth };
        return new Tensor<double>(SegmentationReferenceData.Input(shape).Contiguous().ToArray().Select(v => 255.0 * v).ToArray(), shape);
    }

    private static Tensor<double> Slice(Tensor<double> x, int row)
        => AiDotNet.Tensors.Engines.AiDotNetEngine.Current.TensorSlice(x, new[] { row, 0 }, new[] { 1, x.Shape[1] });

    [Theory]
    [InlineData("seem")]
    [InlineData("biomedparse")]
    public void SeemFamily_MatchesOfficialImplementation(string name)
    {
        var data = SeemReference.Value;
        var expected = data.Case(name);
        bool biomedParse = name == "biomedparse";
        var configuration = ReferenceConfiguration(biomedParse);
        Assert.Equal(expected.GetProperty("focal_levels").GetInt32(), configuration.Backbone.FocalLevel);
        Assert.Equal(expected.GetProperty("backbone_parameters").GetInt64(), configuration.Backbone.ParameterCount());
        Assert.Equal(expected.GetProperty("pixel_decoder_parameters").GetInt64(), configuration.PixelDecoderParameterCount());
        Assert.Equal(expected.GetProperty("decoder_parameters").GetInt64(), configuration.DecoderParameterCount());

        var layers = new System.Collections.Generic.List<LayerBase<double>>();
        var network = new SeemNetwork<double>(AiDotNet.Tensors.Engines.AiDotNetEngine.Current, layers, configuration, new Random(0));
        network.LoadTorchWeights(SegmentationReferenceData.Source());
        foreach (var layer in layers) layer.SetTrainingMode(false);
        // The reference's parameters are the backbone, pixel decoder, decoder, logit_scale and (SEEM) lang_proj; without a
        // text encoder AiDotNet also trains the class-name table the reference computes from the class names.
        long table = biomedParse ? (ReferenceClasses + 1L) * 32 : 0;
        Assert.Equal(expected.GetProperty("parameter_count").GetInt64() + table, layers.Sum(l => l.TrainableParameterCount));
        Assert.Equal(configuration.ParameterCount(), layers.Sum(l => l.TrainableParameterCount));
        if (!biomedParse) network.SetVocabulary(FormulaTensor("class_text_embeddings", new[] { ReferenceClasses + 1, ReferenceTextDim }));

        var image = ReferenceImage();
        var stages = network.Backbone.Forward(network.Normalize(image));
        for (int s = 0; s < 4; s++) data.AssertMatches($"res{s + 2}", expected.GetProperty($"backbone_res{s + 2}"), stages[s], ReferenceTolerance);
        var features = network.Encode(image);
        data.AssertMatches("mask_features", expected.GetProperty("mask_features"), features.MaskFeatures, ReferenceTolerance);

        var predictions = network.Decode(features);
        var last = predictions[predictions.Count - 1];
        data.AssertMatches("object_logits_layer0", expected.GetProperty("object_logits_layer0"), predictions[0].ClassLogits, ReferenceTolerance);
        data.AssertMatches("object_logits", expected.GetProperty("object_logits"), last.ClassLogits, ReferenceTolerance);
        data.AssertMatches("object_masks", expected.GetProperty("object_masks"), last.MaskLogits, ReferenceTolerance);
        data.AssertMatches("semantic_log_scores", expected.GetProperty("semantic_log_scores"),
            network.SemanticLogScores(last, ReferenceHeight, ReferenceWidth), ReferenceTolerance);

        // A text prompt's tokens (the last one is its class embedding), through lang_proj for SEEM.
        int tokenCount = data.Root.GetProperty("tokens").GetInt32();
        var tokens = biomedParse
            ? FormulaTensor("grounding.tokens", new[] { tokenCount, 32 })
            : network.ProjectText(FormulaTensor("grounding.tokens", new[] { tokenCount, ReferenceTextDim }));
        var classEmbedding = Slice(tokens, tokenCount - 1);
        var grounding = network.DecodeGrounding(features, tokens);
        data.AssertMatches("grounding_masks", expected.GetProperty("grounding_masks"), grounding.MaskLogits, ReferenceTolerance);
        var similarity = network.GroundingSimilarity(grounding, classEmbedding);
        data.AssertMatches("grounding_similarity", expected.GetProperty("grounding_similarity"), similarity, ReferenceTolerance);
        var scores = similarity.Contiguous().ToArray();
        Assert.Equal(expected.GetProperty("grounding_matched").GetInt32(), Array.IndexOf(scores, scores.Max()));
        data.AssertMatches("grounding_mask", expected.GetProperty("grounding_mask"),
            network.BestQueryMask(grounding, similarity, ReferenceHeight, ReferenceWidth).Reshape(new[] { 1, 1, ReferenceHeight, ReferenceWidth }),
            ReferenceTolerance);

        if (!biomedParse)
        {
            // A visual prompt: the reference reads the prompt masks' pixels divided by the image size.
            static (double Y, double X)[] Points(System.Text.Json.JsonElement pixels) => pixels.EnumerateArray()
                .Select(p => (p[0].GetInt32() / (double)ReferenceHeight, p[1].GetInt32() / (double)ReferenceWidth)).ToArray();
            var spatial = network.DecodeSpatial(features, Points(expected.GetProperty("positive_pixels")), Points(expected.GetProperty("negative_pixels")));
            data.AssertMatches("spatial_mask", expected.GetProperty("spatial_mask"), spatial, ReferenceTolerance);
        }
    }

    [Fact]
    public void Seem_PublicModel_MatchesOfficialImplementation()
    {
        var data = SeemReference.Value;
        var expected = data.Case("seem");
        var architecture = new NeuralNetworkArchitecture<double>(InputType.ThreeDimensional, NeuralNetworkTaskType.MultiClassClassification,
            NetworkComplexity.Deep, inputSize: 0, inputHeight: ReferenceHeight, inputWidth: ReferenceWidth, inputDepth: 3, outputSize: ReferenceClasses);
        var model = new SEEM<double>(architecture, new DeterministicTextEncoder<double>(ReferenceTextDim), null, null, new SEEMOptions
        {
            NumClasses = ReferenceClasses, ChannelDimensions = new[] { 8, 16, 32, 64 }, StageDepths = new[] { 1, 1, 2, 1 }, FocalLevels = 3,
            DecoderDimension = 32, NumQueries = 6, DecoderLayers = 3, PixelDecoderLayers = 2, AttentionHeads = 4, FeedForwardDimension = 64,
        });
        Assert.Equal(expected.GetProperty("parameter_count").GetInt64(), model.GetParameterCount());
        model.LoadTorchWeights(SegmentationReferenceData.Source());
        var network = model.NativeNetwork ?? throw new InvalidOperationException("SEEM was built without its native network.");
        network.SetVocabulary(FormulaTensor("class_text_embeddings", new[] { ReferenceClasses + 1, ReferenceTextDim }));

        var image = ReferenceImage();
        data.AssertMatches("Predict", expected.GetProperty("semantic_log_scores"), model.Predict(image), ReferenceTolerance);

        model.SetImage(image.Reshape(new[] { 3, ReferenceHeight, ReferenceWidth }));
        var pixels = expected.GetProperty("positive_pixels").EnumerateArray().Select(p => (Label: 1.0, Y: p[0].GetInt32(), X: p[1].GetInt32()))
            .Concat(expected.GetProperty("negative_pixels").EnumerateArray().Select(p => (Label: 0.0, Y: p[0].GetInt32(), X: p[1].GetInt32()))).ToArray();
        var points = new Tensor<double>(pixels.SelectMany(p => new[] { (double)p.X, p.Y }).ToArray(), new[] { pixels.Length, 2 });
        var labels = new Tensor<double>(pixels.Select(p => p.Label).ToArray(), new[] { pixels.Length });
        var result = model.SegmentFromPoints(points, labels);
        data.AssertMatches("SegmentFromPoints", expected.GetProperty("spatial_mask_every_fourth"),
            result.LowResLogits.Reshape(new[] { 1, 1, ReferenceHeight / 4, ReferenceWidth / 4 }), ReferenceTolerance);
    }

    [Fact]
    public void BiomedParse_PublicModel_MatchesOfficialImplementation()
    {
        var data = SeemReference.Value;
        var expected = data.Case("biomedparse");
        var architecture = new NeuralNetworkArchitecture<double>(InputType.ThreeDimensional, NeuralNetworkTaskType.MultiClassClassification,
            NetworkComplexity.Deep, inputSize: 0, inputHeight: ReferenceHeight, inputWidth: ReferenceWidth, inputDepth: 3, outputSize: ReferenceClasses);
        var model = new BiomedParse<double>(architecture, options: new BiomedParseOptions
        {
            NumClasses = ReferenceClasses, ChannelDimensions = new[] { 8, 16, 32, 64 }, StageDepths = new[] { 1, 1, 2, 1 }, FocalLevels = 4,
            DecoderDimension = 32, NumQueries = 6, DecoderLayers = 3, PixelDecoderLayers = 2, AttentionHeads = 4, FeedForwardDimension = 64,
            DropRate = 0.0,   // the reference runs without dropout; ForwardForTraining below is compared with it
        });
        Assert.True(model.BuildConfiguration().GroundingUsesObjectQueries);
        Assert.Equal(expected.GetProperty("parameter_count").GetInt64() + (ReferenceClasses + 1) * 32, model.GetParameterCount());
        model.LoadTorchWeights(SegmentationReferenceData.Source());

        var image = ReferenceImage();
        // Inference grounds every class name through the grounding decoder and takes the best query's mask.
        var predicted = model.Predict(image);
        data.AssertMatches("Predict", expected.GetProperty("class_grounded_masks"), predicted, ReferenceTolerance);
        var result = model.SegmentWithText(image.Reshape(new[] { 3, ReferenceHeight, ReferenceWidth }), "class 1");
        data.AssertMatches("SegmentWithText", expected.GetProperty("class_prompt_probabilities"),
            result.Probabilities.Reshape(new[] { 1, 1, ReferenceHeight, ReferenceWidth }), ReferenceTolerance);
        // Predict's class-1 map is that same grounded prompt.
        var classOne = predicted.Contiguous().ToArray().Skip(ReferenceHeight * ReferenceWidth).Take(ReferenceHeight * ReferenceWidth).ToArray();
        var prompted = result.Probabilities.Contiguous().ToArray();
        for (int p = 0; p < prompted.Length; p++)
            Assert.True(Math.Abs(1.0 / (1.0 + Math.Exp(-classOne[p])) - prompted[p]) <= 1e-12, $"Predict and SegmentWithText differ at {p}.");

        // Training runs the same grounding decoder, the arg-max over queries replaced by their softmax-weighted masks.
        data.AssertMatches("ForwardForTraining", expected.GetProperty("class_grounded_soft_masks"), model.ForwardForTraining(image),
            ReferenceTolerance);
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

    [Fact]
    public void OpenVocabSam_TrainStepWithWeightDecay_LeavesTheClipBackboneUnchanged()
    {
        // The paper freezes the CLIP backbone: a step with decoupled weight decay must not shrink its weights either.
        var optimizer = new AdamWOptimizer<double, Tensor<double>, Tensor<double>>(null,
            new AdamWOptimizerOptions<double, Tensor<double>, Tensor<double>> { InitialLearningRate = 1e-2, WeightDecay = 0.5 });
        var model = new OpenVocabSAM<double>(Architecture(64, 3), new DeterministicTextEncoder<double>(8), optimizer, options: new OpenVocabSAMOptions
        {
            NumClasses = 3, ChannelDimensions = new[] { 16, 32, 64, 128 }, StageDepths = new[] { 1, 1, 1, 1 },
            NeckEmbeddingDimension = 32, DecoderDimension = 16,
        });
        var clip = model.Network.Encoder.ClipLayers().ToList();
        Assert.Contains(clip, l => l.GetTrainableParameters().Count > 0);
        double[] Clip() => clip.SelectMany(l => l.GetParameters().ToArray()).ToArray();
        var clipBefore = Clip();
        // Everything else trains, the CLIP tower aside.
        AssertTrainStepLearns(model.Predict, model.Train, () => model.GetParameters().ToArray(), Image(2, 64), OneHot(2, 3, 64));
        Assert.Equal(clipBefore, Clip());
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
        Assert.Equal(SegmentationReferenceData.Ints(reference.Root.GetProperty("valid")), valid.Contiguous().ToArray().Select(v => (int)v).ToArray());

        // The public model: open_voc_inference's fused class scores spread over the mask, log(p(class) · sigmoid(mask) + 1e-8).
        var scores = model.Predict(images);
        reference.AssertMatches("class log scores", reference.Case("scores"), scores, tolerance);
    }
}
