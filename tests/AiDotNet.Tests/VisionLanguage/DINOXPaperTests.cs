using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;
using System.Threading.Tasks;
using AiDotNet.Enums;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ComputerVision;
using AiDotNet.VisionLanguage.Grounding;
using Xunit;

namespace AiDotNet.Tests.VisionLanguage;

/// <summary>DINO-X (Ren et al. 2024). No code of it was published: the parts it adds are checked against a reference written
/// from the papers (<c>tools/reference-data/dinox_reference.py</c>), and the detector it shares with Grounding DINO 1.5
/// by that model's tests.</summary>
public class DINOXPaperTests
{
    private const int Dim = 32;
    private static readonly (int H, int W)[] Shapes = { (8, 8), (4, 4), (2, 2) };
    private static readonly double[][] Boxes = { new[] { 0.4, 0.5, 0.5, 0.6 }, new[] { 0.6, 0.3, 0.3, 0.4 } };

    private static JsonElement Fixture()
    {
        for (var directory = new DirectoryInfo(AppContext.BaseDirectory); directory is not null; directory = directory.Parent)
            foreach (string folder in new[] { "VisionLanguage", Path.Combine("tests", "AiDotNet.Tests", "VisionLanguage") })
            {
                string path = Path.Combine(directory.FullName, folder, "ReferenceData", "dinox_reference.json");
                if (File.Exists(path)) return JsonDocument.Parse(File.ReadAllText(path)).RootElement;
            }
        throw new FileNotFoundException("dinox_reference.json");
    }

    private static DinoXNetwork<double> Network(int keypointLayers = 2)
    {
        var net = new DinoXNetwork<double>(AiDotNetEngine.Current, new List<LayerBase<double>>(), new DinoXConfiguration
        {
            Detector = new GroundingDinoConfiguration
            {
                EfficientVit = new EfficientVitConfiguration { Widths = new[] { 2, 4, 8, 16, 32 }, Depths = new[] { 1, 1, 1, 1, 1 }, HeadDim = 8, OutStages = new[] { 1, 2, 3, 4 } },
                StrideFour = true, EfficientEnhancer = true, Text = null, Dim = Dim, EncoderLayers = 1, DecoderLayers = 1, EncoderHeads = 4, DecoderHeads = 4,
                EncoderFfn = 64, DecoderFfn = 64, Levels = 3, DecoderPoints = 2, Queries = 10, MaxTextLength = 16, FusionDropPath = 0,
            },
            VocabSize = 60, TextLength = 6, TextHidden = 32, TextIntermediate = 48, TextLayers = 1, TextHeads = 4, ProjectionDim = 16,
            PromptLayers = 3, PromptFfn = 48, KeypointLayers = keypointLayers, CustomPrompts = 1,
        }, seed: 1);
        net.LoadTorchWeights(ModelLoading.TorchTensorSource.From(GlammReferenceTests.Synthetic));
        return net;
    }

    private static Tensor<double> Noise(string name, double shift, params int[] shape)
        => new(EastReferenceTests.Uniforms(name, shape.Aggregate(1, (a, b) => a * b)).Select(v => v - shift).ToArray(), shape);

    private static Tensor<double> Memory() => Noise("memory", 0.5, 1, Shapes.Sum(s => s.H * s.W), Dim);

    private static GroundingDinoOutput<double> Output()
    {
        var none = new Tensor<double>(new[] { 1, 1, 1 });
        return new GroundingDinoOutput<double>(new[] { none }, new[] { none }, none, none, new bool[1, 1])
        {
            Memory = Memory(), LevelShapes = Shapes, LevelStarts = new[] { 0, 64, 80 },
        };
    }

    [Fact(Timeout = 300000)]
    public async Task VisualPrompts_AndTheirAlignmentWithWords_MatchTheReference()
    {
        await Task.Yield();
        var engine = AiDotNetEngine.Current;
        var memory = Memory();
        var maps = new List<Tensor<double>>();
        int start = 0;
        foreach (var (h, w) in Shapes)
        {
            maps.Add(engine.Reshape(engine.TensorPermute(engine.TensorSlice(memory, new[] { 0, start, 0 }, new[] { 1, h * w, Dim }), new[] { 0, 2, 1 }), new[] { 1, Dim, h, w }));
            start += h * w;
        }
        var prompts = Network().VisualPrompts(maps, new IReadOnlyList<DinoXVisualPrompt>[]
        {
            new DinoXVisualPrompt[] { new(new[] { 0.3, 0.4, 0.2, 0.3 }), new(new[] { 0.7, 0.5, 0.4, 0.6 }) },
            new DinoXVisualPrompt[] { new(new[] { 0.25, 0.75 }) },
        });
        OwlReferenceData.Close(OwlReferenceData.Numbers(Fixture().GetProperty("prompts")), prompts.ToArray(), 1e-9, "prompts");
        double alignment = DinoXLoss<double>.Alignment(engine, prompts, Noise("words", 0.5, 2, Dim))[0];
        Assert.Equal(Fixture().GetProperty("alignment").GetDouble(), alignment, 9);
    }

    [Fact(Timeout = 300000)]
    public async Task Masks_MatchTheReference()
    {
        await Task.Yield();
        var masks = Network().Masks(Output(), Noise("stride four", 0.5, 1, 4, 16, 16), Noise("queries", 0.5, 2, Dim));
        Assert.Equal(new[] { 2, 16, 16 }, masks.Shape.ToArray());
        OwlReferenceData.Close(OwlReferenceData.Numbers(Fixture().GetProperty("masks")), masks.ToArray(), 1e-9, "masks");
    }

    [Fact(Timeout = 300000)]
    public async Task Keypoints_AndTheirLosses_MatchTheReference()
    {
        await Task.Yield();
        var fixture = Fixture();
        var engine = AiDotNetEngine.Current;
        var (points, visibility) = Network().Keypoints(0, Output(), Noise("queries", 0.5, 2, Dim), new Tensor<double>(Boxes.SelectMany(b => b).ToArray(), new[] { 2, 4 }));
        for (int i = 0; i < points.Length; i++)
            OwlReferenceData.Close(OwlReferenceData.Numbers(fixture.GetProperty("points")[i]), points[i].ToArray(), 1e-9, $"points {i}");
        for (int i = 0; i < visibility.Length; i++)
            OwlReferenceData.Close(OwlReferenceData.Numbers(fixture.GetProperty("visibility")[i]), visibility[i].ToArray(), 1e-9, $"visibility {i}");

        var gold = EastReferenceTests.Uniforms("gold keypoints", 2 * 17 * 2);
        var seen = EastReferenceTests.Uniforms("visible", 2 * 17);
        var labels = Enumerable.Range(0, 2).Select(m => (IReadOnlyList<GroundingKeypoint>)Enumerable.Range(m * 17, 17)
            .Select(k => new GroundingKeypoint(gold[2 * k], gold[2 * k + 1], seen[k] > 0.3)).ToArray()).ToArray();
        var (l1, similarity, sight) = DinoXLoss<double>.Keypoints(engine, points, visibility, labels, Boxes, DinoXLoss<double>.Tolerances[0]);
        OwlReferenceData.Close(OwlReferenceData.Numbers(fixture.GetProperty("keypoint_losses")), new[] { l1[0], similarity[0], sight[0] }, 1e-9, "losses");
    }

    [Fact(Timeout = 120000)]
    public async Task MaskLosses_AreZeroForTheRightMask_AndTrainTowardsIt()
    {
        await Task.Yield();
        var engine = AiDotNetEngine.Current;
        var mask = new Tensor<double>(new[] { 1, 16, 16 });
        var right = new Tensor<double>(new[] { 1, 16, 16 });
        for (int y = 0; y < 16; y++)
            for (int x = 0; x < 16; x++)
            {
                bool inside = x < 8;
                mask[0, y, x] = inside ? 1 : 0;
                right[0, y, x] = inside ? 40 : -40;
            }
        (double, double) Loss(Tensor<double> logits)
        {
            var (entropy, dice) = DinoXLoss<double>.Masks(engine, logits, mask, 256, new Random(1).NextDouble);
            return (entropy[0], dice[0]);
        }
        var (goodEntropy, goodDice) = Loss(right);
        var (badEntropy, badDice) = Loss(new Tensor<double>(new[] { 1, 16, 16 }));
        // Undecided logits: each point costs ln 2, and the dice of a half is 1 - (2 n/2 + 1) / (n/2 + n + 1) with n points inside.
        Assert.Equal(Math.Log(2), badEntropy, 9);
        Assert.InRange(badDice, 0.2, 0.7);
        Assert.True(goodEntropy < 0.2 * badEntropy && goodDice < 0.2 * badDice, $"{goodEntropy} {goodDice} against {badEntropy} {badDice}");

        var logits = new Tensor<double>(new[] { 1, 16, 16 });
        using var tape = new GradientTape<double>();
        var (e, d) = DinoXLoss<double>.Masks(engine, logits, mask, 256, new Random(1).NextDouble);
        var gradient = tape.ComputeGradients(engine.TensorAdd(e, d), sources: new[] { logits })[logits];
        for (int y = 0; y < 16; y++)
            for (int x = 0; x < 16; x++)
                if (x is < 7 or > 8) Assert.True(gradient[0, y, x] * (x < 8 ? 1 : -1) <= 0);
    }

    [Fact]
    public void Defaults_AreTheEdgeModels()
    {
        var c = new DINOXOptions().NetworkConfiguration;
        var backbone = c.Detector.EfficientVit ?? throw new InvalidOperationException("Edge has an EfficientViT.");
        Assert.Equal(new[] { 32, 64, 128, 256, 512 }, backbone.Widths);
        Assert.Equal(new[] { 1, 2, 2, 8, 8 }, backbone.Depths);
        Assert.Equal((512, 12, 8, 2048, 512, 77), (c.TextHidden, c.TextLayers, c.TextHeads, c.TextIntermediate, c.ProjectionDim, c.TextLength));
        Assert.Equal((3, 1024, 1), (c.PromptLayers, c.PromptFfn, c.CustomPrompts));
        Assert.Equal(new[] { 17, 21 }, c.Keypoints);
        Assert.Contains("ViT backbone", Assert.Throws<NotSupportedException>(() => new DINOX<double>(Architecture(), new DINOXOptions { Variant = DINOXVariant.Pro })).Message);
    }

    private static NeuralNetworkArchitecture<double> Architecture() => new(inputType: InputType.ThreeDimensional,
        taskType: NeuralNetworkTaskType.ObjectDetection, inputHeight: 64, inputWidth: 64, inputDepth: 3, outputSize: Dim);

    private static DINOXOptions Small(DINOXTrainingStage stage = DINOXTrainingStage.Grounding) => new()
    {
        ImageSize = 64, VisionDim = 2, BackboneDepths = new[] { 1, 1, 1, 1, 1 }, BackboneHeadDim = 8, TextHiddenSize = 32, TextLayers = 1,
        TextHeads = 4, TextIntermediateSize = 48, TextProjectionSize = 16, VocabSize = 60, MaxPhraseLength = 12, DecoderDim = Dim,
        NumVisionLayers = 1, NumDecoderLayers = 1, NumHeads = 4, FeedForwardDim = 64, NumSamplingPoints = 2, VisualPromptLayers = 1,
        VisualPromptFeedForwardDim = 48, NumKeypointLayers = 1, NumQueryPositions = 10, MaxSequenceLength = 16, MaxDetections = 10,
        FusionDropPathRate = 0, MaskLossPoints = 64, Seed = 3, TrainingStage = stage, LearningRate = 1e-3, PretrainedLearningRate = 1e-3,
        Tokenizer = OwlReferenceData.Letters(),
    };

    private static GroundingSample<double> Sample(string caption = "cat . red couch . dog", string phrase = "cat")
    {
        var masks = new Tensor<double>(new[] { 2, 32, 32 });
        for (int y = 0; y < 32; y++)
            for (int x = 0; x < 32; x++)
            {
                masks[0, y, x] = x is >= 6 and < 19 && y is >= 10 and < 22 ? 1 : 0;
                masks[1, y, x] = x >= 20 && y >= 4 ? 1 : 0;
            }
        IReadOnlyList<GroundingKeypoint> Points(int seed) => Enumerable.Range(0, 17)
            .Select(k => new GroundingKeypoint(0.2 + 0.02 * k, 0.3 + 0.01 * seed * k, k % 5 != 0)).ToArray();
        return new GroundingSample<double>(OwlReferenceData.Image(), caption,
            new[] { new GroundingBox(phrase, 0.2, 0.3, 0.6, 0.7), new GroundingBox(phrase, 0.62, 0.1, 1.0, 1.0) })
        {
            Masks = masks, Keypoints = new[] { Points(1), Points(2) },
        };
    }

    [Theory]
    [InlineData(DINOXTrainingStage.Grounding, "cat . red couch . dog", "cat")]
    [InlineData(DINOXTrainingStage.PersonKeypoints, "cat . red couch . dog", "cat")]
    [InlineData(DINOXTrainingStage.PromptTuning, DINOXOptions.AnyObject, DINOXOptions.AnyObject)]
    public async Task Builder_TrainsEachStage_ItsOwnPartsOnly_AndTheModelSurvivesSavingAndCloning(DINOXTrainingStage stage, string caption, string phrase)
    {
        await Task.Yield();
        using var model = new DINOX<double>(Architecture(), Small(stage));
        var sample = Sample(caption, phrase);
        var network = model.PromptedNetwork;
        double[] Values(IEnumerable<LayerBase<double>> layers) => layers.SelectMany(l => l.GetParameters().ToArray()).ToArray();
        var groups = new Dictionary<DINOXTrainingStage, IReadOnlyList<LayerBase<double>>>
        {
            [DINOXTrainingStage.Grounding] = network.GroundingLayers, [DINOXTrainingStage.PersonKeypoints] = network.KeypointLayers(0),
            [DINOXTrainingStage.HandKeypoints] = network.KeypointLayers(1), [DINOXTrainingStage.PromptTuning] = network.CustomPromptLayers,
        };
        var values = groups.ToDictionary(g => g.Key, g => Values(g.Value));
        double before = model.EvaluateTrainingObjective(sample);
        Assert.Equal(before, model.EvaluateTrainingObjective(sample));

        var result = new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureModel(model)
            .ConfigureSampleObjectiveTraining(new AiDotNet.Models.Options.SampleObjectiveTrainingOptions { Epochs = 20, ValidationFraction = 0, EarlyStoppingPatience = 0 })
            .Build(new[] { sample });
        Assert.Equal(20, result.GetTrainingMetricsHistory()?["train_loss"].Count);
        double after = model.EvaluateTrainingObjective(sample);
        Assert.True(after < before, $"{before} -> {after}");
        foreach (var group in groups) Assert.Equal(group.Key == stage, !values[group.Key].SequenceEqual(Values(group.Value)));

        using var loaded = new DINOX<double>(Architecture(), Small(stage));
        loaded.Deserialize(model.Serialize());
        using var clone = (DINOX<double>)model.DeepCopy();
        Assert.Equal(after, loaded.EvaluateTrainingObjective(sample), 10);
        Assert.Equal(after, clone.EvaluateTrainingObjective(sample), 10);
    }

    [Fact(Timeout = 600000)]
    public async Task Perceive_AnswersEveryKindOfPrompt_WithMasksAndKeypoints()
    {
        await Task.Yield();
        var options = Small();
        options.ConfidenceThreshold = 0;
        using var model = new DINOX<double>(Architecture(), options);
        var image = OwlReferenceData.Image();
        var marked = new DINOXExample<double>(new[] { new GroundingBox("", 0.1, 0.1, 0.4, 0.5) });
        var elsewhere = new DINOXExample<double>(Points: new[] { new GroundingKeypoint(0.3, 0.6) }, Image: OwlReferenceData.Image(9));
        var found = model.Perceive(image, new[]
        {
            new DINOXPrompt<double>("cat"), new DINOXPrompt<double>(DINOXOptions.AnyObject), new DINOXPrompt<double>("toy", Examples: new[] { marked, elsewhere }),
            new DINOXPrompt<double>("lamp", "a small lamp", new[] { marked }),
        }, DINOXOutputs.Masks | DINOXOutputs.PersonKeypoints | DINOXOutputs.HandKeypoints);
        Assert.Equal(10, found.Count);
        for (int i = 0; i < found.Count; i++)
        {
            Assert.Contains(found[i].Region.Phrase, new[] { "cat", DINOXOptions.AnyObject, "toy", "lamp" });
            if (i > 0) Assert.True(found[i].Region.Score <= found[i - 1].Region.Score);
            var mask = found[i].Mask ?? throw new InvalidOperationException("No mask.");
            Assert.Equal(new[] { 64, 64 }, mask.Shape.ToArray());
            Assert.All(mask.ToArray(), v => Assert.True(v is 0.0 or 1.0));
            Assert.Equal((17, 21), (found[i].PersonKeypoints?.Count, found[i].HandKeypoints?.Count));
        }
        Assert.All(model.Perceive(image, new[] { new DINOXPrompt<double>("cat") }), d => Assert.True(d.Mask is null && d.PersonKeypoints is null && d.HandKeypoints is null));

        // One prompt read alone or through a caption is the same prompt.
        var strongest = model.Ground(image, "Cat .").OrderByDescending(d => d.Score).First();
        var same = model.Perceive(image, new[] { new DINOXPrompt<double>("cat") })[0].Region;
        Assert.Equal((strongest.Score, strongest.X1, strongest.Phrase), (same.Score, same.X1, same.Phrase));
        // "cattle" is not "cat".
        var rows = model.DetectObjects(image, new[] { "Cat", "Cattle" });
        Assert.All(Enumerable.Range(0, rows.Shape[0]), r => Assert.True(rows[r, 4] is 0.0 or 1.0));
    }

    [Fact]
    public void NmsThreshold_DropsTheWeakerOfTwoOverlappingBoxes_InTheirOrder()
    {
        var weak = new GroundingDetection<double>(0, 0, 0.5, 0.5, 0.4, "cat");
        var apart = new GroundingDetection<double>(0.6, 0.6, 1, 1, 0.3, "dog");
        var strong = new GroundingDetection<double>(0, 0, 0.5, 0.4, 0.9, "toy");   // IoU 0.8 with the first
        var all = new List<GroundingDetection<double>> { weak, apart, strong };
        List<GroundingDetection<double>> Left(double? threshold)
            => GroundingDinoDetector<double>.WithoutOverlaps(AiDotNetEngine.Current, all, d => d, threshold);
        Assert.Equal(all, Left(null));
        Assert.Equal(all, Left(0.85));
        Assert.Equal(new[] { apart, strong }, Left(0.75));
        Assert.Throws<ArgumentException>(() => new GroundingDINO<double>(Architecture(), new GroundingDINOOptions { NmsThreshold = 1.5 }));
    }

    [Fact(Timeout = 600000)]
    public async Task WhatIsMissing_IsSaidClearly()
    {
        await Task.Yield();
        var options = Small();
        options.Tokenizer = null;
        using var model = new DINOX<double>(Architecture(), options);
        var image = OwlReferenceData.Image();
        Assert.Contains("Tokenizer", Assert.Throws<InvalidOperationException>(() => model.Ground(image, "cat")).Message);
        _ = model.Ground(image, DINOXOptions.AnyObject);
        Assert.Contains("neither a box nor a point", Assert.Throws<ArgumentException>(() => model.Perceive(image,
            new[] { new DINOXPrompt<double>("toy", Examples: new[] { new DINOXExample<double>() }) })).Message);
        Assert.Contains("caption", Assert.Throws<ArgumentException>(() => model.Train(Sample(phrase: "bird"))).Message);
        using var keypoints = new DINOX<double>(Architecture(), Small(DINOXTrainingStage.HandKeypoints));
        Assert.Contains("21 keypoints", Assert.Throws<ArgumentException>(() => keypoints.Train(Sample())).Message);
        using var tuning = new DINOX<double>(Architecture(), Small(DINOXTrainingStage.PromptTuning));
        Assert.Contains("custom prompts", Assert.Throws<ArgumentException>(() => tuning.Train(Sample())).Message);
    }
}
