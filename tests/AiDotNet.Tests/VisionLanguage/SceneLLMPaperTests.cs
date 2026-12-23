using System;
using System.IO;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.Enums;
using AiDotNet.ModelLoading;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Generation;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ComputerVision;
using AiDotNet.VisionLanguage;
using AiDotNet.VisionLanguage.ThreeD;
using Newtonsoft.Json.Linq;
using Xunit;

namespace AiDotNet.Tests.VisionLanguage;

/// <summary>
/// Scene-LLM against tools/reference-data/scene_llm_reference.py. The authors published no code, so the reference is written
/// from the paper too, over Hugging Face's Llama; nothing here compares with the authors' own numbers.
/// </summary>
public class SceneLLMPaperTests
{
    private const int Semantic = 4, Width = Semantic + 6;
    private const string Question = "What is on the table? A:", Reply = "A lamp.";
    private static readonly string[] Pieces = { "<unk>", "<s>", "</s>" };

    private static readonly Lazy<JObject> Fixture = new(() =>
    {
        string relative = Path.Combine("VisionLanguage", "ReferenceData", "scene_llm_reference.json");
        string path = Path.Combine(AppContext.BaseDirectory, relative);
        if (!File.Exists(path))
        {
            var dir = new DirectoryInfo(AppContext.BaseDirectory);
            while (dir is not null && !File.Exists(Path.Combine(dir.FullName, "tests", "AiDotNet.Tests", relative))) dir = dir.Parent;
            path = Path.Combine(dir?.FullName ?? throw new FileNotFoundException(relative), "tests", "AiDotNet.Tests", relative);
        }
        return JObject.Parse(File.ReadAllText(path));
    });

    private static double Number(string name) => (double?)Fixture.Value[name] ?? throw new InvalidDataException(name);

    private static double[] Numbers(string name) => (Fixture.Value[name] ?? throw new InvalidDataException(name)).Select(v => (double)v).ToArray();

    private static VisualChatReference.CharacterPieces Characters() => new(Pieces, "</s>");

    private static SceneLLMOptions Small(SceneLLMTrainingStage stage = SceneLLMTrainingStage.Finetuning) => new()
    {
        TrainingStage = stage, SemanticFeatureDim = Semantic, ClusterNeighbors = 3, ProjectorHiddenDim = 12, VocabSize = Pieces.Length + 95,
        DecoderDim = 32, NumDecoderLayers = 2, NumHeads = 4, NumKeyValueHeads = 4, FeedForwardDim = 64, MaxSequenceLength = 512,
        MaxGenerationLength = 6, Tokenizer = Characters(),
    };

    private static SceneLLM<double> Create(SceneLLMOptions? options = null, bool constantRate = false) => new(
        new NeuralNetworkArchitecture<double>(InputType.TwoDimensional, NeuralNetworkTaskType.TextGeneration, inputHeight: 90, inputWidth: Width, outputSize: 100),
        options ?? Small(),
        constantRate
            ? new AdamWOptimizer<double, Tensor<double>, Tensor<double>>(null, new AdamWOptimizerOptions<double, Tensor<double>, Tensor<double>>
                { InitialLearningRate = 1e-3, WeightDecay = 0.01, MaxGradientNorm = 1.0 })
            : null);

    private static SceneLLM<double> Loaded(SceneLLMTrainingStage stage = SceneLLMTrainingStage.Finetuning)
    {
        var model = Create(Small(stage), constantRate: true);
        model.LoadProjection(TorchTensorSource.From(GlammReferenceTests.Synthetic));
        model.LoadLanguageModel(TorchTensorSource.From(GlammReferenceTests.Synthetic));
        return model;
    }

    // The reference's points: semantic values, color, and positions in a box around the origin.
    private static Tensor<double> Points(string name, int count, double extent)
    {
        var values = EastReferenceTests.Uniforms(name + ".values", count * (Width - 3));
        var positions = EastReferenceTests.Uniforms(name + ".positions", count * 3);
        var points = new Tensor<double>(new[] { count, Width });
        for (int i = 0; i < count; i++)
            for (int c = 0; c < Width; c++)
                points[i, c] = c < Width - 3 ? values[i * (Width - 3) + c] : extent * (positions[i * 3 + c - (Width - 3)] - 0.5);
        return points;
    }

    private static Tensor<double> Scene() => Points("scene", 90, 0.5);

    private static VisualConversation<double> Sample() => new(new[] { new VisualConversationTurn<double>(Question, Reply, new[] { Scene() }) });

    private static void Close(double expected, double actual, string what, double tolerance = 1e-9) =>
        Assert.True(Math.Abs(expected - actual) <= tolerance * Math.Max(1, Math.Abs(expected)), $"{what}: {expected:R} and {actual:R}");

    private static void Close(double[] expected, Tensor<double> actual, string what)
    {
        Assert.Equal(expected.Length, actual.Length);
        var values = actual.ToArray();
        for (int i = 0; i < expected.Length; i++) Close(expected[i], values[i], $"{what} {i}");
    }

    [Fact(Timeout = 600000)]
    public async Task VoxelsLossAndScores_MatchTheReference()
    {
        await Task.Yield();
        using var model = Loaded();
        var voxels = model.Voxelize(Scene());
        Close(Numbers("voxels"), voxels, "voxel");
        Close(Numbers("voxels"), model.Voxelize(voxels), "voxel of voxels");
        Close(Numbers("updated"), model.UpdateScene(Scene(), Points("frame", 20, 0.9)), "updated voxel");
        Close(Number("loss"), model.EvaluateTrainingObjective(Sample()), "loss");
        double[] scores = Numbers("log_probabilities");
        var first = model.AnswerAlternatives(new[] { Scene() }, Question, 1, new TextGenerationOptions { MaxNewTokens = 1, Sample = false })[0].Tokens[0];
        Assert.Equal(Array.IndexOf(scores, scores.Max()), first.Id);
        Close(scores.Max(), first.LogProbability, "score");
    }

    [Theory(Timeout = 600000)]
    [InlineData(SceneLLMTrainingStage.FeatureAlignment, "loss_after_alignment")]
    [InlineData(SceneLLMTrainingStage.Finetuning, "loss_after_finetuning")]
    public async Task TrainingStep_MatchesTheReference_AndTrainsTheStagesParts(SceneLLMTrainingStage stage, string expected)
    {
        await Task.Yield();
        using var model = Loaded(stage);
        double[] Language() => model.Layers.Skip(2).SelectMany(layer => layer.GetParameters().ToArray()).ToArray();
        var before = Language();
        Close(Number("loss"), model.Train(Sample()), "loss");
        Close(Number(expected), model.EvaluateTrainingObjective(Sample()), "loss after the step", 1e-7);
        if (stage == SceneLLMTrainingStage.FeatureAlignment) Assert.Equal(before, Language());
        else Assert.NotEqual(before, Language());
    }

    [Fact]
    public void Voxel_KeepsItsLargestCluster()
    {
        var options = Small();
        options.VoxelSize = 1;
        options.ClusterNeighbors = 1;
        using var model = Create(options);
        // One voxel: two points on the left, three on the right.
        var points = new Tensor<double>(new[] { 5, Width });
        double[] x = { 0.1, 0.11, 0.8, 0.81, 0.83 };
        for (int i = 0; i < 5; i++)
        {
            points[i, 0] = i < 2 ? 100 : i;
            points[i, Width - 3] = x[i];
        }
        var voxel = model.Voxelize(points);
        Assert.Equal(new[] { 1, Width }, voxel.Shape.ToArray());
        Assert.Equal(3, voxel[0, 0], 12);
        Assert.Equal((0.8 + 0.81 + 0.83) / 3, voxel[0, Width - 3], 12);
    }

    [Fact]
    public void Frame_LiftsPixelsWithTheCamera_AndMovesThemToTheWorld()
    {
        using var model = Create();
        var features = new Tensor<double>(new[] { Semantic, 2, 3 });
        var image = new Tensor<double>(new[] { 3, 2, 3 });
        features[1, 1, 2] = 5;
        image[2, 1, 2] = 0.5;
        var depth = new Tensor<double>(new[] { 2, 3 });
        depth[0, 0] = 1;
        depth[1, 2] = 4;
        var camera = new Tensor<double>(new[] { 3, 3 }, new Vector<double>(new double[] { 2, 0, 1, 0, 4, 0.5, 0, 0, 1 }));
        var points = model.Frame(features, image, depth, camera);
        Assert.Equal(new[] { 2, Width }, points.Shape.ToArray());
        // Pixel (2, 1) at depth 4: x = (2 - 1) / 2 * 4, y = (1 - 0.5) / 4 * 4.
        Assert.Equal(new double[] { 0, 5, 0, 0, 0, 0, 0.5, 2, 0.5, 4 }, points.ToArray().Skip(Width));
        // A quarter turn about z and a shift.
        var pose = new Tensor<double>(new[] { 4, 4 }, new Vector<double>(new double[] { 0, -1, 0, 10, 1, 0, 0, 20, 0, 0, 1, 30, 0, 0, 0, 1 }));
        Assert.Equal(new double[] { 0, 5, 0, 0, 0, 0, 0.5, 9.5, 22, 34 }, model.ToWorld(points, pose).ToArray().Skip(Width));
        Assert.Throws<ArgumentException>(() => model.Frame(features, image, new Tensor<double>(new[] { 2, 3 }), camera));
        Assert.Throws<ArgumentException>(() => model.Frame(features, image, new Tensor<double>(new[] { 3, 3 }), camera));
    }

    [Fact(Timeout = 600000)]
    public async Task Planning_DescribesTheFrameUpdatesTheSceneAndAsksForTheNextStep()
    {
        await Task.Yield();
        var tokenizer = Characters();
        var options = Small();
        options.Tokenizer = tokenizer;
        using var model = Create(options);
        var pose = new Tensor<double>(new[] { 4, 4 });
        for (int i = 0; i < 4; i++) pose[i, i] = 1;
        pose[0, 3] = 0.2;
        var frame = Points("frame", 20, 0.3);
        var plan = model.PlanNextStep(Scene(), frame, pose, "Clean the table.", new[] { "GotoLocation table", "PickupObject cloth" });
        Assert.StartsWith("I saw", plan.Observation);
        Assert.Equal(model.UpdateScene(Scene(), model.ToWorld(frame, pose)).ToArray(), plan.Scene.ToArray());
        Assert.Contains($"{plan.Observation} Clean the table. GotoLocation table PickupObject cloth Next-step:", tokenizer.Texts);
        Assert.Equal(model.Answer(new[] { plan.Scene }, $"{plan.Observation} Clean the table. GotoLocation table PickupObject cloth Next-step:"), plan.NextStep);
        Assert.Throws<ArgumentException>(() => model.PlanNextStep(Scene(), frame, pose, " "));
    }

    [Fact(Timeout = 600000)]
    public async Task Builder_TrainsOnConversations_AndSavedAndClonedModelsAnswerTheSame()
    {
        await Task.Yield();
        var options = Small();
        options.LearningRate = 1e-2;
        using var model = Create(options);
        double before = model.EvaluateTrainingObjective(Sample());
        new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureModel(model)
            .ConfigureSampleObjectiveTraining(new SampleObjectiveTrainingOptions { Epochs = 8, ValidationFraction = 0, EarlyStoppingPatience = 0 })
            .Build(new[] { Sample() });
        double after = model.EvaluateTrainingObjective(Sample());
        Assert.True(after < before, $"{before} -> {after}");

        using var loaded = Create();
        loaded.Deserialize(model.Serialize());
        using var clone = (SceneLLM<double>)model.DeepCopy();
        string answer = model.Answer(new[] { Scene() }, Question);
        foreach (var copy in new[] { loaded, clone })
        {
            Assert.Equal(after, copy.EvaluateTrainingObjective(Sample()), 10);
            Assert.Equal(answer, copy.Answer(new[] { Scene() }, Question));
        }
    }

    [Fact]
    public void WhatItCannotDo_SaysSo()
    {
        using var model = Create();
        Assert.Throws<ArgumentException>(() => model.Voxelize(new Tensor<double>(new[] { 5, 3 })));
        Assert.Throws<ArgumentException>(() => model.Answer(new[] { new Tensor<double>(new[] { 5, 3 }) }, Question));
        var lost = Scene();
        lost[4, Width - 1] = double.NaN;
        Assert.Throws<ArgumentException>(() => model.Voxelize(lost));
        var options = Small();
        options.VoxelSize = 0;
        Assert.Throws<ArgumentOutOfRangeException>(() => Create(options));
        options = Small();
        options.Tokenizer = null;
        using var mute = Create(options);
        Assert.Throws<InvalidOperationException>(() => mute.Answer(new[] { Scene() }, Question));
    }

    [Fact]
    public void Defaults_AreThePapers()
    {
        var o = new SceneLLMOptions();
        Assert.Equal((1024, 768, 0.18), (o.SemanticFeatureDim, o.ProjectorHiddenDim, o.VoxelSize));
        Assert.Equal((32000, 4096, 32, 32, 32, 11008, 4096), (o.VocabSize, o.DecoderDim, o.NumDecoderLayers, o.NumHeads, o.NumKeyValueHeads, o.FeedForwardDim, o.MaxSequenceLength));
        foreach (var (stage, rate) in new[] { (SceneLLMTrainingStage.FeatureAlignment, 1e-5), (SceneLLMTrainingStage.Finetuning, 2e-5) })
        {
            using var model = Create(Small(stage));
            var optimizer = Assert.IsType<AdamWOptimizer<double, Tensor<double>, Tensor<double>>>(model.TrainingOptimizer);
            Assert.Equal(rate, ((AdamWOptimizerOptions<double, Tensor<double>, Tensor<double>>)optimizer.GetOptions()).InitialLearningRate);
        }
    }
}
