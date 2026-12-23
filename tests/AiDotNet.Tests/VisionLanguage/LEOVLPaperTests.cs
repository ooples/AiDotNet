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
/// LEO-VL against tools/reference-data/leo_vl_reference.py. The authors published no code, so the reference is written from the
/// paper too, over Hugging Face's language model and peft; nothing here compares with the authors' own numbers.
/// </summary>
public class LEOVLPaperTests
{
    private const int Width = 32, Count = 80;
    private const string Question = "What is it?", Reply = "A sofa.", Bad = "Two lamps.";
    private static readonly string[] Pieces = { "<unk>", "<|im_start|>", "<|im_end|>", "<|vision_start|>", "<|vision_end|>", "<|endoftext|>", "\n" };

    private static readonly Lazy<JObject> Fixture = new(() =>
    {
        string relative = Path.Combine("VisionLanguage", "ReferenceData", "leo_vl_reference.json");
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

    private static LEOVLOptions Small() => new()
    {
        MaxSceneTokens = 9, VocabSize = Pieces.Length + 95, DecoderDim = Width, NumDecoderLayers = 2, NumHeads = 4, NumKeyValueHeads = 2,
        FeedForwardDim = 64, MaxSequenceLength = 512, LoraRank = 4, LoraAlpha = 16, MaxGenerationLength = 6, BeamCount = 2,
        AnswerPreferenceWeight = 0.7, ScenePreferenceWeight = 0.4, AnswerPreferenceBeta = 0.3, ScenePreferenceBeta = 0.2,
        Tokenizer = new VisualChatReference.CharacterPieces(Pieces, "<|im_end|>"),
    };

    private static LEOVL<double> Create(LEOVLOptions? options = null, bool constantRate = false) => new(
        new NeuralNetworkArchitecture<double>(InputType.TwoDimensional, NeuralNetworkTaskType.TextGeneration, inputHeight: Count, inputWidth: Width + 4, outputSize: 102),
        options ?? Small(),
        constantRate
            ? new AdamWOptimizer<double, Tensor<double>, Tensor<double>>(null, new AdamWOptimizerOptions<double, Tensor<double>, Tensor<double>>
                { InitialLearningRate = 1e-3, WeightDecay = 0.05, MaxGradientNorm = 5.0 })
            : null);

    private static LEOVL<double> Loaded()
    {
        var model = Create(constantRate: true);
        model.LoadPositions(TorchTensorSource.From(GlammReferenceTests.Synthetic));
        model.LoadLanguageModel(TorchTensorSource.From(GlammReferenceTests.Synthetic));
        return model;
    }

    private static Tensor<double> Scene(string name = "scene")
    {
        var features = EastReferenceTests.Uniforms(name + ".features", Count * Width);
        var positions = EastReferenceTests.Uniforms(name + ".positions", Count * 3);
        var scene = new Tensor<double>(new[] { Count, Width + 4 });
        for (int i = 0; i < Count; i++)
        {
            for (int c = 0; c < Width; c++) scene[i, c] = features[i * Width + c] - 0.5;
            for (int axis = 0; axis < 3; axis++) scene[i, Width + 1 + axis] = positions[i * 3 + axis];
        }
        return scene;
    }

    private static Tensor<double> Referred(LEOVL<double> model) => model.Refer(Scene(),
        new Vector<double>(new[] { 0.5, 0.5, 0.5 }), new Vector<double>(new[] { 0.6, 0.6, 0.6 }));

    private static VisualConversation<double> Sample(LEOVL<double> model) =>
        new(new[] { new VisualConversationTurn<double>(Question, Reply, new[] { Referred(model) }) });

    private static LEOVLPreference<double> Preference(LEOVL<double> model) => new(Referred(model), Scene("other"), Question, Reply, Bad);

    private static void Close(double expected, double actual, string what, double tolerance = 1e-9) =>
        Assert.True(Math.Abs(expected - actual) <= tolerance * Math.Max(1, Math.Abs(expected)), $"{what}: {expected:R} and {actual:R}");

    private static void Close(double[] expected, Tensor<double> actual, string what)
    {
        Assert.Equal(expected.Length, actual.Length);
        var values = actual.ToArray();
        for (int i = 0; i < expected.Length; i++) Close(expected[i], values[i], $"{what} {i}");
    }

    [Fact(Timeout = 600000)]
    public async Task GridLossAndScores_MatchTheReference()
    {
        await Task.Yield();
        using var model = Loaded();
        Close(Numbers("grid"), model.EncodeScene(Scene()), "grid");
        Close(Numbers("referred"), model.EncodeScene(Referred(model)), "grid with the referred object");
        Close(Number("loss"), model.EvaluateTrainingObjective(Sample(model)), "loss");
        double[] scores = Numbers("log_probabilities");
        var first = model.AnswerAlternatives(new[] { Referred(model) }, Question, 1,
            new TextGenerationOptions { MaxNewTokens = 1, BeamCount = 1, Sample = false, RepetitionPenalty = 1 })[0].Tokens[0];
        Assert.Equal(Array.IndexOf(scores, scores.Max()), first.Id);
        Close(scores.Max(), first.LogProbability, "score");
    }

    [Fact(Timeout = 600000)]
    public async Task InstructionTuningAndSceneDpoSteps_MatchTheReference()
    {
        await Task.Yield();
        using var model = Loaded();
        var table = (model.Layers.OfType<AiDotNet.NeuralNetworks.Layers.BiasFreeLinearLayer<double>>().Skip(2).First()).Weights;
        var frozen = table.ToArray();
        Close(Number("loss"), model.Train(Sample(model)), "loss");
        Close(Number("loss_after"), model.EvaluateTrainingObjective(Sample(model)), "loss after the step", 1e-7);

        // A new optimizer state and reference model, as the second stage has.
        using var second = Create(constantRate: true);
        second.SetParameters(model.GetParameters());
        var sample = Preference(second);
        second.StartPostTraining();
        Close(Number("preference"), second.EvaluateTrainingObjective(sample), "SceneDPO", 1e-7);
        Close(Number("preference"), second.Train(sample), "SceneDPO of the step", 1e-7);
        Close(Number("preference_after"), second.EvaluateTrainingObjective(sample), "SceneDPO after the step", 1e-6);
        Assert.Equal(frozen, table.ToArray());
    }

    [Fact(Timeout = 600000)]
    public async Task Builder_TrainsBothStages_AndSavedAndClonedModelsAnswerTheSame()
    {
        await Task.Yield();
        var options = Small();
        options.LearningRate = 1e-2;
        options.WarmupSteps = 0;
        using var model = Create(options);
        double before = model.EvaluateTrainingObjective(Sample(model));
        var training = new SampleObjectiveTrainingOptions { Epochs = 6, ValidationFraction = 0, EarlyStoppingPatience = 0 };
        new AiModelBuilder<double, Tensor<double>, Tensor<double>>().ConfigureModel(model).ConfigureSampleObjectiveTraining(training).Build(new[] { Sample(model) });
        Assert.True(model.EvaluateTrainingObjective(Sample(model)) < before);
        var preference = Preference(model);
        double unsure = model.EvaluateTrainingObjective(preference);
        new AiModelBuilder<double, Tensor<double>, Tensor<double>>().ConfigureModel(model).ConfigureSampleObjectiveTraining(training).Build(new[] { preference });
        Assert.True(model.EvaluateTrainingObjective(preference) < unsure);

        double after = model.EvaluateTrainingObjective(Sample(model));
        using var loaded = Create();
        loaded.Deserialize(model.Serialize());
        using var clone = (LEOVL<double>)model.DeepCopy();
        string answer = model.Answer(new[] { Scene() }, Question);
        foreach (var copy in new[] { loaded, clone })
        {
            Assert.Equal(after, copy.EvaluateTrainingObjective(Sample(model)), 10);
            Assert.Equal(answer, copy.Answer(new[] { Scene() }, Question));
        }
    }

    [Fact]
    public void Points_TakeTheDepthAtTheirPatchsCenter()
    {
        using var model = Create();
        var features = new Tensor<double>(new[] { Width, 1, 2 });
        features[3, 0, 1] = 7;
        // Two patches of 3x3 pixels; the first has no depth at its center.
        var depth = new Tensor<double>(new[] { 3, 6 });
        depth[1, 4] = 2;
        var camera = new Tensor<double>(new[] { 3, 3 }, new Vector<double>(new double[] { 2, 0, 1, 0, 2, 1, 0, 0, 1 }));
        var pose = new Tensor<double>(new[] { 4, 4 }, new Vector<double>(new double[] { 1, 0, 0, 10, 0, 0, 1, 20, 0, -1, 0, 30, 0, 0, 0, 1 }));
        var points = model.Points(features, depth, camera, pose);
        Assert.Equal(new[] { 1, Width + 4 }, points.Shape.ToArray());
        // Pixel (4, 1) at depth 2 is (3, 0, 2) before the camera.
        Assert.Equal(new double[] { 0, 13, 22, 30 }, points.ToArray().Skip(Width));
        Assert.Equal(7, points[0, 3]);
    }

    [Fact]
    public void WhatItCannotDo_SaysSo()
    {
        using var model = Create();
        Assert.Throws<ArgumentException>(() => model.EncodeScene(new Tensor<double>(new[] { 5, 3 })));
        Assert.Throws<ArgumentException>(() => model.Refer(Scene(), new Vector<double>(new[] { 9.0, 9, 9 }), new Vector<double>(new[] { 1.0, 1, 1 })));
        Assert.Throws<ArgumentException>(() => model.Train(new LEOVLPreference<double>(Scene(), new Tensor<double>(new[] { 2, 2 }), Question, Reply, Bad)));
        Assert.Throws<ArgumentException>(() => model.Train(new LEOVLPreference<double>(Scene(), Scene("other"), Question, Reply, "")));
        var options = Small();
        options.DecoderDim = 31;
        Assert.Throws<ArgumentOutOfRangeException>(() => Create(options));
        options = Small();
        options.Tokenizer = null;
        using var mute = Create(options);
        Assert.Throws<InvalidOperationException>(() => mute.Answer(new[] { Scene() }, Question));
    }

    [Fact]
    public void Defaults_AreThePapers()
    {
        var o = new LEOVLOptions();
        Assert.Equal((0.2, 750), (o.VoxelSize, o.MaxSceneTokens));
        Assert.Equal((152064, 3584, 28, 28, 4, 18944), (o.VocabSize, o.DecoderDim, o.NumDecoderLayers, o.NumHeads, o.NumKeyValueHeads, o.FeedForwardDim));
        Assert.Equal((16, 16.0, 0.0), (o.LoraRank, o.LoraAlpha, o.LoraDropoutRate));
        Assert.Equal((3e-5, 0.05, 400, 5.0), (o.LearningRate, o.WeightDecay, o.WarmupSteps, o.MaxGradNorm));
        Assert.Equal((256, 5, 3.0), (o.MaxGenerationLength, o.BeamCount, o.RepetitionPenalty));
        // The paper counts 66 million trained parameters: LoRA on every projection, and the position and anchor embeddings.
        long d = o.DecoderDim, keys = d / o.NumHeads * o.NumKeyValueHeads;
        long lora = o.NumDecoderLayers * o.LoraRank * (2 * (d + d) + 2 * (d + keys) + 3 * (d + o.FeedForwardDim));
        Assert.Equal(66, Math.Round((lora + 2 * d * (d + 1) + 2 * (d / 2) + d) / 1e6));
    }
}
