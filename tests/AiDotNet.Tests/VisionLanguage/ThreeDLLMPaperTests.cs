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
using AiDotNet.Tokenization;
using AiDotNet.VisionLanguage;
using AiDotNet.VisionLanguage.ThreeD;
using Newtonsoft.Json.Linq;
using Xunit;

namespace AiDotNet.Tests.VisionLanguage;

/// <summary>3D-LLM against tools/reference-data/three_d_llm_reference.py, which follows the released code.</summary>
public class ThreeDLLMPaperTests
{
    private const int Features = 20;
    private const string Question = "Where is the Sofa (at <loc1>)?", Reply = "near <loc2> and me";
    private static readonly string[] Pieces = { "<pad>", "</s>", "<unk>" };

    private static readonly Lazy<JObject> Fixture = new(() =>
    {
        string relative = Path.Combine("VisionLanguage", "ReferenceData", "three_d_llm_reference.json");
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

    private static ThreeDLLMOptions Small() => new()
    {
        MaxPoints = 12, GridSize = 16, FeatureDim = Features, NumQueries = 4, QueryDim = 24, QueryLayers = 3, QueryHeads = 4, QueryFeedForwardDim = 32,
        QueryDropoutRate = 0, LocationTokens = 3, VocabSize = 101, DecoderDim = 32, KeyValueDim = 8, NumHeads = 4, FeedForwardDim = 48, NumEncoderLayers = 2,
        NumDecoderLayers = 2, DropoutRate = 0, MaxGenerationLength = 8, Tokenizer = new VisualChatReference.CharacterPieces(Pieces, "</s>"),
    };

    private static ThreeDLLM<double> Create(ThreeDLLMOptions? options = null, bool constantRate = false) => new(
        new NeuralNetworkArchitecture<double>(InputType.TwoDimensional, NeuralNetworkTaskType.TextGeneration, inputHeight: 9, inputWidth: 3 + Features, outputSize: 101),
        options ?? Small(),
        constantRate
            ? new AdamWOptimizer<double, Tensor<double>, Tensor<double>>(null, new AdamWOptimizerOptions<double, Tensor<double>, Tensor<double>>
                { InitialLearningRate = 1e-3, WeightDecay = 0.05, EnableGradientClipping = false, ExcludeBiasFromWeightDecay = true })
            : null);

    private static ThreeDLLM<double> Loaded()
    {
        var model = Create(constantRate: true);
        model.LoadTorchWeights(TorchTensorSource.From(GlammReferenceTests.Synthetic));
        return model;
    }

    private static Tensor<double> Room() => new(new[] { 9, 3 + Features }, new Vector<double>(Numbers("scene")));

    private static VisualConversation<double> Sample() => new(new[] { new VisualConversationTurn<double>(Question, Reply, new[] { Room() }) });

    private static void Close(double expected, double actual, string what, double tolerance = 1e-8) =>
        Assert.True(Math.Abs(expected - actual) <= tolerance * Math.Max(1, Math.Abs(expected)), $"{what}: {expected:R} and {actual:R}");

    [Fact(Timeout = 600000)]
    public async Task LossesAndTrainingStep_MatchTheReleasedCode()
    {
        await Task.Yield();
        using var model = Loaded();
        Close(Number("dialogue_loss"), model.EvaluateTrainingObjective(new VisualConversation<double>(new[]
        {
            new VisualConversationTurn<double>("Human: Hello! Robot: Hi. Human: What is this?", "a room", new[] { Room() }),
        })), "dialogue loss");
        Close(Number("loss"), model.Train(Sample()), "loss of the step");
        Close(Number("loss_after"), model.EvaluateTrainingObjective(Sample()), "loss after the step", 1e-7);
    }

    [Fact(Timeout = 600000)]
    public async Task Answers_MatchHuggingFacesGeneration()
    {
        await Task.Yield();
        using var model = Loaded();
        int[] Ids(TextGenerationOptions? options) => model.AnswerAlternatives(new[] { Room() }, Question, 1, options)[0].Tokens.Select(t => t.Id).ToArray();
        Assert.Equal(Numbers("greedy").Select(v => (int)v), Ids(null));
        Assert.Equal(Numbers("beams").Select(v => (int)v), Ids(new TextGenerationOptions { BeamCount = 3, RepetitionPenalty = 1.0, LengthPenalty = 1.0 }));
        double[] scores = Numbers("first_token");
        var first = model.AnswerAlternatives(new[] { Room() }, Question, 1, new TextGenerationOptions { MaxNewTokens = 1, RepetitionPenalty = 1.0 })[0].Tokens[0];
        double top = scores.Max(), total = scores.Sum(s => Math.Exp(s - top));
        Assert.Equal(Array.IndexOf(scores, top), first.Id);
        Close(-Math.Log(total), first.LogProbability, "score of the first token");
    }

    [Fact(Timeout = 600000)]
    public async Task Builder_Trains_AndSavedAndClonedModelsAnswerTheSame()
    {
        await Task.Yield();
        var options = Small();
        options.LearningRate = 5e-3;
        options.WarmupSteps = 0;
        using var model = Create(options);
        double before = model.EvaluateTrainingObjective(Sample());
        new AiModelBuilder<double, Tensor<double>, Tensor<double>>().ConfigureModel(model)
            .ConfigureSampleObjectiveTraining(new SampleObjectiveTrainingOptions { Epochs = 8, ValidationFraction = 0, EarlyStoppingPatience = 0 }).Build(new[] { Sample() });
        double after = model.EvaluateTrainingObjective(Sample());
        Assert.True(after < before);
        using var loaded = Create();
        loaded.Deserialize(model.Serialize());
        using var clone = (ThreeDLLM<double>)model.DeepCopy();
        string answer = model.Answer(new[] { Room() }, Question);
        foreach (var copy in new[] { loaded, clone })
        {
            Assert.Equal(after, copy.EvaluateTrainingObjective(Sample()), 10);
            Assert.Equal(answer, copy.Answer(new[] { Room() }, Question));
        }
    }

    [Fact(Timeout = 600000)]
    public async Task Dialogue_IsReadInTheReleasedFormat()
    {
        await Task.Yield();
        using var model = Loaded();
        // Every answer is scored after what was said before it, and every token counts the same.
        double Loss(params (string Question, string Answer)[] turns) => model.EvaluateTrainingObjective(new VisualConversation<double>(
            turns.Select((turn, i) => new VisualConversationTurn<double>(turn.Question, turn.Answer, i == 0 ? new[] { Room() } : null)).ToList()));
        double first = Loss(("Hello", "Hi")), second = Loss(("Human: Hello Robot: Hi Human: What is it", "a room"));
        Close((3 * first + 7 * second) / 10, Loss(("Hello", "Hi"), ("What is it", "a room")), "dialogue");
    }

    [Fact]
    public void Scene_ChecksWhatItIsGiven()
    {
        using var model = Create();
        var scene = model.Scene(new Tensor<double>(new[] { 5, 3 }), new Tensor<double>(new[] { 5, Features }));
        Assert.Equal(new[] { 5, 3 + Features }, scene.Shape.ToArray());
        Assert.Throws<ArgumentException>(() => model.Scene(new Tensor<double>(new[] { 5, 3 }), new Tensor<double>(new[] { 4, Features })));
        scene[0, 1] = 16;
        Assert.Throws<ArgumentException>(() => model.Answer(new[] { scene }, "What is it?"));
        Assert.Throws<ArgumentException>(() => model.Answer(new[] { new Tensor<double>(new[] { 5, 3 }) }, "What is it?"));
        Assert.Throws<NotSupportedException>(() => model.Answer(new[] { Room(), Room() }, "What is it?"));
    }

    [Theory]
    [InlineData("Where is it? (The <loc7> one!)  ", 50, "where is it? the <loc7> one")]
    [InlineData("One two three four", 2, "one two")]
    public void Questions_AreCleanedLikeBlips(string given, int words, string expected) => Assert.Equal(expected, ThreeDLLM<double>.CleanQuestion(given, words));

    [Fact]
    public void AddedTokens_AreFoundLongestFirst()
    {
        var tokenizer = new ExtendedTokenizer(new VisualChatReference.CharacterPieces(Pieces, "</s>"), Enumerable.Range(0, 32768).Select(i => $"<loc{i}>").ToList(), 98);
        var ids = tokenizer.Encode("a<loc12><loc1>2<loc", new AiDotNet.Tokenization.Models.EncodingOptions { AddSpecialTokens = false }).TokenIds;
        Assert.Equal(new[] { 68, 110, 99, 21, 31, 79, 82, 70 }, ids);
        Assert.Equal("a<loc12><loc1>2<loc", tokenizer.Decode(ids));
    }

    [Fact]
    public void Defaults_AreThePublishedModel()
    {
        var o = new ThreeDLLMOptions();
        Assert.Equal((5000, 256, 0.01, 1408, 32), (o.MaxPoints, o.GridSize, o.PositionScale, o.FeatureDim, o.NumQueries));
        Assert.Equal((32768, 32100 + 32768, 2048, 64, 32, 5120, 24), (o.LocationTokens, o.VocabSize, o.DecoderDim, o.KeyValueDim, o.NumHeads, o.FeedForwardDim, o.NumEncoderLayers));
        Assert.Equal((24, 50, 400, 300), (o.NumDecoderLayers, o.MaxQuestionWords, o.MaxQuestionTokens, o.MaxAnswerTokens));
        Assert.Equal((1e-5, 0.05, 1000, 0.0), (o.LearningRate, o.WeightDecay, o.WarmupSteps, o.MaxGradNorm));
        Assert.Equal((50, 1.5, 1), (o.MaxGenerationLength, o.RepetitionPenalty, o.BeamCount));
    }
}
