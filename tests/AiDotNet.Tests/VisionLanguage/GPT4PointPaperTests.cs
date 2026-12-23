using System;
using System.Collections.Generic;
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

/// <summary>GPT4Point against tools/reference-data/gpt4point_reference.py, which follows the released code.</summary>
public class GPT4PointPaperTests
{
    private const int Points = 40;
    private static readonly string[] OptPieces = { "<s>", "<pad>", "</s>", "<unk>", "\n" }, BertPieces = { "[PAD]", "[UNK]", "[CLS]", "[SEP]" };
    private static readonly string[] Captions = { "a red chair", "two old lamps", "a boat" };

    private static readonly Lazy<JObject> Fixture = new(() =>
    {
        string relative = Path.Combine("VisionLanguage", "ReferenceData", "gpt4point_reference.json");
        string path = Path.Combine(AppContext.BaseDirectory, relative);
        if (!File.Exists(path))
        {
            var dir = new DirectoryInfo(AppContext.BaseDirectory);
            while (dir is not null && !File.Exists(Path.Combine(dir.FullName, "tests", "AiDotNet.Tests", relative))) dir = dir.Parent;
            path = Path.Combine(dir?.FullName ?? throw new FileNotFoundException(relative), "tests", "AiDotNet.Tests", relative);
        }
        return JObject.Parse(File.ReadAllText(path));
    });

    private static double Number(string name) => (double?)Fixture.Value.SelectToken(name) ?? throw new InvalidDataException(name);

    private static double[] Numbers(string name) => (Fixture.Value.SelectToken(name) ?? throw new InvalidDataException(name)).Select(v => (double)v).ToArray();

    private static GPT4PointOptions Small(GPT4PointStage stage) => new()
    {
        Stage = stage, PointGroups = 6, PointGroupSize = 4, PointGroupDim = 16, PointEncoderDim = 24, PointEncoderLayers = 2, PointEncoderHeads = 2,
        FeatureDim = 20, NumQueries = 4, QueryDim = 24, QueryLayers = 3, QueryHeads = 4, QueryFeedForwardDim = 32, QueryDropoutRate = 0,
        TextVocabSize = BertPieces.Length + 96, EmbeddingDim = 12, VocabSize = OptPieces.Length + 95, DecoderDim = 32, NumDecoderLayers = 2, NumHeads = 4,
        FeedForwardDim = 48, MaxSequenceLength = 128, DropoutRate = 0, MaxGenerationLength = 6, MinGenerationLength = 2, BeamCount = 2,
        Tokenizer = stage == GPT4PointStage.Alignment
            ? new VisualChatReference.CharacterPieces(BertPieces, "[SEP]") : new VisualChatReference.CharacterPieces(OptPieces, "</s>"),
    };

    private static GPT4Point<double> Create(GPT4PointStage stage, GPT4PointOptions? options = null, bool constantRate = false) => new(
        new NeuralNetworkArchitecture<double>(InputType.TwoDimensional, NeuralNetworkTaskType.TextGeneration, inputHeight: Points, inputWidth: 6, outputSize: 100),
        options ?? Small(stage),
        constantRate
            ? new AdamWOptimizer<double, Tensor<double>, Tensor<double>>(null, new AdamWOptimizerOptions<double, Tensor<double>, Tensor<double>>
                { InitialLearningRate = 1e-3, WeightDecay = 0.05, EnableGradientClipping = false, ExcludeBiasFromWeightDecay = true })
            : null);

    private static GPT4Point<double> Loaded(GPT4PointStage stage)
    {
        var model = Create(stage, constantRate: true);
        model.LoadTorchWeights(TorchTensorSource.From((name, shape) =>
        {
            if (name == "temp") return new[] { 0.07 };
            // The reference module's names, whose encoder is a part of the whole.
            var values = GlammReferenceTests.Synthetic(name, shape);
            return name.EndsWith("running_var", StringComparison.Ordinal) ? values.Select(v => Math.Abs(v) + 0.5).ToArray() : values;
        }));
        // The reference's wrong clouds, then its wrong texts.
        int drawn = 0;
        model.DrawNegative = _ => new[] { 1, 2, 0, 2, 0, 1 }[drawn++ % 6];
        return model;
    }

    private static Tensor<double> Cloud(int index) => new(new[] { Points, 6 }, new Vector<double>(EastReferenceTests.Uniforms($"cloud{index}", Points * 6)));

    private static VisualConversation<double> Sample(string question, string answer) =>
        new(new[] { new VisualConversationTurn<double>(question, answer, new[] { Cloud(0) }) });

    private static PointTextBatch<double> Batch() => new(new[] { Cloud(0), Cloud(1), Cloud(2) }, Captions);

    private static void Close(double expected, double actual, string what, double tolerance = 1e-8) =>
        Assert.True(Math.Abs(expected - actual) <= tolerance * Math.Max(1, Math.Abs(expected)), $"{what}: {expected:R} and {actual:R}");

    private static void Close(double[] expected, IReadOnlyList<double> actual, string what)
    {
        Assert.Equal(expected.Length, actual.Count);
        for (int i = 0; i < expected.Length; i++) Close(expected[i], actual[i], $"{what} {i}");
    }

    [Fact(Timeout = 600000)]
    public async Task Understanding_MatchesTheReleasedCode()
    {
        await Task.Yield();
        using var model = Loaded(GPT4PointStage.Understanding);
        Close(Number("understanding.caption_loss"), model.EvaluateTrainingObjective(Sample("", "A red chair!")), "caption loss");
        Close(Number("understanding.answer_loss"), model.EvaluateTrainingObjective(Sample("Is it red?", "Yes it is")), "answer loss");
        double[] scores = Numbers("understanding.first_token");
        var first = model.AnswerAlternatives(new[] { Cloud(0) }, "a 3D point cloud of", 1,
            new TextGenerationOptions { MaxNewTokens = 1, MinNewTokens = 0, BeamCount = 1, Sample = false })[0].Tokens[0];
        Assert.Equal(Array.IndexOf(scores, scores.Max()), first.Id);
        Close(scores.Max(), first.LogProbability, "score");

        Close(Number("understanding.caption_loss"), model.Train(Sample("", "a red chair")), "loss of the step");
        Close(Number("understanding.loss_after"), model.EvaluateTrainingObjective(Sample("", "a red chair")), "loss after the step", 1e-7);
    }

    [Fact(Timeout = 600000)]
    public async Task Alignment_MatchesTheReleasedCode()
    {
        await Task.Yield();
        using var model = Loaded(GPT4PointStage.Alignment);
        Close(Numbers("alignment.points"), model.EmbedPoints(Cloud(0)).ToArray(), "point embeddings");
        Close(Numbers("alignment.text"), model.EmbedText(Captions[0]).ToArray(), "text embedding");
        double[] matches = Numbers("alignment.match"), similarity = Numbers("alignment.similarity");
        for (int i = 0; i < 3; i++) Close(matches[i], model.MatchProbability(Cloud(i), Captions[i]), "match");
        var found = model.RetrieveTexts(Cloud(0), Captions, candidates: 2);
        Assert.Equal(Enumerable.Range(0, 3).OrderByDescending(i => similarity[i]).Take(2).OrderBy(i => i), found.Select(f => f.Index).OrderBy(i => i));
        Assert.True(found[0].Probability >= found[1].Probability);
        Assert.Equal(3, model.RetrievePoints(Captions[0], new[] { Cloud(0), Cloud(1), Cloud(2) }, candidates: 128).Count);
        Assert.Equal(1, model.Classify(Cloud(0), new[] { "chair", "boat" }).Sum(), 12);

        Close(Number("alignment.loss"), model.EvaluateTrainingObjective(Batch()), "loss");
        Close(Number("alignment.loss"), model.Train(Batch()), "loss of the step");
        Close(Number("alignment.loss_after"), model.EvaluateTrainingObjective(Batch()), "loss after the step", 1e-7);
    }

    [Fact(Timeout = 600000)]
    public async Task Builder_TrainsBothStages_AndSavedAndClonedModelsAnswerTheSame()
    {
        await Task.Yield();
        var training = new SampleObjectiveTrainingOptions { Epochs = 8, ValidationFraction = 0, EarlyStoppingPatience = 0 };
        GPT4PointOptions Fast(GPT4PointStage stage)
        {
            var options = Small(stage);
            options.LearningRate = 5e-3;
            options.WarmupSteps = 0;
            return options;
        }
        using var aligned = Create(GPT4PointStage.Alignment, Fast(GPT4PointStage.Alignment));
        aligned.DrawNegative = weights => Array.IndexOf(weights, weights.Max());
        double before = aligned.EvaluateTrainingObjective(Batch());
        new AiModelBuilder<double, Tensor<double>, Tensor<double>>().ConfigureModel(aligned).ConfigureSampleObjectiveTraining(training).Build(new[] { Batch() });
        Assert.True(aligned.EvaluateTrainingObjective(Batch()) < before);
        using (var copy = Create(GPT4PointStage.Alignment))
        {
            copy.Deserialize(aligned.Serialize());
            Assert.Equal(aligned.EmbedText("a boat").ToArray(), copy.EmbedText("a boat").ToArray());
        }

        using var model = Create(GPT4PointStage.Understanding, Fast(GPT4PointStage.Understanding));
        model.LoadAlignment(aligned);
        var sample = Sample("", "a red chair");
        before = model.EvaluateTrainingObjective(sample);
        new AiModelBuilder<double, Tensor<double>, Tensor<double>>().ConfigureModel(model).ConfigureSampleObjectiveTraining(training).Build(new[] { sample });
        double after = model.EvaluateTrainingObjective(sample);
        Assert.True(after < before);
        using var loaded = Create(GPT4PointStage.Understanding);
        loaded.Deserialize(model.Serialize());
        using var clone = (GPT4Point<double>)model.DeepCopy();
        string caption = model.Caption(Cloud(0));
        foreach (var copy in new[] { loaded, clone })
        {
            Assert.Equal(after, copy.EvaluateTrainingObjective(sample), 10);
            Assert.Equal(caption, copy.Caption(Cloud(0)));
        }
    }

    [Fact]
    public void Color_IsReadOnlyWhenAskedFor()
    {
        var gray = Cloud(0);
        for (int i = 0; i < Points; i++) for (int c = 3; c < 6; c++) gray[i, c] = 0.5;
        foreach (bool color in new[] { false, true })
        {
            var options = Small(GPT4PointStage.Alignment);
            options.EncodeColor = color;
            using var model = Create(GPT4PointStage.Alignment, options);
            Assert.Equal(color, !model.EmbedPoints(Cloud(0)).ToArray().SequenceEqual(model.EmbedPoints(gray).ToArray()));
        }
    }

    [Fact]
    public void EachStage_SaysWhatItCannotDo()
    {
        using var writes = Create(GPT4PointStage.Understanding);
        using var compares = Create(GPT4PointStage.Alignment);
        Assert.Throws<NotSupportedException>(() => writes.EmbedText("a chair"));
        Assert.Throws<NotSupportedException>(() => writes.Train(Batch()));
        Assert.Throws<NotSupportedException>(() => compares.Caption(Cloud(0)));
        Assert.Throws<NotSupportedException>(() => compares.Train(Sample("", "a chair")));
        Assert.Throws<NotSupportedException>(() => compares.LoadAlignment(writes));
        Assert.Throws<ArgumentException>(() => compares.Train(new PointTextBatch<double>(new[] { Cloud(0) }, new[] { "a chair" })));
        Assert.Throws<ArgumentException>(() => writes.Caption(new Tensor<double>(new[] { 3, 6 })));
        Assert.Throws<ArgumentException>(() => writes.Caption(new Tensor<double>(new[] { Points, 3 })));
        var options = Small(GPT4PointStage.Understanding);
        options.NumQueries = 0;
        Assert.Throws<ArgumentOutOfRangeException>(() => Create(GPT4PointStage.Understanding, options));
    }

    [Theory]
    [InlineData("A Red, chair!  (old)", "a red, chair old")]
    [InlineData("  Two lamps.\n", "two lamps")]
    public void Captions_AreCleanedLikeBlips(string given, string expected) => Assert.Equal(expected, GPT4Point<double>.CleanCaption(given));

    [Fact]
    public void Defaults_AreTheReleasedConfigurations()
    {
        var o = new GPT4PointOptions();
        Assert.Equal((8192, 512, 32, 256, 384, 12, 6), (o.MaxPoints, o.PointGroups, o.PointGroupSize, o.PointGroupDim, o.PointEncoderDim, o.PointEncoderLayers, o.PointEncoderHeads));
        Assert.Equal((1408, 32, 768, 12, 12, 3072, 2), (o.FeatureDim, o.NumQueries, o.QueryDim, o.QueryLayers, o.QueryHeads, o.QueryFeedForwardDim, o.CrossAttentionFrequency));
        Assert.Equal((50272, 2560, 32, 32, 10240, 2048), (o.VocabSize, o.DecoderDim, o.NumDecoderLayers, o.NumHeads, o.FeedForwardDim, o.MaxSequenceLength));
        Assert.Equal((1e-4, 0.05, 0.0, 32), (o.LearningRate, o.WeightDecay, o.MaxGradNorm, o.MaxTextLength));
        Assert.Equal((30, 8, 5), (o.MaxGenerationLength, o.MinGenerationLength, o.BeamCount));
        Assert.Equal((GPT4PointStage.Understanding, false), (o.Stage, o.EncodeColor));
    }
}
