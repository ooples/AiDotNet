using System;
using System.IO;
using System.Linq;
using AiDotNet.Enums;
using AiDotNet.ModelLoading;
using AiDotNet.Models.Results;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Generation;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.Helpers;
using AiDotNet.Tests.ModelFamilyTests.Base;
using AiDotNet.Tokenization.Algorithms;
using AiDotNet.Tokenization.Models;
using AiDotNet.VisionLanguage.Document;
using Xunit;

namespace AiDotNet.Tests.VisionLanguage;

public sealed class MPLUGDocOwlPaperTests
{
    private static NeuralNetworkArchitecture<double> Architecture(int width) => new(
        inputType: InputType.ThreeDimensional, taskType: NeuralNetworkTaskType.TextGeneration,
        inputHeight: 28, inputWidth: 28, inputDepth: 3, outputSize: width);

    private static MPLUGDocOwlOptions Settings(bool text = false) => new()
    {
        ImageSize = 28, VisionDim = 8, AbstractorDim = 8, DecoderDim = 8, NumHeads = 2,
        NumVisionLayers = 1, NumDecoderLayers = 1, NumAbstractorLayers = 1, VocabSize = text ? 102 : 32,
        Seed = 777, DropoutRate = 0, MaxOutputTokens = 3,
        Tokenizer = text ? CharacterTokenizer.CreateAscii(new SpecialTokens()) : null,
    };

    private static Tensor<double> Page() => new(
        Enumerable.Range(0, 3 * 28 * 28).Select(i => i % 256 / 255.0).ToArray(), new[] { 3, 28, 28 });

    private static AiModelResult<double, Tensor<double>, Tensor<double>> Inference(MPLUGDocOwl<double> model) =>
        new AiModelBuilder<double, Tensor<double>, Tensor<double>>().ConfigureModel(model).BuildForInference();

    // Parameter rule shared with tools/reference-data/mplug_docowl_reference.py. The independent
    // implementation recomputes the full sequence at each step, without a KV cache.
    private static double[] Parameter(string name, int[] shape)
    {
        int key = name.Select((c, i) => (i + 1) * c).Sum();
        double scale = name.Contains("norm") && name.EndsWith("weight", StringComparison.Ordinal) ? 1 : 0;
        return Enumerable.Range(0, shape.Aggregate(1, (n, d) => n * d))
            .Select(i => scale + ((i * i + 71 * i + key) % 509 - 254) / 1400.0).ToArray();
    }

    [Fact]
    public void PagePrefixAndThreeCachedSteps_MatchTransformersAndTheMplugAbstractor()
    {
        using var reference = new VisualChatReference("mplug_docowl_reference.json");
        var settings = Settings();
        using var model = new MPLUGDocOwl<double>(Architecture(32), settings);
        model.RequireNetwork().LoadWeights(TorchTensorSource.From(Parameter));
        var result = Inference(model);
        var image = Page();
        var visual = model.EncodeImage(image);
        Assert.Equal(new[] { 65, 8 }, visual.Shape.ToArray());
        VisualChatReference.Same(VisualChatReference.Values(reference.Fixture, "visual"), visual, "visual");
        var rows = model.ExtractText(image);
        Assert.Equal(new[] { 1, 3, 32 }, rows.Shape.ToArray());
        double[] expected = VisualChatReference.Values(reference.Fixture, "logits");
        VisualChatReference.Same(expected, rows, "greedy logits");
        var first = result.Predict(image);
        Assert.Equal(new[] { 1, 32 }, first.Shape.ToArray());
        VisualChatReference.Same(expected.Take(32).ToArray(), first, "facade first token");
        var blank = new Tensor<double>(new[] { 3, 28, 28 });
        Assert.False(first.ToArray().SequenceEqual(result.Predict(blank).ToArray()));
        Assert.Contains("Tokenizer", Assert.Throws<InvalidOperationException>(
            () => result.AnswerQuestion(image, "Title?")).Message);
    }

    [Fact]
    public void Facade_PromptAndExplicitRequestsUseTheSameTokenStream()
    {
        var settings = Settings(text: true);
        using var model = new MPLUGDocOwl<double>(Architecture(settings.VocabSize), settings);
        var result = Inference(model);
        var image = Page();
        var question = "Year?";
        var scores = model.AnswerDocumentQuestion(image, question);
        var answer = Assert.Single(result.AnswerQuestionAlternatives(image, question, 1));
        Assert.Equal(result.AnswerQuestion(image, question), answer.Text);
        Assert.Equal(scores.Shape[1], answer.TokenCount);
        for (int step = 0; step < answer.TokenCount; step++)
        {
            double[] row = scores.ToArray().Skip(step * settings.VocabSize).Take(settings.VocabSize).ToArray();
            Assert.Equal(Array.IndexOf(row, row.Max()), answer.Tokens[step].Id);
        }
        Assert.False(scores.ToArray().SequenceEqual(model.AnswerDocumentQuestion(image, "Date?").ToArray()));
        var another = new TextGenerationOptions { Sample = false, MaxNewTokens = 4, StopTokenIds = Array.Empty<int>() };
        Assert.Equal(4, Assert.Single(result.AnswerQuestionAlternatives(image, question, 1, another)).TokenCount);
        Assert.Equal(3, model.MaxGenerationLength);
    }

    internal static OptionSensitivityOutcome? CheckVisualOption(string option)
    {
        if (option is not (nameof(MPLUGDocOwlOptions.MaxOutputTokens) or nameof(MPLUGDocOwlOptions.MaxGenerationLength)
            or nameof(MPLUGDocOwlOptions.MaxSequenceLength) or nameof(MPLUGDocOwlOptions.MaxPages))) return null;
        var image = Page();
        var settings = Settings(text: true);
        const string question = "Read";
        int Count(int pages = 1)
        {
            using var model = new MPLUGDocOwl<double>(Architecture(settings.VocabSize), settings);
            var result = Inference(model);
            return Assert.Single(result.AnswerQuestionAlternatives(Enumerable.Repeat(image, pages).ToArray(), question, 1,
                new TextGenerationOptions { Sample = false, StopTokenIds = Array.Empty<int>() })).TokenCount;
        }

        if (option == nameof(settings.MaxGenerationLength))
        {
            settings.MaxOutputTokens = 4096;
            settings.MaxGenerationLength = 3;
        }
        Assert.Equal(3, Count());
        switch (option)
        {
            case nameof(settings.MaxPages):
                Assert.Contains("MaxPages", Assert.Throws<ArgumentException>(() => Count(2)).Message);
                settings.MaxPages = 2;
                Assert.Equal(3, Count(2));
                return OptionSensitivityOutcome.Sensitive;
            case nameof(settings.MaxOutputTokens):
                settings.MaxOutputTokens = 1;
                break;
            case nameof(settings.MaxGenerationLength):
                settings.MaxGenerationLength = 1;
                break;
            default:
                // One BOS, the two prompt spans, 65 visual rows, one available answer token.
                settings.MaxSequenceLength = 1 + "Human: ".Length + 65 + $"\nHuman: {question}\nAI: ".Length + 1;
                break;
        }
        Assert.Equal(1, Count());
        return OptionSensitivityOutcome.Sensitive;
    }

    [Fact]
    public void DefaultAndExplicitBudgets_AreObservableThroughTheBuilder()
    {
        foreach (string key in new[] { "MaxPages", "MaxSequenceLength", "MaxGenerationLength", "MaxOutputTokens" })
            Assert.Equal(OptionSensitivityOutcome.Sensitive, CheckVisualOption(key));
        var settings = Settings();
        settings.MaxGenerationLength = 2;
        Assert.Contains("disagree", Assert.Throws<ArgumentException>(
            () => new MPLUGDocOwl<double>(Architecture(32), settings)).Message);
        settings.MaxOutputTokens = 0;
        Assert.Throws<ArgumentOutOfRangeException>(() => new MPLUGDocOwl<double>(Architecture(32), settings));
    }

    [Fact]
    public void Onnx_OnlyTheSequenceAxisIsLimited_EmbeddingGraphsRemainRawPredictions()
    {
        using var fixture = new OnnxVisionLanguageFixture();
        var settings = Settings();
        settings.MaxOutputTokens = 1;
        string Graph(OnnxVisionLanguageFixture.OutputKind output, int width = 32) =>
            fixture.WriteEncoder(OnnxVisionLanguageFixture.EncoderKind.Image, embedding: width, image: 28, outputKind: output);
        var page = new Tensor<double>(Enumerable.Range(0, 3).SelectMany(c => Enumerable.Repeat(settings.ImageMean[c], 28 * 28))
            .ToArray(), new[] { 1, 3, 28, 28 });
        using var scores = new MPLUGDocOwl<double>(Architecture(32),
            Graph(OnnxVisionLanguageFixture.OutputKind.BatchedTokenFeatures), settings);
        var answer = scores.GenerateFromImage(page);
        Assert.Equal(new[] { 2, 1, 32 }, answer.Shape.ToArray());
        Assert.Equal(Enumerable.Range(1, 32).Concat(Enumerable.Range(65, 32)).Select(i => (double)i), answer.ToArray());
        Assert.Equal(new[] { 2, 2, 32 }, Inference(scores).Predict(page).Shape.ToArray());
        Assert.Throws<NotSupportedException>(() => scores.AnswerDocumentQuestion(page, "number?"));
        using var embedding = new MPLUGDocOwl<double>(Architecture(32),
            Graph(OnnxVisionLanguageFixture.OutputKind.FixedEmbedding), settings);
        Assert.Equal(new[] { 1, 32 }, Inference(embedding).Predict(page).Shape.ToArray());
        Assert.Throws<NotSupportedException>(() => embedding.ExtractText(page));
        using var wrong = new MPLUGDocOwl<double>(Architecture(32),
            Graph(OnnxVisionLanguageFixture.OutputKind.FirstTokenEmbedding, 16), settings);
        Assert.Throws<NotSupportedException>(() => wrong.GenerateFromImage(page));
    }

    [Fact]
    public void LearningRateAndDecoupledWeightDecay_ChangeTheFirstStep()
    {
        double[] Train(double rate, double decay)
        {
            var settings = Settings();
            settings.LearningRate = rate;
            settings.WeightDecay = decay;
            using var model = new MPLUGDocOwl<double>(Architecture(32), settings);
            var target = new Tensor<double>(Enumerable.Range(0, 32).Select(i => i == 3 ? 1.0 : 0.0).ToArray(), new[] { 1, 32 });
            model.Train(Page().Reshape(new[] { 1, 3, 28, 28 }), target);
            return Inference(model).Predict(Page()).ToArray();
        }

        var control = Train(1e-4, 0.01);
        Assert.Equal(control, Train(1e-4, 0.01));
        Assert.False(control.SequenceEqual(Train(2e-4, 0.01)));
        Assert.False(control.SequenceEqual(Train(1e-4, 0.02)));
    }

    [Fact]
    public void FittingFirstTokenScores_ChangesTheSameOutputUsedForGeneration()
    {
        var settings = Settings();
        using var model = new MPLUGDocOwl<double>(Architecture(32), settings);
        var page = Page();
        var batch = page.Reshape(new[] { 1, 3, 28, 28 });
        var before = model.Predict(batch).ToArray();
        var target = new Tensor<double>(Enumerable.Range(0, 32).Select(i => i == 3 ? 1.0 : 0.0).ToArray(), new[] { 1, 32 });
        model.Train(batch, target);
        var after = Inference(model).Predict(batch).ToArray();
        Assert.All(after, x => Assert.True(!double.IsInfinity(x) && !double.IsNaN(x)));
        Assert.False(before.SequenceEqual(after));
        VisualChatReference.Same(after, new Tensor<double>(model.GenerateFromImage(page).ToArray().Take(32).ToArray(), new[] { 1, 32 }),
            "trained first token");
    }

    [Fact]
    public void Facade_Clone_KeepsTokenizerAndDecoder()
    {
        var settings = Settings(text: true);
        using var model = new MPLUGDocOwl<double>(Architecture(settings.VocabSize), settings);
        var result = Inference(model);
        var page = Page();
        var expected = result.Predict(page).ToArray();
        var answer = result.AnswerQuestion(page, "Name?");
        var clone = Assert.IsType<AiModelResult<double, Tensor<double>, Tensor<double>>>(result.Clone());
        Assert.Equal(expected, clone.Predict(page).ToArray());
        Assert.Equal(answer, clone.AnswerQuestion(page, "Name?"));
    }

    [Fact]
    public void Facade_SaveLoad_KeepsTokenizerAndDecoder()
    {
        var settings = Settings(text: true);
        using var model = new MPLUGDocOwl<double>(Architecture(settings.VocabSize), settings);
        var result = Inference(model);
        var page = Page();
        var expected = result.Predict(page).ToArray();
        var answer = result.AnswerQuestion(page, "Name?");
        using var saved = new MemoryStream();
        result.SaveState(saved);
        saved.Position = 0;
        var different = Settings(text: true);
        different.Tokenizer = null;
        different.Seed = 41;
        using var target = new MPLUGDocOwl<double>(Architecture(different.VocabSize), different);
        var restored = Inference(target);
        restored.LoadState(saved);
        Assert.Equal(expected, restored.Predict(page).ToArray());
        Assert.Equal(answer, restored.AnswerQuestion(page, "Name?"));
    }
}
