using System;
using System.IO;
using System.Linq;
using AiDotNet.Enums;
using AiDotNet.ModelLoading;
using AiDotNet.ModelLoading.Pretrained;
using Newtonsoft.Json.Linq;
using AiDotNet.Models.Results;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Generation;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.Helpers;
using AiDotNet.Tests.ModelFamilyTests.Base;
using AiDotNet.Tokenization.Algorithms;
using AiDotNet.Tokenization.Models;
using AiDotNet.VisionLanguage.Document;
using Xunit;

namespace AiDotNet.Tests.VisionLanguage;

public sealed class UReaderPaperTests
{
    private static NeuralNetworkArchitecture<double> Architecture(int width) => new(
        inputType: InputType.ThreeDimensional, taskType: NeuralNetworkTaskType.TextGeneration,
        inputHeight: 28, inputWidth: 28, inputDepth: 3, outputSize: width);

    private static UReaderOptions Settings(bool text = false) => new()
    {
        ImageSize = 28, VisionDim = 8, AbstractorDim = 8, DecoderDim = 8, NumHeads = 2,
        NumVisionLayers = 1, NumDecoderLayers = 1, NumAbstractorLayers = 1, VocabSize = text ? 102 : 32,
        Seed = 777, MaxOutputTokens = 3,
        Tokenizer = text ? CharacterTokenizer.CreateAscii(new SpecialTokens()) : null,
    };

    private static Tensor<double> Page(int h = 37, int w = 73) => new(
        Enumerable.Range(0, 3 * h * w).Select(i => i % 256 / 255.0).ToArray(), new[] { 3, h, w });

    private static AiModelResult<double, Tensor<double>, Tensor<double>> Inference(UReader<double> model) =>
        new AiModelBuilder<double, Tensor<double>, Tensor<double>>().ConfigureModel(model).BuildForInference();

    [Fact]
    public void ReleasedAnchorsAndOverview_MatchTheProcessorIncludingPortraitAndLargePages()
    {
        using var reference = new VisualChatReference("ureader_reference.json");
        double[] grids = VisualChatReference.Values(reference.Fixture, "grids");
        for (int i = 0; i < grids.Length; i += 4)
            Assert.Equal(((int)grids[i + 2], (int)grids[i + 3]), UReaderGrid.Select((int)grids[i], (int)grids[i + 1], 28));

        var defaults = new UReaderOptions();
        Assert.Equal(224, defaults.ImageSize);
        Assert.Equal(2048, defaults.MaxSequenceLength);
        Assert.Equal(2816, defaults.IntermediateWidth);
        var settings = Settings();
        using var model = new UReader<double>(Architecture(32), settings);
        settings.EnableShapeAdaptiveCropping = false;
        using var single = new UReader<double>(Architecture(32), settings);
        var square = Page(28, 28);
        var pair = model.EncodeImage(square);
        Assert.Equal(new[] { 130, 8 }, pair.Shape.ToArray());
        var origin = single.EncodeImage(square);
        Assert.Equal(new[] { 65, 8 }, origin.Shape.ToArray());
        // A 1x1 grid still includes the origin crop after the separately positioned overview.
        Assert.Equal(pair.ToArray().Skip(65 * 8), origin.ToArray());
        Assert.False(pair.ToArray().Take(64 * 8).SequenceEqual(origin.ToArray().Take(64 * 8)));
        Assert.False(Inference(model).Predict(square).ToArray().SequenceEqual(Inference(single).Predict(square).ToArray()));
    }

    [Fact]
    public void PositionedCropsAndCachedGeneration_MatchPillowPyTorchAndTransformers()
    {
        using var reference = new VisualChatReference("ureader_reference.json");
        using var model = new UReader<double>(Architecture(32), Settings());
        model.RequireNetwork().LoadWeights(TorchTensorSource.From(MPLUGDocOwlPaperTests.Parameter));
        var input = Page();
        var visual = model.EncodeImage(input);
        Assert.Equal(new[] { 195, 8 }, visual.Shape.ToArray());
        VisualChatReference.Same(VisualChatReference.Values(reference.Fixture, "visual"), visual, "overview, left, right");
        var rows = model.ExtractText(input);
        Assert.Equal(new[] { 1, 3, 32 }, rows.Shape.ToArray());
        double[] expected = VisualChatReference.Values(reference.Fixture, "logits");
        VisualChatReference.Same(expected, rows, "cached logits");
        VisualChatReference.Same(expected.Take(32).ToArray(), Inference(model).Predict(input), "facade first token");
    }

    [Fact]
    public void Builder_RecognizesBothPositionTablesAndChecksTheRotaryBuffers()
    {
        using var fixture = MPLUGDocOwlPaperTests.Checkpoint();
        using var reference = new VisualChatReference("ureader_reference.json");
        var state = (JObject)fixture.Fixture["state"]!;
        var shapes = (JObject)fixture.Fixture["shapes"]!;
        const string row = "abstractor.cut_patch_embedding_h.weight", column = "abstractor.cut_patch_embedding_w.weight";
        const string frequencies = "language_model.model.layers.0.self_attn.rotary_emb.inv_freq";
        static AiModelResult<double, Tensor<double>, Tensor<double>> Read(PretrainedSource source) =>
            new AiModelBuilder<double, Tensor<double>, Tensor<double>>().ConfigureModel(source).BuildForInference();

        Assert.Throws<InvalidDataException>(() => Read(fixture.Checkpoint().WithArchitecture("UReader")));
        foreach (string key in new[] { row, column })
        {
            shapes[key] = new JArray(15, 8);
            state[key] = new JArray(MPLUGDocOwlPaperTests.Parameter(key, new[] { 15, 8 }));
        }
        foreach (string missing in new[] { row, column })
            Assert.Contains(missing, Assert.Throws<InvalidDataException>(() =>
                Read(fixture.Checkpoint(rename: key => key == missing ? null : key))).Message);

        var expected = VisualChatReference.Values(reference.Fixture, "pretrained");
        VisualChatReference.Same(expected, Read(fixture.Checkpoint()).Predict(Page()), "automatic UReader");
        shapes[frequencies] = new JArray(2);
        state[frequencies] = new JArray(1.0, 0.01);
        var source = fixture.Checkpoint().WithArchitecture("UReader");
        var result = Read(source);
        VisualChatReference.Same(expected, result.Predict(Page()), "explicit UReader");
        Assert.Equal(result.Predict(Page()).ToArray(), result.Clone().Predict(Page()).ToArray());

        var reader = Read(source.WithTokenizer(MPLUGDocOwlPaperTests.CompanionTokenizer(source)));
        var answer = Assert.Single(reader.AnswerQuestionAlternatives(Page(), "Date?", 1,
            new TextGenerationOptions { MaxNewTokens = 2, StopTokenIds = Array.Empty<int>() }));
        Assert.Equal(2, answer.TokenCount);

        state[frequencies] = new JArray(1.0, 0.2);
        Assert.Contains(frequencies, Assert.Throws<InvalidDataException>(() => Read(fixture.Checkpoint())).Message);
        state.Remove(frequencies);
        shapes.Remove(frequencies);
        shapes[column] = new JArray(8, 15);
        Assert.Contains(column, Assert.Throws<InvalidDataException>(() => Read(fixture.Checkpoint())).Message);
    }

    internal static OptionSensitivityOutcome? CheckVisualOption(string option)
    {
        if (option is not (nameof(UReaderOptions.MaxOutputTokens) or nameof(UReaderOptions.MaxGenerationLength)
            or nameof(UReaderOptions.MaxSequenceLength) or nameof(UReaderOptions.MaxPages))) return null;
        var image = Page();
        var settings = Settings(text: true);
        const string question = "Read";
        int Count(int pages = 1)
        {
            using var model = new UReader<double>(Architecture(settings.VocabSize), settings);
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
                // One BOS, the two prompt spans, 195 visual rows, one available answer token.
                settings.MaxSequenceLength = 1 + "Human: ".Length + 195 + $"\nHuman: {question}\nAI: ".Length + 1;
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
        settings.MaxSequenceLength = 131;
        Assert.Contains("MaxSequenceLength", Assert.Throws<ArgumentException>(
            () => new UReader<double>(Architecture(32), settings)).Message);
        settings.MaxSequenceLength = 132;
        using var minimal = new UReader<double>(Architecture(32), settings);
        Assert.Equal(1, minimal.ExtractText(Page(28, 28)).Shape[1]);
        Assert.Throws<ArgumentException>(() => minimal.ExtractText(Page()));
        settings.MaxGenerationLength = 2;
        Assert.Contains("disagree", Assert.Throws<ArgumentException>(
            () => new UReader<double>(Architecture(32), settings)).Message);
        settings.MaxOutputTokens = 0;
        Assert.Throws<ArgumentOutOfRangeException>(() => new UReader<double>(Architecture(32), settings));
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
        using var scores = new UReader<double>(Architecture(32),
            Graph(OnnxVisionLanguageFixture.OutputKind.BatchedTokenFeatures), settings);
        var answer = scores.GenerateFromImage(page);
        Assert.Equal(new[] { 2, 1, 32 }, answer.Shape.ToArray());
        Assert.Equal(Enumerable.Range(1, 32).Concat(Enumerable.Range(65, 32)).Select(i => (double)i), answer.ToArray());
        Assert.Equal(new[] { 2, 2, 32 }, Inference(scores).Predict(page).Shape.ToArray());
        Assert.Throws<NotSupportedException>(() => scores.AnswerDocumentQuestion(page, "number?"));
        using var embedding = new UReader<double>(Architecture(32),
            Graph(OnnxVisionLanguageFixture.OutputKind.FixedEmbedding), settings);
        Assert.Equal(new[] { 1, 32 }, Inference(embedding).Predict(page).Shape.ToArray());
        Assert.Throws<NotSupportedException>(() => embedding.ExtractText(page));
        using var wrong = new UReader<double>(Architecture(32),
            Graph(OnnxVisionLanguageFixture.OutputKind.FirstTokenEmbedding, 16), settings);
        Assert.Throws<NotSupportedException>(() => wrong.GenerateFromImage(page));
    }

    [Fact]
    public void FirstAnswerToken_LossGradientsAndAdamWUpdateMatchPyTorch()
    {
        using var reference = new VisualChatReference("ureader_reference.json");
        var settings = Settings();
        using var model = new UReader<double>(Architecture(32), settings);
        model.RequireNetwork().LoadWeights(TorchTensorSource.From(MPLUGDocOwlPaperTests.Parameter));
        var input = Page().Reshape(new[] { 1, 3, 37, 73 });
        var target = new Tensor<double>(Enumerable.Range(0, 32).Select(i => i == 3 ? 1.0 : 0.0).ToArray(), new[] { 1, 32 });
        var expected = Assert.Single(VisualChatReference.Values(reference.Fixture, "loss"));
        void CheckVector(string name, double[] actual) =>
            VisualChatReference.Same(VisualChatReference.Values(reference.Fixture, name),
                new Tensor<double>(actual, new[] { actual.Length }), name);

        CheckVector("gradients", model.ComputeGradients(input, target).ToArray());
        Assert.InRange(Math.Abs(expected - model.GetLastLoss()), 0, 1e-10);
        model.Train(input, target);
        Assert.InRange(Math.Abs(expected - model.GetLastLoss()), 0, 1e-10);
        CheckVector("updated", model.GetParameters().ToArray());
        var result = Inference(model);
        CheckVector("trained", result.Predict(input).ToArray());
        CheckVector("trained", result.Clone().Predict(input).ToArray());
    }

    [Fact]
    public void FittingFirstTokenScores_ChangesTheSameOutputUsedForGeneration()
    {
        var settings = Settings();
        settings.WeightDecay = 0;
        using var model = new UReader<double>(Architecture(32), settings);
        var page = Page(28, 28);
        var batch = page.Reshape(new[] { 1, 3, 28, 28 });
        // Only rows 0 and 11 of each table are part of this 1x1 page. With no decay the
        // other rows must remain untouched, even though both tables share the decoder loss.
        var positions = model.LayersReadOnly.OfType<BiasFreeLinearLayer<double>>()
            .Where(layer => layer.Weights.Length == 15 * 8).ToArray();
        Assert.Equal(2, positions.Length);
        var initial = positions.Select(layer => layer.Weights.ToArray()).ToArray();
        var before = model.Predict(batch).ToArray();
        var target = new Tensor<double>(Enumerable.Range(0, 32).Select(i => i == 3 ? 1.0 : 0.0).ToArray(), new[] { 1, 32 });
        model.Train(batch, target);
        for (int index = 0; index < positions.Length; index++)
        {
            var updated = positions[index].Weights.ToArray();
            for (int row = 0; row < 15; row++)
            {
                bool changed = !initial[index].Skip(8 * row).Take(8).SequenceEqual(updated.Skip(8 * row).Take(8));
                Assert.Equal(row is 0 or 11, changed);
            }
        }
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
        using var model = new UReader<double>(Architecture(settings.VocabSize), settings);
        var result = Inference(model);
        var page = Page();
        var expected = result.Predict(page).ToArray();
        var answer = result.AnswerQuestion(page, "Name?");
        Assert.False(expected.SequenceEqual(model.AnswerDocumentQuestion(page, "Name?").ToArray().Take(settings.VocabSize)));
        Assert.Equal(3, Assert.Single(result.AnswerQuestionAlternatives(page, "Name?", 1,
            new TextGenerationOptions { MaxNewTokens = 3, StopTokenIds = Array.Empty<int>() })).TokenCount);
        var clone = Assert.IsType<AiModelResult<double, Tensor<double>, Tensor<double>>>(result.Clone());
        Assert.Equal(expected, clone.Predict(page).ToArray());
        Assert.Equal(answer, clone.AnswerQuestion(page, "Name?"));
    }

    [Fact]
    public void Facade_SaveLoad_KeepsTokenizerAndDecoder()
    {
        var settings = Settings(text: true);
        using var model = new UReader<double>(Architecture(settings.VocabSize), settings);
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
        using var target = new UReader<double>(Architecture(different.VocabSize), different);
        var restored = Inference(target);
        restored.LoadState(saved);
        Assert.Equal(expected, restored.Predict(page).ToArray());
        Assert.Equal(answer, restored.AnswerQuestion(page, "Name?"));
    }
}
