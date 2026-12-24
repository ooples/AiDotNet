using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.Agentic.Models;
using AiDotNet.Enums;
using AiDotNet.ModelLoading.Pretrained;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Generation;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;
using AiDotNet.Tokenization.Interfaces;
using AiDotNet.VisionLanguage.Document;
using Newtonsoft.Json.Linq;
using Xunit;
using ChatMessage = AiDotNet.Agentic.Models.ChatMessage;

namespace AiDotNet.Tests.VisionLanguage;

/// <summary>
/// GOT-OCR2 against Hugging Face's network and image processor (tools/reference-data/got_ocr2_reference.py): resized and cut
/// images, image tokens, scores, a training step, and the text read from a page, a region, squares and several pages.
/// </summary>
public sealed class GOTOCR2PaperTests : IDisposable
{
    private static readonly string[] Pieces = { "<|endoftext|>", "<|im_start|>", "<|im_end|>", "<img>", "</img>", "<imgpad>", "\n" };
    private readonly VisualChatReference _reference = new("got_ocr2_reference.json");

    public void Dispose() => _reference.Dispose();

    private static VisualChatReference.CharacterPieces Characters() => new(Pieces, "<|im_end|>", "<|im_start|>", "<img>", "</img>", "<imgpad>");

    internal static OptionSensitivityOutcome? CheckVisualOption(string option)
    {
        if (option == nameof(GOTOCR2Options.GlobalAttentionEvery))
        {
            // A two-block encoder can only use an interval of two. With four blocks, moving
            // from every second to every third block replaces one global attention block
            // with a windowed one and shortens both trainable relative-position tables.
            var settings = Small();
            using var everySecond = Create(settings);
            using var everyThird = Create(new GOTOCR2Options(settings) { GlobalAttentionEvery = 3 });
            int grid = settings.ImageSize / settings.PatchSize;
            int headWidth = settings.VisionDim / settings.NumHeads;
            int saved = 2 * (2 * grid - 2 * settings.WindowSize) * headWidth;
            Assert.Equal(saved, everySecond.GetParameters().Length - everyThird.GetParameters().Length);
            return OptionSensitivityOutcome.Sensitive;
        }

        if (option is nameof(GOTOCR2Options.MaxPages) or nameof(GOTOCR2Options.MaxOutputTokens))
        {
            CheckDocumentLimit(option);
            return OptionSensitivityOutcome.Sensitive;
        }

        if (option != nameof(GOTOCR2Options.FormatOutput))
            return VisualChatReference.CheckChatOption(option, Small(tokenizer: Characters()), Create);

        // Check what actually enters the tokenizer. A bare image without a tokenizer
        // intentionally contributes only its visual tokens.
        foreach (bool formatted in new[] { false, true })
        {
            var tokenizer = Characters();
            var settings = Small(tokenizer: tokenizer);
            settings.FormatOutput = formatted;
            using var model = Create(settings);
            model.Predict(new Tensor<double>(new[] { 3, 30, 44 }));
            Assert.Contains(formatted ? "OCR with format: " : "OCR: ", Assert.Single(tokenizer.Texts));
        }
        return OptionSensitivityOutcome.Sensitive;
    }

    // First-token scores cannot show how long a response is or how many pages can be
    // read together. Hold the model and inputs fixed, vary just one limit and generate.
    private static void CheckDocumentLimit(string option)
    {
        var page = new Tensor<double>(new[] { 3, 30, 44 });
        var pair = new[] { page, page };
        var settings = Small(tokenizer: Characters());
        settings.Seed = 71;
        settings.MaxGenerationLength = new GOTOCR2Options().MaxGenerationLength;
        settings.MaxOutputTokens = 2;
        settings.MaxPages = 2;
        var decoding = new TextGenerationOptions { StopTokenIds = Array.Empty<int>(), Sample = false };
        using var control = Create(settings);
        Assert.Equal(2, control.AnswerAlternatives(pair, "OCR: ", 1, decoding).Single().TokenCount);

        var adjusted = new GOTOCR2Options(settings);
        if (option == nameof(GOTOCR2Options.MaxPages))
        {
            adjusted.MaxPages = 1;
            using var single = Create(adjusted);
            Assert.Equal(2, single.AnswerAlternatives(new[] { page }, "OCR: ", 1, decoding).Single().TokenCount);
            Assert.Contains(nameof(GOTOCR2Options.MaxPages), Assert.Throws<ArgumentException>(
                () => single.AnswerAlternatives(pair, "OCR: ", 1, decoding)).Message);
        }
        else
        {
            adjusted.MaxOutputTokens = 1;
            using var shorter = Create(adjusted);
            Assert.Equal(1, shorter.AnswerAlternatives(pair, "OCR: ", 1, decoding).Single().TokenCount);
        }
    }

    private static GOTOCR2Options Small(PretrainedSource? source = null, ITokenizer? tokenizer = null) => new()
    {
        ImageSize = 32, PatchSize = 4, VisionDim = 8, NumVisionLayers = 4, NumHeads = 2, VisionMlpDim = 16, WindowSize = 3,
        GlobalAttentionEvery = 2, NeckChannels = 4, DecoderDim = 12, NumDecoderLayers = 2, DecoderHeads = 6, DecoderKeyValueHeads = 2,
        DecoderFeedForwardDim = 20, RopeTheta = 500, VocabSize = 102, MaxSequenceLength = 1024, MaxGenerationLength = 40,
        Pretrained = source, Tokenizer = tokenizer,
    };

    private static GOTOCR2<double> Create(GOTOCR2Options options) => new(
        new NeuralNetworkArchitecture<double>(InputType.ThreeDimensional, NeuralNetworkTaskType.TextGeneration,
            inputHeight: 30, inputWidth: 44, inputDepth: 3, outputSize: 102), options,
        new StochasticGradientDescentOptimizer<double, Tensor<double>, Tensor<double>>(null,
            new StochasticGradientDescentOptimizerOptions<double, Tensor<double>, Tensor<double>> { InitialLearningRate = 0.1, MaxIterations = 1, BatchSize = 2 }));

    [Fact(Timeout = 60000)]
    public async Task NumericConfigurationCopy_DoesNotRequireATextTokenizer()
    {
        await Task.Yield();
        using var model = Create(Small());
        using var copy = Assert.IsType<GOTOCR2<double>>(AiDotNet.Models.CloneEngine.CopyConfiguration(model));
        var image = _reference.Image(0);
        Assert.NotSame(model, copy);
        Assert.Equal(model.Predict(image).Shape.ToArray(), copy.Predict(image).Shape.ToArray());
        Assert.Contains("Tokenizer", Assert.Throws<InvalidOperationException>(() => copy.ReadText(image)).Message);
    }

    [Fact(Timeout = 60000)]
    public async Task ConstructorTokenizer_TakesPrecedenceWithoutChangingTheCallersOptions()
    {
        await Task.Yield();
        var configured = Characters();
        var supplied = Characters();
        var options = Small(tokenizer: configured);
        using var model = new GOTOCR2<double>(
            new NeuralNetworkArchitecture<double>(InputType.ThreeDimensional, NeuralNetworkTaskType.TextGeneration,
                inputHeight: 30, inputWidth: 44, inputDepth: 3, outputSize: 102), options, tokenizer: supplied);

        model.ReadText(_reference.Image(0), options: new() { MaxNewTokens = 1 });
        Assert.NotEmpty(supplied.Texts);
        Assert.Empty(configured.Texts);
        Assert.Same(configured, options.Tokenizer);
        using var copy = Assert.IsType<GOTOCR2<double>>(AiDotNet.Models.CloneEngine.CopyConfiguration(model));
        copy.ReadText(_reference.Image(0), options: new() { MaxNewTokens = 1 });
        Assert.Empty(configured.Texts);
    }

    private Tensor<double> Batch() => new(_reference.Image(0).ToArray().Concat(_reference.Image(1).ToArray()).ToArray(), new[] { 2, 3, 30, 44 });

    private Tensor<double> Answers() => new(
        VisualChatReference.Get<JArray>(_reference.Fixture, "answers").SelectMany(row => row).Select(v => (double)v).ToArray(), new[] { 2, 4 });

    private (string Prompt, string Text) Expected(string name)
    {
        var text = VisualChatReference.Get<JObject>(VisualChatReference.Get<JObject>(_reference.Fixture, "texts"), name);
        return ((string?)text["prompt"] ?? string.Empty, (string?)text["text"] ?? string.Empty);
    }

    [Fact(Timeout = 600000)]
    public async Task PixelsSquaresAndImageTokens_MatchHuggingFace()
    {
        await Task.Yield();
        using var model = Create(Small(_reference.Checkpoint()));
        var options = Small();
        for (int i = 0; i < VisualChatReference.Get<JArray>(_reference.Fixture, "images").Count; i++)
        {
            var image = _reference.Image(i);
            var expected = VisualChatReference.Values(_reference.Case(i), "whole")
                .Select((v, at) => (v / 255 - options.ImageMean[at / 1024]) / options.ImageStd[at / 1024]).ToArray();
            VisualChatReference.Same(expected, model.Network.Pixels(image), $"pixels of image {i}");
            var squares = model.Network.Cut(image, 1, 6).SelectMany(square => square.ToArray()).ToArray();
            VisualChatReference.Same(VisualChatReference.Values(_reference.Case(i), "patches").Select(v => v / 255).ToArray(),
                new Tensor<double>(squares, new[] { squares.Length }), $"squares of image {i}");
            VisualChatReference.Same(VisualChatReference.Values(_reference.Case(i), "features"), model.EncodeImage(image), $"tokens of image {i}");
        }
    }

    [Fact(Timeout = 600000)]
    public async Task ScoresAndTrainingStep_MatchHuggingFace()
    {
        await Task.Yield();
        using var model = Create(Small(_reference.Checkpoint(), Characters()));
        VisualChatReference.Same(VisualChatReference.Values(_reference.Fixture, "logits"), model.Predict(Batch()), "scores");
        model.Train(Batch(), Answers());
        Assert.Equal((double)VisualChatReference.Get<JValue>(_reference.Fixture, "loss"), model.GetLastLoss(), 10);
        using var expected = Create(Small(_reference.Checkpoint("updated")));
        VisualChatReference.Same(expected.GetParameters().ToArray(), new Tensor<double>(model.GetParameters().ToArray(), new[] { (int)model.ParameterCount }), "weights", 1e-9);
        model.Train(Batch(), Answers());
        Assert.Equal((double)VisualChatReference.Get<JValue>(_reference.Fixture, "loss_after"), model.GetLastLoss(), 9);
    }

    [Fact]
    public void ExplicitPromptStillChecksPageAndSquareSettings()
    {
        Assert.Throws<ArgumentException>(() => new OcrRequest { Prompt = "Read", CutIntoSquares = true }.Query(false, 30, 44, pages: true));
        Assert.Throws<ArgumentException>(() => new OcrRequest { Prompt = "Read", MinSquares = 0 }.Query(false, 30, 44, pages: false));
        Assert.Throws<ArgumentException>(() => new OcrRequest { Prompt = "Read", MaxSquares = 0 }.Query(false, 30, 44, pages: false));
        Assert.Equal("Read", new OcrRequest { Prompt = "Read" }.Query(false, 30, 44, pages: true));
    }

    [Fact(Timeout = 600000)]
    public async Task ReadText_MatchesHuggingFace()
    {
        await Task.Yield();
        var tokenizer = Characters();
        using var model = Create(Small(_reference.Checkpoint(), tokenizer));
        void Same(string name, string actual)
        {
            var (prompt, text) = Expected(name);
            Assert.Contains(prompt, tokenizer.Texts);
            Assert.Equal(text, actual);
        }

        Same("page", model.ReadText(_reference.Image(1)));
        Same("region", model.ReadText(_reference.Image(1),
            new OcrRequest { FormatOutput = true, Color = "green", Region = new double[] { 2, 3, 40, 28 } }));
        Same("cut", model.ReadText(_reference.Image(2), new OcrRequest { CutIntoSquares = true }));
        Same("pages", model.ReadPages(new[] { _reference.Image(1), _reference.Image(3) }));
        var answer = await model.GetResponseAsync(new[]
        {
            ChatMessage.System("Be brief."),
            new ChatMessage(ChatRole.User, new AiContent[] { _reference.Bitmap(1), new TextContent("Read ") }),
            ChatMessage.Assistant("A cat."),
            new ChatMessage(ChatRole.User, new AiContent[] { _reference.Bitmap(3), new TextContent("and this") }),
        });
        Same("conversation", answer.Message.Text);
        // The option writes the formatted output's words without a request.
        model.Answer(new[] { _reference.Image(0) }, new OcrRequest().Query(true, 30, 44, pages: false));
        Assert.Contains(tokenizer.Texts, text => text.Contains("</img>\nOCR with format: <|im_end|>"));
    }

    [Fact(Timeout = 60000)]
    public async Task DocumentLimits_ReachTheBuilderAndCountSourcePages()
    {
        var settings = Small(_reference.Checkpoint(), Characters());
        settings.MaxGenerationLength = 4096;
        settings.MaxOutputTokens = 2;
        settings.MaxPages = 1;
        using var model = Create(settings);
        var result = new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureModel(model)
            .BuildForInference();
        var page = _reference.Image(1);
        var pages = new[] { page, _reference.Image(3) };
        var decoding = new TextGenerationOptions { StopTokenIds = Array.Empty<int>(), Sample = false };
        Assert.Equal(2, model.MaxGenerationLength);
        Assert.Equal(2, result.AnswerQuestionAlternatives(page, "OCR: ", 1, decoding).Single().TokenCount);
        decoding.MaxNewTokens = 3;
        Assert.Equal(3, result.AnswerQuestionAlternatives(page, "OCR: ", 1, decoding).Single().TokenCount);
        Assert.Equal(4096, settings.MaxGenerationLength);
        Assert.Equal(2, settings.MaxOutputTokens);

        Assert.Contains("MaxPages", Assert.Throws<ArgumentException>(() => model.ReadPages(pages)).Message);
        Assert.Contains("MaxPages", Assert.Throws<ArgumentException>(() => result.AnswerQuestion(pages, "OCR: ")).Message);
        Assert.Contains("MaxPages", Assert.Throws<ArgumentException>(
            () => result.AnswerQuestionAlternatives(pages, "OCR: ", 1, decoding)).Message);
        Assert.Contains("MaxPages", (await Assert.ThrowsAsync<ArgumentException>(() => result.AsChatClient().GetResponseAsync(new[]
        {
            new ChatMessage(ChatRole.User, new AiContent[] { _reference.Bitmap(1), new TextContent("Read") }),
            ChatMessage.Assistant("OK"),
            new ChatMessage(ChatRole.User, new AiContent[] { _reference.Bitmap(3), new TextContent("and this") }),
        }))).Message);

        // The wide image is split into several crops, all from the same physical page.
        var wide = _reference.Image(2);
        Assert.True(model.Network.Cut(wide, 1, 6).Count > 1);
        model.ReadText(wide, new OcrRequest { CutIntoSquares = true }, decoding);
        using var copied = Assert.IsType<GOTOCR2<double>>(AiDotNet.Models.CloneEngine.CopyConfiguration(model));
        Assert.Equal(2, copied.MaxGenerationLength);
        Assert.Contains("MaxPages", Assert.Throws<ArgumentException>(() => copied.ReadPages(pages)).Message);
    }

    [Fact(Timeout = 60000)]
    public async Task AnswerLength_AcceptsEitherOptionAndRejectsConflicts()
    {
        await Task.Yield();
        var defaults = new GOTOCR2Options();
        Assert.Equal(4096, defaults.MaxGenerationLength);
        Assert.Equal(4096, defaults.MaxOutputTokens);
        // Configurations saved before the alias was supported may set only the
        // generation length. Reading or copying the options must preserve that intent.
        var original = Small(tokenizer: Characters());
        using var legacy = Create(original);
        Assert.Equal(40, legacy.MaxGenerationLength);
        using var equal = Create(new GOTOCR2Options(original) { MaxOutputTokens = 40 });
        Assert.Equal(40, equal.MaxGenerationLength);
        var saved = Small();
        saved.MaxGenerationLength = 4096;
        saved.MaxOutputTokens = 3;
        saved.MaxPages = 2;
        var restored = Assert.IsType<GOTOCR2Options>(JObject.FromObject(saved).ToObject<GOTOCR2Options>());
        using var reloaded = Create(restored);
        Assert.Equal(3, reloaded.MaxGenerationLength);
        Assert.Equal(2, restored.MaxPages);
        var conflict = Assert.Throws<ArgumentException>(() => Create(new GOTOCR2Options(original) { MaxOutputTokens = 7 }));
        Assert.Contains(nameof(GOTOCR2Options.MaxGenerationLength), conflict.Message);
        Assert.Contains(nameof(GOTOCR2Options.MaxOutputTokens), conflict.Message);
    }

    [Fact(Timeout = 600000)]
    public async Task SavedAndClonedModels_PredictTheSame_AndOldFilesAreRefused()
    {
        await Task.Yield();
        using var model = Create(Small(_reference.Checkpoint(), Characters()));
        var expected = model.Predict(_reference.Image(2)).ToArray();
        using var loaded = Create(Small(tokenizer: Characters()));
        var before = loaded.GetParameters().ToArray();
        Assert.Contains("0.236.1", Assert.Throws<NotSupportedException>(
            () => loaded.Deserialize(VisualChatReference.SavedByRelease0236("got_ocr2"))).Message);
        Assert.Equal(before, loaded.GetParameters().ToArray());
        loaded.Deserialize(model.Serialize());
        Assert.Equal(expected, loaded.Predict(_reference.Image(2)).ToArray());
        Assert.Equal(expected, model.Clone().Predict(_reference.Image(2)).ToArray());
    }

    [Fact(Timeout = 600000)]
    public async Task OtherFileLayoutsLoad_AndWrongOnesAreRefused()
    {
        await Task.Yield();
        using var model = Create(Small(_reference.Checkpoint()));
        var weights = model.GetParameters().ToArray();
        // The names of the current Hugging Face classes.
        using var current = Create(Small(_reference.Checkpoint(rename: name =>
            "model." + (name.StartsWith("language_model.model.", StringComparison.Ordinal) ? "language_model." + name.Substring(21) : name))));
        Assert.Equal(weights, current.GetParameters().ToArray());

        // The authors' file, which repeats the token table as its output layer.
        const string table = "language_model.model.embed_tokens.weight";
        var state = VisualChatReference.Get<JObject>(_reference.Fixture, "state");
        var shapes = VisualChatReference.Get<JObject>(_reference.Fixture, "shapes");
        state["lm_head.weight"] = VisualChatReference.Get<JArray>(state, table).DeepClone();
        shapes["lm_head.weight"] = VisualChatReference.Get<JArray>(shapes, table).DeepClone();
        using var authors = Create(Small(_reference.Checkpoint(rename: Authors, config: c =>
        {
            foreach (var property in VisualChatReference.Get<JObject>(c, "text_config").Properties().ToList()) c[property.Name] = property.Value;
            c.Remove("text_config");
            c.Remove("vision_config");
            c["model_type"] = "GOT";
        })));
        Assert.Equal(weights, authors.GetParameters().ToArray());
        state.Remove("lm_head.weight");

        Assert.Contains("rope_theta", Assert.Throws<ArgumentException>(
            () => Create(Small(_reference.Checkpoint(config: c => VisualChatReference.Get<JObject>(c, "text_config")["rope_theta"] = 1e4)))).Message);
        Assert.Contains(nameof(GOTOCR2Options.GlobalAttentionEvery), Assert.Throws<ArgumentException>(
            () => Create(Small(_reference.Checkpoint(config: c => VisualChatReference.Get<JObject>(c, "vision_config")["global_attn_indexes"] = new JArray(0, 2))))).Message);
        Assert.Contains("tie_word_embeddings", Assert.Throws<NotSupportedException>(
            () => Create(Small(_reference.Checkpoint(config: c => c["tie_word_embeddings"] = false)))).Message);
        Assert.Contains("qwen2_vl", Assert.Throws<NotSupportedException>(
            () => Create(Small(_reference.Checkpoint(config: c => c["model_type"] = "qwen2_vl")))).Message);
        Assert.Throws<InvalidDataException>(() => Create(Small(_reference.Checkpoint(rename: name => name == "vision_tower.pos_embed" ? null : name))));
    }

    private static string? Authors(string name)
    {
        const string vision = "vision_tower.", projector = "multi_modal_projector.", text = "language_model.model.";
        if (name.StartsWith(text, StringComparison.Ordinal)) return "model." + name.Substring(text.Length);
        if (name.StartsWith(projector, StringComparison.Ordinal))
            return name.Substring(projector.Length) switch
            {
                "conv_upsampler1.weight" => "model.vision_tower_high.net_2.weight",
                "conv_upsampler2.weight" => "model.vision_tower_high.net_3.weight",
                "multimodal_projector.weight" => "model.mm_projector_vary.weight",
                _ => "model.mm_projector_vary.bias",
            };
        if (!name.StartsWith(vision, StringComparison.Ordinal)) return name;
        name = name.Substring(vision.Length);
        var neck = new Dictionary<string, string> { ["neck.conv1"] = "neck.0", ["neck.layer_norm1"] = "neck.1", ["neck.conv2"] = "neck.2", ["neck.layer_norm2"] = "neck.3" };
        foreach (var pair in neck) name = name.Replace(pair.Key, pair.Value);
        return "model.vision_tower_high." + name.Replace("layers.", "blocks.").Replace("layer_norm", "norm").Replace("projection", "proj");
    }

    [Fact(Timeout = 600000)]
    public async Task OptionsAndRequests_AreUsedOrRefused()
    {
        await Task.Yield();
        void Refused(Action<GOTOCR2Options> change)
        {
            var options = Small();
            change(options);
            Assert.ThrowsAny<ArgumentException>(() => Create(options));
        }
        Refused(o => o.DropoutRate = 1);
        Refused(o => o.MaxOutputTokens = 0);
        Refused(o => o.MaxOutputTokens = -1);
        Refused(o => o.MaxGenerationLength = 0);
        Refused(o => o.MaxPages = 0);
        Refused(o => o.MaxPages = -1);
        Refused(o => o.IsOcrFree = !o.IsOcrFree);
        Refused(o => o.ImageStd = new double[] { 1, 0, 1 });
        Refused(o => o.ImageStd = new[] { 1, double.PositiveInfinity, 1 });
        Refused(o => o.ImageMean = new[] { 0, double.NaN, 0 });
        Refused(o => o.ImageMean = new[] { 0, 0, double.NegativeInfinity });
        Refused(o => typeof(GOTOCR2Options).GetProperty(nameof(GOTOCR2Options.SystemPrompt))?.SetValue(o, null));
        Refused(o => o.LearningRate = 0);
        Refused(o => o.VocabSize = 0);

        Assert.Equal("[red] [500, 250] OCR: ", new OcrRequest { Color = "red", Region = new double[] { 50, 50 } }.Query(false, 200, 100, pages: false));
        Assert.Equal("Read the title.", new OcrRequest { Prompt = "Read the title." }.Query(true, 1, 1, pages: true));
        void Wrong(OcrRequest request, bool pages = false) => Assert.Throws<ArgumentException>(() => request.Query(false, 200, 100, pages));
        Wrong(new OcrRequest { Region = new double[] { 0, 0, 101, 100 } });
        Wrong(new OcrRequest { Region = new double[] { 40, 0, 20, 100 } });
        Wrong(new OcrRequest { Region = new double[] { 1, 2, 3 } });
        Wrong(new OcrRequest { Region = new double[] { 1, 2 } }, pages: true);
        Wrong(new OcrRequest { CutIntoSquares = true }, pages: true);
        Wrong(new OcrRequest { CutIntoSquares = true, MinSquares = 4, MaxSquares = 3 });
        Wrong(new OcrRequest { Prompt = "Read", Color = "red" });
        Wrong(new OcrRequest { Prompt = " " });
        Wrong(new OcrRequest { Color = "purple" });

        using var untrained = Create(Small());
        Assert.Contains("Tokenizer", Assert.Throws<InvalidOperationException>(() => untrained.ReadText(_reference.Image(0))).Message);
        // Without a system message the conversation starts with the user's.
        var tokenizer = Characters();
        var plain = Small(tokenizer: tokenizer);
        plain.SystemPrompt = string.Empty;
        using var bare = Create(plain);
        bare.ReadText(_reference.Image(0), options: new() { MaxNewTokens = 1 });
        Assert.StartsWith("<|im_start|>user", tokenizer.Texts[0]);
    }
}
