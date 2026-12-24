using System;
using System.IO;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.Agentic.Models;
using AiDotNet.Data.Loaders;
using AiDotNet.Enums;
using AiDotNet.ModelLoading.Pretrained;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Generation;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;
using AiDotNet.Tokenization.Interfaces;
using AiDotNet.VisionLanguage.InstructionTuned;
using Newtonsoft.Json.Linq;
using Xunit;
using ChatMessage = AiDotNet.Agentic.Models.ChatMessage;

namespace AiDotNet.Tests.VisionLanguage;

/// <summary>
/// LLaVA-NeXT against Hugging Face's network and image processor (tools/reference-data/llava_next_reference.py): tiles,
/// visual tokens, scores, a training step, and the answer to a conversation with two images.
/// </summary>
public sealed class LLaVANeXTPaperTests : IDisposable
{
    private static readonly string[] Pieces = { "<unk>", "<s>", "</s>", "<image>", "\n" };
    private readonly VisualChatReference _reference = new("llava_next_reference.json");

    public void Dispose() => _reference.Dispose();

    private static VisualChatReference.CharacterPieces Characters() => new(Pieces, "</s>");

    private static LLaVANeXTOptions Small(PretrainedSource? source = null, ITokenizer? tokenizer = null) => new()
    {
        ImageSize = 28, PatchSize = 7, VisionDim = 8, VisionNumHeads = 2, VisionFfnDim = 16, NumVisionLayers = 3,
        ProjectionDim = 12, DecoderDim = 12, DecoderNumHeads = 6, DecoderNumKeyValueHeads = 2, DecoderFfnDim = 20, NumDecoderLayers = 2,
        RoPETheta = 500, VocabSize = 100, MaxSequenceLength = 1024, MaxGenerationLength = 8,
        ImageGridPinpoints = new[] { new[] { 28, 56 }, new[] { 56, 28 }, new[] { 56, 56 }, new[] { 84, 28 }, new[] { 28, 84 } },
        Pretrained = source, Tokenizer = tokenizer,
    };

    private static StochasticGradientDescentOptimizer<double, Tensor<double>, Tensor<double>> Sgd() => new(null,
        new StochasticGradientDescentOptimizerOptions<double, Tensor<double>, Tensor<double>> { InitialLearningRate = 0.1, MaxIterations = 1, BatchSize = 2 });

    private static LLaVANeXT<double> Create(LLaVANeXTOptions options) => new(
        new NeuralNetworkArchitecture<double>(InputType.ThreeDimensional, NeuralNetworkTaskType.TextGeneration,
            inputHeight: 28, inputWidth: 28, inputDepth: 3, outputSize: 100), options, Sgd());

    private Tensor<double> Batch() => new(_reference.Image(0).ToArray().Concat(_reference.Image(1).ToArray()).ToArray(), new[] { 2, 3, 30, 44 });

    private Tensor<double> Answers() => new(
        VisualChatReference.Get<JArray>(_reference.Fixture, "answers").SelectMany(row => row).Select(v => (double)v).ToArray(), new[] { 2, 4 });

    [Fact]
    public void VisualTokenLimitIncludesEveryRetainedRowEnd()
    {
        CheckVisualTokenLimit();
        // The published settings fit the largest tiling: 576 overview patches and 48 rows of 48 patches and a row end.
        Assert.Equal(576 + 48 * 49, new LLaVANeXTOptions().MaxVisualTokens);
    }

    internal static OptionSensitivityOutcome? CheckVisualOption(string option)
    {
        if (option != nameof(LLaVANeXTOptions.MaxVisualTokens))
            return VisualChatReference.CheckChatOption(option, Small(tokenizer: Characters()), Create);
        // Both budgets fit the overview and a square tile. Only the second budget also
        // fits a full-width view, including its four row separators.
        var settings = Small();
        settings.ImageGridPinpoints = new[] { new[] { 28, 28 }, new[] { 28, 56 } };
        settings.MaxVisualTokens = 51;
        using var limited = Create(settings);
        Assert.Equal((28, 28), limited.Network.Resolution(28, 56));
        using var exact = Create(new LLaVANeXTOptions(settings) { MaxVisualTokens = 52 });
        Assert.Equal((28, 56), exact.Network.Resolution(28, 56));
        return OptionSensitivityOutcome.Sensitive;
    }

    private static void CheckVisualTokenLimit()
    {
        var options = Small();
        options.ImageGridPinpoints = new[] { new[] { 28, 56 } };
        options.MaxVisualTokens = 51; // 16 overview patches, 32 tile patches and four row ends require 52.
        using var limited = Create(options);
        Assert.Throws<InvalidOperationException>(() => limited.Network.Resolution(28, 56));
        options.MaxVisualTokens = 52;
        using var exact = Create(options);
        Assert.Equal((28, 56), exact.Network.Resolution(28, 56));
    }

    [Fact(Timeout = 600000)]
    public async Task TilesAndVisualTokens_MatchHuggingFace()
    {
        await Task.Yield();
        using var model = Create(Small(_reference.Checkpoint()));
        var options = Small();
        for (int i = 0; i < VisualChatReference.Get<JArray>(_reference.Fixture, "images").Count; i++)
        {
            var image = _reference.Image(i);
            var (height, width) = model.Network.Resolution(image.Shape[1], image.Shape[2]);
            var expected = VisualChatReference.Values(_reference.Case(i), "tiles")
                .Select((v, at) => (v / 255 - options.ImageMean[at / 784 % 3]) / options.ImageStd[at / 784 % 3]).ToArray();
            VisualChatReference.Same(expected, model.Network.Tiles(image, height, width), $"tiles of image {i}");
            VisualChatReference.Same(VisualChatReference.Values(_reference.Case(i), "features"), model.EncodeImage(image), $"visual tokens of image {i}");
        }
    }

    [Fact(Timeout = 600000)]
    public async Task Scores_MatchHuggingFace()
    {
        await Task.Yield();
        using var model = Create(Small(_reference.Checkpoint(), Characters()));
        VisualChatReference.Same(VisualChatReference.Values(_reference.Fixture, "logits"), model.Predict(Batch()), "scores");
        // Without a tokenizer the answer follows the image alone.
        using var bare = Create(Small());
        bare.SetParameters(model.GetParameters());
        VisualChatReference.Same(VisualChatReference.Values(_reference.Fixture, "bare_logits"), bare.Predict(_reference.Image(0)), "scores without a prompt");
    }

    [Fact(Timeout = 600000)]
    public async Task TrainingStep_MatchesHuggingFace()
    {
        await Task.Yield();
        using var model = Create(Small(_reference.Checkpoint(), Characters()));
        model.Train(Batch(), Answers());
        Assert.Equal((double)VisualChatReference.Get<JValue>(_reference.Fixture, "loss"), model.GetLastLoss(), 10);
        using var expected = Create(Small(_reference.Checkpoint("updated")));
        VisualChatReference.Same(expected.GetParameters().ToArray(), new Tensor<double>(model.GetParameters().ToArray(), new[] { (int)model.ParameterCount }), "weights", 1e-9);
        model.Train(Batch(), Answers());
        Assert.Equal((double)VisualChatReference.Get<JValue>(_reference.Fixture, "loss_after"), model.GetLastLoss(), 9);
    }

    [Fact(Timeout = 600000)]
    public async Task TrainingUsesTheCurrentImagesWhenTheShapeIsUnchanged()
    {
        await Task.Yield();
        using var model = Create(Small(_reference.Checkpoint(), Characters()));
        model.Train(Batch(), Answers());
        var swapped = new Tensor<double>(_reference.Image(1).ToArray().Concat(_reference.Image(0).ToArray()).ToArray(),
            Batch().Shape.ToArray());
        model.Train(swapped, Answers());

        // The fresh network has the same weights at step two and has never seen the first image order.
        using var fresh = Create(Small(_reference.Checkpoint("updated"), Characters()));
        fresh.Train(swapped, Answers());
        Assert.Equal(fresh.GetLastLoss(), model.GetLastLoss(), 9);
        Assert.Equal(0, model.CustomFusedStepCount);
    }

    [Fact(Timeout = 600000)]
    public async Task Conversation_IsLaidOutAndAnsweredAsHuggingFaceDoes()
    {
        await Task.Yield();
        var tokenizer = Characters();
        using var model = Create(Small(_reference.Checkpoint(), tokenizer));
        var messages = new[]
        {
            ChatMessage.System("Be brief."),
            new ChatMessage(ChatRole.User, new AiContent[] { _reference.Bitmap(1), new TextContent("What is\nthis? ") }),
            ChatMessage.Assistant("A cat."),
            new ChatMessage(ChatRole.User, new AiContent[] { new TextContent("Both: "), _reference.Bitmap(2), _reference.Bitmap(4), new TextContent("same?") }),
        };
        var response = await model.GetResponseAsync(messages);
        Assert.Equal((string?)_reference.Fixture["answer"], response.Message.Text);
        Assert.Contains((string?)_reference.Fixture["prompt"], tokenizer.Texts);

        // Text that spells the placeholder would shift the images.
        Assert.Throws<ArgumentException>(() => model.Answer(new[] { _reference.Image(0) }, "What does <image> mean?"));
    }

    [Fact(Timeout = 600000)]
    public async Task SavedAndClonedModels_PredictTheSame()
    {
        await Task.Yield();
        using var model = Create(Small(_reference.Checkpoint(), Characters()));
        var expected = model.Predict(_reference.Image(2)).ToArray();
        using var loaded = Create(Small(tokenizer: Characters()));
        Assert.NotEqual(expected, loaded.Predict(_reference.Image(2)).ToArray());
        loaded.Deserialize(model.Serialize());
        Assert.Equal(expected, loaded.Predict(_reference.Image(2)).ToArray());
        Assert.Equal(expected, model.Clone().Predict(_reference.Image(2)).ToArray());
    }

    [Fact(Timeout = 600000)]
    public async Task FileOfAnEarlierRelease_IsRefusedWithTheReason()
    {
        await Task.Yield();
        using var model = Create(Small(tokenizer: Characters()));
        var before = model.GetParameters().ToArray();
        var error = Assert.Throws<NotSupportedException>(() => model.Deserialize(VisualChatReference.SavedByRelease0236("llava_next")));
        Assert.Contains("0.236.1", error.Message);
        Assert.Equal(before, model.GetParameters().ToArray());
    }

    [Fact(Timeout = 600000)]
    public async Task Builder_TakesTheSameStepAndAnswers()
    {
        await Task.Yield();
        using var direct = Create(Small(_reference.Checkpoint(), Characters()));
        direct.Train(Batch(), Answers());
        using var model = Create(Small(_reference.Checkpoint(), Characters()));
        var result = await new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureModel(model)
            .ConfigureOptimizer(Sgd())
            .ConfigureDataLoader(DataLoaders.Streaming<double, Tensor<double>, Tensor<double>>(2, (index, _) => Task.FromResult(
                (_reference.Image(index), new Tensor<double>(Answers().ToArray().Skip(index * 4).Take(4).ToArray(), new[] { 4 }))), batchSize: 2))
            .BuildAsync();
        VisualChatReference.Same(direct.GetParameters().ToArray(), new Tensor<double>(model.GetParameters().ToArray(), new[] { (int)model.ParameterCount }), "weights", 1e-12);
        string expected = direct.Answer(new[] { _reference.Image(0) }, "What is this?");
        Assert.Equal(expected, result.AnswerQuestion(_reference.Image(0), "What is this?"));
        Assert.Equal(expected, (await result.AsChatClient().GetResponseAsync(new[]
        {
            new ChatMessage(ChatRole.User, new AiContent[] { _reference.Bitmap(0), new TextContent("What is this?") }),
        })).Message.Text);
    }

    [Fact(Timeout = 600000)]
    public async Task OtherFileLayoutsLoad_AndWrongOnesAreRefused()
    {
        await Task.Yield();
        using var model = Create(Small(_reference.Checkpoint()));
        // The names of the current Hugging Face classes.
        using var current = Create(Small(_reference.Checkpoint(rename: name =>
            name == "language_model.lm_head.weight" ? "lm_head.weight"
            : name.StartsWith("language_model.model.", StringComparison.Ordinal) ? "model.language_model." + name.Substring(21)
            : "model." + name)));
        Assert.Equal(model.GetParameters().ToArray(), current.GetParameters().ToArray());

        Assert.Contains("rope_theta", Assert.Throws<ArgumentException>(
            () => Create(Small(_reference.Checkpoint(config: c => VisualChatReference.Get<JObject>(c, "text_config")["rope_theta"] = 1e4)))).Message);
        Assert.Contains("qwen2", Assert.Throws<NotSupportedException>(
            () => Create(Small(_reference.Checkpoint(config: c => VisualChatReference.Get<JObject>(c, "text_config")["model_type"] = "qwen2")))).Message);
        Assert.Throws<InvalidDataException>(() => Create(Small(_reference.Checkpoint(rename: name => name == "image_newline" ? null : name))));
    }

    [Fact]
    public void Options_AreUsedOrRefused()
    {
        // 16 patches a tile: with the overview, only the two-tile resolutions fit in 48.
        var few = Small(_reference.Checkpoint());
        few.MaxVisualTokens = 48;
        using var model = Create(few);
        Assert.Equal((28, 56), model.Network.Resolution(56, 56));

        void Refused(Action<LLaVANeXTOptions> change)
        {
            var options = Small();
            change(options);
            Assert.ThrowsAny<ArgumentException>(() => Create(options));
        }
        Refused(o => o.NumHeads = 4);
        Refused(o => o.PatchSize = 5);
        Refused(o => o.ImageGridPinpoints = new[] { new[] { 30, 56 } });
        Refused(o => o.DropoutRate = 1);
        Assert.Throws<FileNotFoundException>(() => model.Answer(new[] { _reference.Image(0) }, "What is this?"));
    }
}
