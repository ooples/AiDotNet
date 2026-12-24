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
using AiDotNet.Optimizers;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tokenization;
using AiDotNet.Tokenization.Interfaces;
using AiDotNet.VisionLanguage.Reasoning;
using Newtonsoft.Json.Linq;
using Xunit;
using ChatMessage = AiDotNet.Agentic.Models.ChatMessage;

namespace AiDotNet.Tests.VisionLanguage;

/// <summary>
/// Skywork R1V against its published network, image tiling and chat with Hugging Face's Qwen2 decoder
/// (tools/reference-data/skywork_r1v_reference.py): tiles, visual tokens, scores, training steps, and the answer to a conversation
/// with three images.
/// </summary>
public sealed class SkyworkR1VPaperTests : IDisposable
{
    private const int Vocabulary = 106;

    internal static readonly string[] Pieces =
    {
        "<unk>", "<｜begin▁of▁sentence｜>", "<｜end▁of▁sentence｜>", "<｜User｜>", "<｜Assistant｜>", "<|im_start|>", "<|im_end|>", "<img>", "</img>",
        "<IMG_CONTEXT>", "\n",
    };

    private readonly VisualChatReference _reference = new("skywork_r1v_reference.json");

    public void Dispose() => _reference.Dispose();

    internal static VisualChatReference.CharacterPieces Characters(string end = "<｜end▁of▁sentence｜>") =>
        new(Pieces, end, Pieces.Where(p => p != "\n" && p != end).ToArray());

    internal static TOptions Shrink<TOptions>(TOptions options, PretrainedSource? source, ITokenizer? tokenizer) where TOptions : SkyworkR1VOptions
    {
        options.ImageSize = 16; options.PatchSize = 4; options.VisionDim = 12; options.VisionNumHeads = 2; options.VisionFfnDim = 20;
        options.NumVisionLayers = 3; options.DropPathRate = 0; options.MaxVisualTokens = 13 * 4;
        options.DecoderDim = 24; options.DecoderNumHeads = 4; options.DecoderNumKeyValueHeads = 2; options.DecoderFfnDim = 20;
        options.NumDecoderLayers = 2; options.RoPETheta = 500; options.VocabSize = Vocabulary; options.MaxSequenceLength = 1024;
        options.MaxGenerationLength = 8; options.Pretrained = source; options.Tokenizer = tokenizer;
        return options;
    }

    private static SkyworkR1VOptions Small(PretrainedSource? source = null, ITokenizer? tokenizer = null) => Shrink(new SkyworkR1VOptions(), source, tokenizer);

    internal static NeuralNetworkArchitecture<double> Architecture() => new(InputType.ThreeDimensional, NeuralNetworkTaskType.TextGeneration,
        inputHeight: 30, inputWidth: 41, inputDepth: 3, outputSize: Vocabulary);

    private static SkyworkR1V<double> Create(SkyworkR1VOptions options) => new(Architecture(), options, KimiVLPaperTests.Sgd());

    private sealed class WithOpenTokenizer(SkyworkR1VOptions options) : SkyworkR1V<double>(Architecture(), options)
    {
        public ITokenizer Opened => Tokenizer;
    }

    /// <summary>The conversation of the reference, which both models answer.</summary>
    internal static ChatMessage[] Conversation(VisualChatReference reference) => new[]
    {
        new ChatMessage(ChatRole.User, new AiContent[] { reference.Bitmap(1), new TextContent("What is\nthis? ") }),
        ChatMessage.Assistant("A cat."),
        new ChatMessage(ChatRole.User, new AiContent[] { new TextContent("Both: "), reference.Bitmap(2), reference.Bitmap(4), new TextContent("same?") }),
    };

    internal static JObject Part(VisualChatReference reference, string name) => VisualChatReference.Get<JObject>(reference.Fixture, name);

    private static void SameWeights(SkyworkR1V<double> expected, SkyworkR1V<double> actual, double tolerance) => VisualChatReference.Same(
        expected.GetParameters().ToArray(), new Tensor<double>(actual.GetParameters().ToArray(), new[] { (int)actual.ParameterCount }), "weights", tolerance);

    [Fact(Timeout = 600000)]
    public async Task TilesAndVisualTokens_MatchThePublishedCode()
    {
        await Task.Yield();
        using var model = Create(Small(_reference.Checkpoint()));
        double[] mean = { 0.485, 0.456, 0.406 }, deviation = { 0.229, 0.224, 0.225 };
        for (int i = 0; i < VisualChatReference.Get<JArray>(_reference.Fixture, "images").Count; i++)
        {
            var image = _reference.Image(i);
            var tiles = model.Network.Tiles(image);
            Assert.Equal((int)VisualChatReference.Get<JValue>(_reference.Case(i), "tiles"), tiles.Shape[0]);
            var expected = VisualChatReference.Values(_reference.Case(i), "tile_pixels")
                .Select((v, at) => (v / 255 - mean[at / 256 % 3]) / deviation[at / 256 % 3]).ToArray();
            VisualChatReference.Same(expected, tiles, $"tiles of image {i}");
            VisualChatReference.Same(VisualChatReference.Values(_reference.Case(i), "features"), model.EncodeImage(image), $"visual tokens of image {i}");
        }
    }

    [Fact(Timeout = 600000)]
    public async Task Scores_MatchThePublishedCode()
    {
        await Task.Yield();
        using var model = Create(Small(_reference.Checkpoint(), Characters()));
        VisualChatReference.Same(VisualChatReference.Values(Part(_reference, "r1v"), "logits"), model.Predict(KimiVLPaperTests.Batch(_reference)), "scores");
    }

    [Theory(Timeout = 600000)]
    [InlineData("projector_step", SkyworkTrainedParts.Projector)]
    [InlineData("whole_step", SkyworkTrainedParts.All)]
    public async Task TrainingStep_MatchesThePublishedCode(string step, SkyworkTrainedParts trained)
    {
        await Task.Yield();
        var expected = Part(_reference, step);
        var options = Small(_reference.Checkpoint(), Characters());
        options.TrainedParts = trained;
        using var model = Create(options);
        model.Train(KimiVLPaperTests.Batch(_reference), KimiVLPaperTests.Answers(_reference));
        Assert.Equal((double)VisualChatReference.Get<JValue>(expected, "loss"), model.GetLastLoss(), 10);
        // The step's weights, with the starting ones for the parts it does not train.
        var weights = (JObject)Part(_reference, "state").DeepClone();
        weights.Merge(VisualChatReference.Get<JObject>(expected, "state"), new JsonMergeSettings { MergeArrayHandling = MergeArrayHandling.Replace });
        _reference.Fixture["updated"] = weights;
        using var stepped = Create(Small(_reference.Checkpoint("updated")));
        SameWeights(stepped, model, 1e-9);
        model.Train(KimiVLPaperTests.Batch(_reference), KimiVLPaperTests.Answers(_reference));
        Assert.Equal((double)VisualChatReference.Get<JValue>(expected, "loss_after"), model.GetLastLoss(), 9);
    }

    [Theory(Timeout = 600000)]
    [InlineData(SkyworkTrainedParts.Projector, false, false)]
    [InlineData(SkyworkTrainedParts.ProjectorAndLanguageModel, false, true)]
    [InlineData(SkyworkTrainedParts.ProjectorAndVision, true, false)]
    [InlineData(SkyworkTrainedParts.All, true, true)]
    public async Task Training_ChangesTheChosenParts(SkyworkTrainedParts trained, bool vision, bool language)
    {
        await Task.Yield();
        var options = Small(_reference.Checkpoint(), Characters());
        options.TrainedParts = trained;
        options.DropPathRate = 0.4;
        options.LearningRate = 1e-3;
        using var model = new SkyworkR1V<double>(Architecture(), options);
        Assert.IsType<AdamWOptimizer<double, Tensor<double>, Tensor<double>>>(model.TrainingOptimizer);
        int first = model.Network.VisionLayers;
        double[] Weights(int from, int count) => model.Layers.Skip(from).Take(count).SelectMany(layer => layer.GetParameters().ToArray()).ToArray();
        double[][] Parts() => new[] { Weights(0, first), Weights(first, 3), Weights(first + 3, int.MaxValue) };
        var before = Parts();
        model.Train(KimiVLPaperTests.Batch(_reference), KimiVLPaperTests.Answers(_reference));
        var after = Parts();
        Assert.Equal((vision, true, language), (!before[0].SequenceEqual(after[0]), !before[1].SequenceEqual(after[1]), !before[2].SequenceEqual(after[2])));
    }

    [Fact(Timeout = 600000)]
    public async Task Conversation_IsLaidOutAndAnsweredAsThePublishedCodeDoes()
    {
        await Task.Yield();
        var tokenizer = Characters();
        using var model = Create(Small(_reference.Checkpoint(), tokenizer));
        var response = await model.GetResponseAsync(Conversation(_reference), new ChatOptions { Temperature = 0 });
        Assert.Equal((string?)Part(_reference, "r1v")["answer"], response.Message.Text);
        Assert.Contains((string?)Part(_reference, "r1v")["prompt"], tokenizer.Texts);
        // Text that spells the placeholder would shift the images.
        Assert.Throws<ArgumentException>(() => model.Answer(new[] { _reference.Image(0) }, "What does <IMG_CONTEXT> mean?"));
    }

    [Fact(Timeout = 600000)]
    public async Task TokenizerWithoutImageTokens_GetsThemAfterItsOwn()
    {
        await Task.Yield();
        // As published: tokenizer.json ends before <img>, and the ids of added_tokens.json are not the ones in use.
        var published = new VisualChatReference.CharacterPieces(Pieces.Where(p => p is not ("<img>" or "</img>" or "<IMG_CONTEXT>")).ToArray(), "<｜end▁of▁sentence｜>");
        var options = Small(tokenizer: published);
        options.VocabSize = 120;
        using var model = new WithOpenTokenizer(options);
        var tokenizer = Assert.IsType<ExtendedTokenizer>(model.Opened);
        Assert.Equal(new[] { 103, 104, 105, 106, 107, 108, 109, 110, 111 }, new[]
        {
            "<img>", "</img>", "<IMG_CONTEXT>", "<quad>", "</quad>", "<ref>", "</ref>", "<box>", "</box>",
        }.Select(token => tokenizer.Vocabulary.GetTokenId(token)).ToArray());
        Assert.NotNull(model.Answer(new[] { _reference.Image(5) }, "What?"));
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
        using var clone = Assert.IsType<SkyworkR1V<double>>(model.DeepCopy());
        Assert.Equal(expected, clone.Predict(_reference.Image(2)).ToArray());
        model.Train(KimiVLPaperTests.Batch(_reference), KimiVLPaperTests.Answers(_reference));
        Assert.Equal(expected, clone.Predict(_reference.Image(2)).ToArray());
        Assert.NotEqual(expected, model.Predict(_reference.Image(2)).ToArray());
    }

    [Fact(Timeout = 600000)]
    public async Task Builder_TakesTheSameStep()
    {
        await Task.Yield();
        using var direct = Create(Small(_reference.Checkpoint(), Characters()));
        direct.Train(KimiVLPaperTests.Batch(_reference), KimiVLPaperTests.Answers(_reference));
        using var model = Create(Small(_reference.Checkpoint(), Characters()));
        await new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureModel(model)
            .ConfigureOptimizer(KimiVLPaperTests.Sgd())
            .ConfigureDataLoader(DataLoaders.Streaming<double, Tensor<double>, Tensor<double>>(2, (index, _) => Task.FromResult(
                (_reference.Image(index), new Tensor<double>(KimiVLPaperTests.Answers(_reference).ToArray().Skip(index * 4).Take(4).ToArray(), new[] { 4 }))), batchSize: 2))
            .BuildAsync();
        SameWeights(direct, model, 1e-12);
    }

    [Fact(Timeout = 600000)]
    public async Task WrongCheckpoints_AreRefused()
    {
        await Task.Yield();
        void Refused<TException>(string part, Action<JObject> change) where TException : Exception =>
            Assert.Contains(part, Assert.Throws<TException>(() => Create(Small(_reference.Checkpoint(config: change)))).Message);
        Refused<ArgumentException>("rope_theta", c => VisualChatReference.Get<JObject>(c, "llm_config")["rope_theta"] = 1e4);
        Refused<ArgumentException>("num_attention_heads", c => VisualChatReference.Get<JObject>(c, "vision_config")["num_attention_heads"] = 3);
        Refused<ArgumentException>("select_layer", c => c["select_layer"] = -2);
        Refused<NotSupportedException>("v1", c => c["ps_version"] = "v1");
        Refused<NotSupportedException>("InternViT-6B", c => VisualChatReference.Get<JObject>(c, "vision_config")["norm_type"] = "layer_norm");
        Refused<NotSupportedException>("llava", c => c["model_type"] = "llava");
    }

    [Fact(Timeout = 600000)]
    public async Task MissingOrUnfittingWeights_AreNamed()
    {
        await Task.Yield();
        string Error(SkyworkR1VOptions options) => Assert.Throws<InvalidDataException>(() => Create(options)).Message;
        Assert.Contains("mlp1.0.bias", Error(Small(_reference.Checkpoint(rename: name => name == "mlp1.0.bias" ? null : name))));
        var wider = Small(_reference.Checkpoint());
        wider.VisionFfnDim = 24;
        Assert.Contains("mlp.fc1", Error(wider));
        // A tensor the network has no place for.
        Part(_reference, "state")["mlp1.4.weight"] = new JArray(1.0);
        Part(_reference, "shapes")["mlp1.4.weight"] = new JArray(1);
        Assert.Contains("mlp1.4.weight", Error(Small(_reference.Checkpoint())));

        string directory = Path.Combine(Path.GetTempPath(), "aidn_skywork_" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(directory);
        try
        {
            File.WriteAllText(Path.Combine(directory, "config.json"), Part(_reference, "config").ToString());
            var error = Assert.Throws<FileNotFoundException>(() => Create(Small(PretrainedSource.Safetensors(directory))));
            Assert.Contains("model.safetensors", error.Message);
        }
        finally
        {
            Directory.Delete(directory, recursive: true);
        }
    }

    [Fact]
    public void UntrainedProjector_StartsAsPyTorchsLayersDo()
    {
        // Neither published class initializes the projector: uniform within 1/sqrt(inputs) for weights and biases, a unit norm.
        using var model = Create(Small());
        var network = model.Network;
        Assert.Equal(Enumerable.Repeat(1.0, 48).Concat(Enumerable.Repeat(0.0, 48)), network.ProjectorNorm.GetParameters().ToArray().OrderByDescending(v => v));
        foreach (var (layer, inputs) in new[] { (network.Projector1, 48), (network.Projector2, 24) })
        {
            var weights = layer.GetParameters().ToArray();
            double bound = 1 / Math.Sqrt(inputs), deviation = Math.Sqrt(weights.Average(v => v * v));
            Assert.All(weights, v => Assert.InRange(v, -bound, bound));
            Assert.InRange(deviation, 0.9 * bound / Math.Sqrt(3), 1.1 * bound / Math.Sqrt(3));
        }
    }

    [Fact]
    public void Options_AreUsedOrRefused()
    {
        void Refused(Action<SkyworkR1VOptions> change)
        {
            var options = Small();
            change(options);
            Assert.ThrowsAny<ArgumentException>(() => Create(options));
        }
        Refused(o => o.NumHeads = 4);
        Refused(o => o.ProjectionDim = 64);
        Refused(o => o.VisionNumHeads = 5);
        Refused(o => o.DecoderNumKeyValueHeads = 3);
        Refused(o => o.MaxVisualTokens = 3);
        Refused(o => o.DropoutRate = 1);
        Refused(o => o.DropPathRate = -0.1);
        Refused(o => o.TrainedParts = (SkyworkTrainedParts)9);
        // Four tokens a tile: room for two tiles and the thumbnail.
        var few = Small();
        few.MaxVisualTokens = 12;
        using var model = Create(few);
        Assert.Equal(12, model.EncodeImage(_reference.Image(4)).Shape[0]);
    }

    [Fact]
    public void Defaults_AreThePublishedConfiguration()
    {
        var o = new SkyworkR1VOptions();
        Assert.Equal((448, 14, 3200, 45, 25, 12800, 0.0), (o.ImageSize, o.PatchSize, o.VisionDim, o.NumVisionLayers, o.VisionNumHeads, o.VisionFfnDim, o.DropPathRate));
        Assert.Equal((5120, 64, 40, 8, 27648, 152064, 131072), (o.DecoderDim, o.NumDecoderLayers, o.DecoderNumHeads, o.DecoderNumKeyValueHeads, o.DecoderFfnDim, o.VocabSize, o.MaxSequenceLength));
        Assert.Equal((1e6, 3328, 64000, "", SkyworkTrainedParts.Projector), (o.RoPETheta, o.MaxVisualTokens, o.MaxGenerationLength, o.SystemPrompt, o.TrainedParts));
        Assert.Equal((2e-4, 0.05), (o.LearningRate, o.WeightDecay));
        // Every number reaches the copy.
        var numbers = typeof(SkyworkR1VOptions).GetProperties().Where(p => p.CanWrite && p.PropertyType == typeof(int)).ToList();
        foreach (var property in numbers) property.SetValue(o, 7);
        var copy = new SkyworkR1VOptions(o);
        foreach (var property in numbers) Assert.True(Equals(7, property.GetValue(copy)), property.Name);
    }
}
