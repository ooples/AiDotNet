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
using AiDotNet.Tokenization.Interfaces;
using AiDotNet.VisionLanguage.Reasoning;
using Newtonsoft.Json.Linq;
using Xunit;
using ChatMessage = AiDotNet.Agentic.Models.ChatMessage;

namespace AiDotNet.Tests.VisionLanguage;

/// <summary>
/// Kimi-VL against Moonshot AI's published vision tower, projector and image processor with Hugging Face's DeepSeek-V3 decoder
/// (tools/reference-data/kimi_vl_reference.py): patches, visual tokens, scores, a training step, and the answer to a
/// conversation with three images.
/// </summary>
public sealed class KimiVLPaperTests : IDisposable
{
    internal static readonly string[] Pieces =
    {
        "<unk>", "[EOS]", "<|im_end|>", "<|im_user|>", "<|im_assistant|>", "<|im_system|>", "<|im_middle|>", "<|media_start|>",
        "<|media_content|>", "<|media_end|>", "<|media_pad|>", "\n",
    };

    private readonly VisualChatReference _reference = new("kimi_vl_reference.json");

    public void Dispose() => _reference.Dispose();

    private static VisualChatReference.CharacterPieces Characters() => new(Pieces, "[EOS]", "<|im_end|>");

    internal static TOptions Shrink<TOptions>(TOptions options, PretrainedSource? source, ITokenizer? tokenizer) where TOptions : KimiVLOptions
    {
        options.VisionDim = 16; options.VisionNumHeads = 2; options.VisionFfnDim = 20; options.NumVisionLayers = 2; options.PatchSize = 4;
        options.PositionTableSize = 4; options.MaxVisualTokens = 12;
        options.DecoderDim = 24; options.DecoderNumHeads = 2; options.DecoderFfnDim = 20; options.NumDecoderLayers = 3; options.RoPETheta = 500;
        options.KeyValueRank = 10; options.PositionFreeHeadDim = 6; options.RotaryHeadDim = 4; options.ValueHeadDim = 5;
        options.NumExperts = 5; options.ExpertFfnDim = 7; options.NumExpertsPerToken = 2;
        options.VocabSize = 107; options.MaxSequenceLength = 1024; options.MaxGenerationLength = 8;
        options.Pretrained = source; options.Tokenizer = tokenizer;
        return options;
    }

    private static KimiVLOptions Small(PretrainedSource? source = null, ITokenizer? tokenizer = null) => Shrink(new KimiVLOptions(), source, tokenizer);

    internal static NeuralNetworkArchitecture<double> Architecture() => new(InputType.ThreeDimensional, NeuralNetworkTaskType.TextGeneration,
        inputHeight: 30, inputWidth: 41, inputDepth: 3, outputSize: 107);

    internal static StochasticGradientDescentOptimizer<double, Tensor<double>, Tensor<double>> Sgd() => new(null,
        new StochasticGradientDescentOptimizerOptions<double, Tensor<double>, Tensor<double>> { InitialLearningRate = 0.1, MaxIterations = 1, BatchSize = 2 });

    private static KimiVL<double> Create(KimiVLOptions options) => new(Architecture(), options, Sgd());

    internal static Tensor<double> Batch(VisualChatReference reference) =>
        new(reference.Image(0).ToArray().Concat(reference.Image(1).ToArray()).ToArray(), new[] { 2, 3, 30, 41 });

    internal static Tensor<double> Answers(VisualChatReference reference) => new(
        VisualChatReference.Get<JArray>(reference.Fixture, "answers").SelectMany(row => row).Select(v => (double)v).ToArray(), new[] { 2, 4 });

    [Fact(Timeout = 600000)]
    public async Task PatchesAndVisualTokens_MatchThePublishedCode()
    {
        await Task.Yield();
        using var model = Create(Small(_reference.Checkpoint()));
        for (int i = 0; i < VisualChatReference.Get<JArray>(_reference.Fixture, "images").Count; i++)
        {
            var image = _reference.Image(i);
            var (patches, rows, columns) = model.Network.Patches(image);
            Assert.Equal(new double[] { rows, columns }, VisualChatReference.Values(_reference.Case(i), "grid"));
            var expected = VisualChatReference.Values(_reference.Case(i), "patches").Select(v => (v / 255 - 0.5) / 0.5).ToArray();
            VisualChatReference.Same(expected, patches, $"patches of image {i}");
            VisualChatReference.Same(VisualChatReference.Values(_reference.Case(i), "features"), model.EncodeImage(image), $"visual tokens of image {i}");
        }
    }

    [Fact(Timeout = 600000)]
    public async Task Scores_MatchThePublishedCode()
    {
        await Task.Yield();
        using var model = Create(Small(_reference.Checkpoint(), Characters()));
        VisualChatReference.Same(VisualChatReference.Values(_reference.Fixture, "logits"), model.Predict(Batch(_reference)), "scores");
        // Without a tokenizer the answer follows the image alone.
        using var bare = Create(Small());
        bare.SetParameters(model.GetParameters());
        VisualChatReference.Same(VisualChatReference.Values(_reference.Fixture, "bare_logits"), bare.Predict(_reference.Image(0)), "scores without a prompt");
    }

    [Fact(Timeout = 600000)]
    public async Task TrainingStep_MatchesThePublishedCode()
    {
        await Task.Yield();
        using var model = Create(Small(_reference.Checkpoint(), Characters()));
        model.Train(Batch(_reference), Answers(_reference));
        Assert.Equal((double)VisualChatReference.Get<JValue>(_reference.Fixture, "loss"), model.GetLastLoss(), 10);
        // This includes the biases that balance the experts, which the step leaves as they are.
        using var expected = Create(Small(_reference.Checkpoint("updated")));
        VisualChatReference.Same(expected.GetParameters().ToArray(), new Tensor<double>(model.GetParameters().ToArray(), new[] { (int)model.ParameterCount }), "weights", 1e-9);
        model.Train(Batch(_reference), Answers(_reference));
        Assert.Equal((double)VisualChatReference.Get<JValue>(_reference.Fixture, "loss_after"), model.GetLastLoss(), 9);
    }

    [Fact(Timeout = 600000)]
    public async Task DefaultOptimizer_TrainsTheExpertsButNotTheirBalance()
    {
        await Task.Yield();
        var options = Small(_reference.Checkpoint(), Characters());
        options.LearningRate = 1e-3;
        using var model = new KimiVL<double>(Architecture(), options);
        Assert.IsType<MuonOptimizer<double, Tensor<double>, Tensor<double>>>(model.TrainingOptimizer);
        double[] Balance() => model.Network.Llm.UntrainedLayers.SelectMany(layer => layer.GetParameters().ToArray()).ToArray();
        var before = Balance();
        Assert.Equal(10, before.Length);
        model.Train(Batch(_reference), Answers(_reference));
        double first = model.GetLastLoss();
        for (int i = 0; i < 20; i++) model.Train(Batch(_reference), Answers(_reference));
        Assert.True(model.GetLastLoss() < first, $"The loss went from {first} to {model.GetLastLoss()}.");
        Assert.Equal(before, Balance());
    }

    [Fact(Timeout = 600000)]
    public async Task Conversation_IsLaidOutAndAnsweredAsThePublishedCodeDoes()
    {
        await Task.Yield();
        var tokenizer = Characters();
        using var model = Create(Small(_reference.Checkpoint(), tokenizer));
        var greedy = new ChatOptions { Temperature = 0 };
        var response = await model.GetResponseAsync(new[]
        {
            new ChatMessage(ChatRole.User, new AiContent[] { _reference.Bitmap(1), new TextContent("What is\nthis? ") }),
            ChatMessage.Assistant("A cat."),
            new ChatMessage(ChatRole.User, new AiContent[] { new TextContent("Both: "), _reference.Bitmap(2), _reference.Bitmap(4), new TextContent("same?") }),
        }, greedy);
        Assert.Equal((string?)_reference.Fixture["answer"], response.Message.Text);
        Assert.Contains((string?)_reference.Fixture["prompt"], tokenizer.Texts);

        // Text that spells the placeholder would shift the images.
        Assert.Throws<ArgumentException>(() => model.Answer(new[] { _reference.Image(0) }, "What does <|media_pad|> mean?"));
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
        // The clone's network runs on the clone's own layers, experts and latent norms included.
        using var clone = Assert.IsType<KimiVL<double>>(model.DeepCopy());
        Assert.Equal(expected, clone.Predict(_reference.Image(2)).ToArray());
        model.Train(Batch(_reference), Answers(_reference));
        Assert.Equal(expected, clone.Predict(_reference.Image(2)).ToArray());
        Assert.NotEqual(expected, model.Predict(_reference.Image(2)).ToArray());
    }

    [Fact(Timeout = 600000)]
    public async Task Builder_TakesTheSameStep()
    {
        await Task.Yield();
        using var direct = Create(Small(_reference.Checkpoint(), Characters()));
        direct.Train(Batch(_reference), Answers(_reference));
        using var model = Create(Small(_reference.Checkpoint(), Characters()));
        await new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureModel(model)
            .ConfigureOptimizer(Sgd())
            .ConfigureDataLoader(DataLoaders.Streaming<double, Tensor<double>, Tensor<double>>(2, (index, _) => Task.FromResult(
                (_reference.Image(index), new Tensor<double>(Answers(_reference).ToArray().Skip(index * 4).Take(4).ToArray(), new[] { 4 }))), batchSize: 2))
            .BuildAsync();
        VisualChatReference.Same(direct.GetParameters().ToArray(), new Tensor<double>(model.GetParameters().ToArray(), new[] { (int)model.ParameterCount }), "weights", 1e-12);
    }

    [Fact(Timeout = 600000)]
    public async Task WrongCheckpoints_AreRefused()
    {
        await Task.Yield();
        void Refused<TException>(string part, Action<JObject> change) where TException : Exception =>
            Assert.Contains(part, Assert.Throws<TException>(() => Create(Small(_reference.Checkpoint(config: change)))).Message);
        Refused<ArgumentException>("rope_theta", c => VisualChatReference.Get<JObject>(c, "text_config")["rope_theta"] = 1e4);
        Refused<ArgumentException>("merge_kernel_size", c => VisualChatReference.Get<JObject>(c, "vision_config")["merge_kernel_size"] = new JArray(2, 1));
        Refused<NotSupportedException>("q_lora_rank", c => VisualChatReference.Get<JObject>(c, "text_config")["q_lora_rank"] = 16);
        Refused<NotSupportedException>("experts", c => VisualChatReference.Get<JObject>(c, "text_config")["scoring_func"] = "softmax");
        Refused<NotSupportedException>("llava", c => c["model_type"] = "llava");
        Assert.Throws<InvalidDataException>(() => Create(Small(_reference.Checkpoint(
            rename: name => name == "multi_modal_projector.pre_norm.bias" ? null : name))));
    }

    [Fact]
    public void Options_AreUsedOrRefused()
    {
        void Refused(Action<KimiVLOptions> change)
        {
            var options = Small();
            change(options);
            Assert.ThrowsAny<ArgumentException>(() => Create(options));
        }
        Refused(o => o.NumHeads = 4);
        Refused(o => o.ImageSize = 448);
        Refused(o => o.ProjectionDim = 64);
        Refused(o => o.VisionNumHeads = 3);
        Refused(o => o.RotaryHeadDim = 3);
        Refused(o => o.NumExpertsPerToken = 6);
        Refused(o => o.DropoutRate = 1);
        using var model = Create(Small());
        Assert.Throws<ArgumentException>(() => model.EncodeImage(new Tensor<double>(new[] { 3, 4, 4000 })));
    }

    [Fact]
    public void Defaults_AreThePublishedConfiguration()
    {
        var o = new KimiVLOptions();
        Assert.Equal((1152, 27, 16, 4304, 14, 2, 64), (o.VisionDim, o.NumVisionLayers, o.VisionNumHeads, o.VisionFfnDim, o.PatchSize, o.SpatialMergeSize, o.PositionTableSize));
        Assert.Equal((2048, 27, 16, 11264, 163840, 131072), (o.DecoderDim, o.NumDecoderLayers, o.DecoderNumHeads, o.DecoderFfnDim, o.VocabSize, o.MaxSequenceLength));
        Assert.Equal((512, 128, 64, 128), (o.KeyValueRank, o.PositionFreeHeadDim, o.RotaryHeadDim, o.ValueHeadDim));
        Assert.Equal((64, 2, 1408, 6, 2.446, 1), (o.NumExperts, o.NumSharedExperts, o.ExpertFfnDim, o.NumExpertsPerToken, o.ExpertOutputScale, o.NumDenseLayers));
        Assert.Equal((800000.0, 1024, 2e-5, 0.1), (o.RoPETheta, o.MaxVisualTokens, o.LearningRate, o.WeightDecay));
        // Every property reaches the copy.
        foreach (var property in typeof(KimiVLOptions).GetProperties().Where(p => p.CanWrite && p.PropertyType == typeof(int)))
            property.SetValue(o, 7);
        var copy = new KimiVLOptions(o);
        foreach (var property in typeof(KimiVLOptions).GetProperties().Where(p => p.CanWrite && p.PropertyType == typeof(int)))
            Assert.True(Equals(7, property.GetValue(copy)), property.Name);
    }
}
