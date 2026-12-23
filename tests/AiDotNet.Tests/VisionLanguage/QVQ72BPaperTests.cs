using System;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.Agentic.Models;
using AiDotNet.Enums;
using AiDotNet.ModelLoading.Pretrained;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tokenization.Interfaces;
using AiDotNet.VisionLanguage.InstructionTuned;
using AiDotNet.VisionLanguage.Reasoning;
using Newtonsoft.Json.Linq;
using Xunit;
using ChatMessage = AiDotNet.Agentic.Models.ChatMessage;

namespace AiDotNet.Tests.VisionLanguage;

/// <summary>
/// QVQ-72B against Hugging Face's Qwen2-VL network, which its published configuration names
/// (tools/reference-data/qwen2_vl_reference.py), and against its published configuration, chat template and model card.
/// </summary>
public sealed class QVQ72BPaperTests : IDisposable
{
    private static readonly string[] Pieces =
    {
        "<unk>", "<|im_start|>", "<|im_end|>", "<|endoftext|>", "<|vision_start|>", "<|vision_end|>", "<|image_pad|>", "<|video_pad|>", "\n",
    };

    private readonly VisualChatReference _reference = new("qwen2_vl_reference.json");

    public void Dispose() => _reference.Dispose();

    private static VisualChatReference.CharacterPieces Characters() => new(Pieces, "<|im_end|>");

    private static QVQ72BOptions Small(PretrainedSource? source = null, ITokenizer? tokenizer = null) => new()
    {
        VisionDim = 16, VisionNumHeads = 2, VisionFfnDim = 32, NumVisionLayers = 2, PatchSize = 4, MinPixels = 256, MaxPixels = 1600,
        DecoderDim = 24, DecoderNumHeads = 2, DecoderNumKeyValueHeads = 1, DecoderFfnDim = 20, NumDecoderLayers = 2,
        RoPETheta = 500, RotarySections = new[] { 2, 2, 2 }, VocabSize = 104, MaxSequenceLength = 1024, MaxGenerationLength = 8,
        Pretrained = source, Tokenizer = tokenizer,
    };

    private static QVQ72B<double> Create(QVQ72BOptions options) => new(
        new NeuralNetworkArchitecture<double>(InputType.ThreeDimensional, NeuralNetworkTaskType.TextGeneration,
            inputHeight: 30, inputWidth: 41, inputDepth: 3, outputSize: 104), options,
        new StochasticGradientDescentOptimizer<double, Tensor<double>, Tensor<double>>(null,
            new StochasticGradientDescentOptimizerOptions<double, Tensor<double>, Tensor<double>> { InitialLearningRate = 0.1, MaxIterations = 1, BatchSize = 2 }));

    [Fact(Timeout = 600000)]
    public async Task AnswerAndTrainingStep_MatchHuggingFace()
    {
        await Task.Yield();
        var options = Small(_reference.Checkpoint(), Characters());
        // The reference's conversation was written with Qwen2-VL's own prompt.
        options.SystemPrompt = new Qwen2VLOptions().SystemPrompt;
        using var model = Create(options);
        var response = await model.GetResponseAsync(new[]
        {
            ChatMessage.System("Be brief."),
            new ChatMessage(ChatRole.User, new AiContent[] { _reference.Bitmap(1), new TextContent("What is\nthis? ") }),
            ChatMessage.Assistant("A cat."),
            new ChatMessage(ChatRole.User, new AiContent[] { new TextContent("Both: "), _reference.Bitmap(2), _reference.Bitmap(4), new TextContent("same?") }),
        });
        Assert.Equal((string?)_reference.Fixture["answer"], response.Message.Text);
        var images = new Tensor<double>(_reference.Image(0).ToArray().Concat(_reference.Image(1).ToArray()).ToArray(), new[] { 2, 3, 30, 41 });
        var answers = new Tensor<double>(VisualChatReference.Get<JArray>(_reference.Fixture, "answers").SelectMany(row => row).Select(v => (double)v).ToArray(), new[] { 2, 4 });
        model.Train(images, answers);
        Assert.Equal((double)VisualChatReference.Get<JValue>(_reference.Fixture, "loss"), model.GetLastLoss(), 10);
        model.Train(images, answers);
        Assert.Equal((double)VisualChatReference.Get<JValue>(_reference.Fixture, "loss_after"), model.GetLastLoss(), 9);
    }

    [Fact(Timeout = 600000)]
    public async Task Prompt_IsThePublishedChatTemplates()
    {
        await Task.Yield();
        var tokenizer = Characters();
        using var model = Create(Small(_reference.Checkpoint(), tokenizer));
        model.Answer(new[] { _reference.Image(0) }, "What is x?");
        Assert.Contains("<|im_start|>system\nYou are a helpful and harmless assistant. You are Qwen developed by Alibaba. You should think "
            + "step-by-step.<|im_end|>\n<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>What is x?<|im_end|>\n<|im_start|>assistant\n", tokenizer.Texts);
    }

    [Fact(Timeout = 600000)]
    public async Task SavedAndClonedModels_AnswerTheSame()
    {
        await Task.Yield();
        using var model = Create(Small(_reference.Checkpoint(), Characters()));
        string expected = model.Answer(new[] { _reference.Image(0) }, "What is x?");
        using var loaded = Create(Small(tokenizer: Characters()));
        loaded.Deserialize(model.Serialize());
        using var clone = Assert.IsType<QVQ72B<double>>(model.DeepCopy());
        Assert.Equal(expected, loaded.Answer(new[] { _reference.Image(0) }, "What is x?"));
        Assert.Equal(expected, clone.Answer(new[] { _reference.Image(0) }, "What is x?"));
    }

    [Fact]
    public void Defaults_AreThePublishedConfiguration()
    {
        var o = new QVQ72BOptions();
        Assert.Equal((8192, 80, 64, 8, 29568, 152064), (o.DecoderDim, o.NumDecoderLayers, o.DecoderNumHeads, o.DecoderNumKeyValueHeads, o.DecoderFfnDim, o.VocabSize));
        Assert.Equal((1280, 32, 16, 5120, 14, 2, 2), (o.VisionDim, o.NumVisionLayers, o.VisionNumHeads, o.VisionFfnDim, o.PatchSize, o.TemporalPatchSize, o.SpatialMergeSize));
        Assert.Equal((1000000.0, 128000, 3136, 12845056, 8192), (o.RoPETheta, o.MaxSequenceLength, o.MinPixels, o.MaxPixels, o.MaxGenerationLength));
        Assert.Equal(new[] { 16, 24, 24 }, o.RotarySections);
        Assert.False(o.TieWordEmbeddings);
        o.DecoderDim = 24;
        o.SystemPrompt = "Think.";
        var copy = new QVQ72BOptions(o);
        Assert.Equal((24, 80, "Think."), (copy.DecoderDim, copy.NumDecoderLayers, copy.SystemPrompt));
    }
}
