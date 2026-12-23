using System;
using System.Threading.Tasks;
using AiDotNet.Agentic.Models;
using AiDotNet.ModelLoading.Pretrained;
using AiDotNet.Tokenization.Interfaces;
using AiDotNet.VisionLanguage.Reasoning;
using Newtonsoft.Json.Linq;
using Xunit;
using ChatMessage = AiDotNet.Agentic.Models.ChatMessage;

namespace AiDotNet.Tests.VisionLanguage;

/// <summary>
/// Kimi-VL-Thinking against the published code it shares with Kimi-VL (tools/reference-data/kimi_vl_reference.py), and against
/// its published configuration and model card.
/// </summary>
public sealed class KimiVLThinkingPaperTests : IDisposable
{
    private readonly VisualChatReference _reference = new("kimi_vl_reference.json");

    public void Dispose() => _reference.Dispose();

    private static VisualChatReference.CharacterPieces Characters() => new(KimiVLPaperTests.Pieces, "[EOS]", "<|im_end|>");

    private static KimiVLThinking<double> Create(PretrainedSource? source, ITokenizer? tokenizer) =>
        new(KimiVLPaperTests.Architecture(), KimiVLPaperTests.Shrink(new KimiVLThinkingOptions(), source, tokenizer), KimiVLPaperTests.Sgd());

    [Fact(Timeout = 600000)]
    public async Task AnswerAndTrainingStep_MatchThePublishedCode()
    {
        await Task.Yield();
        var tokenizer = Characters();
        using var model = Create(_reference.Checkpoint(), tokenizer);
        var response = await model.GetResponseAsync(new[]
        {
            new ChatMessage(ChatRole.User, new AiContent[] { _reference.Bitmap(1), new TextContent("What is\nthis? ") }),
            ChatMessage.Assistant("A cat."),
            new ChatMessage(ChatRole.User, new AiContent[] { new TextContent("Both: "), _reference.Bitmap(2), _reference.Bitmap(4), new TextContent("same?") }),
        }, new ChatOptions { Temperature = 0 });
        Assert.Equal((string?)_reference.Fixture["answer"], response.Message.Text);
        Assert.Contains((string?)_reference.Fixture["prompt"], tokenizer.Texts);
        model.Train(KimiVLPaperTests.Batch(_reference), KimiVLPaperTests.Answers(_reference));
        Assert.Equal((double)VisualChatReference.Get<JValue>(_reference.Fixture, "loss"), model.GetLastLoss(), 10);
        model.Train(KimiVLPaperTests.Batch(_reference), KimiVLPaperTests.Answers(_reference));
        Assert.Equal((double)VisualChatReference.Get<JValue>(_reference.Fixture, "loss_after"), model.GetLastLoss(), 9);
    }

    [Fact(Timeout = 600000)]
    public async Task SavedAndClonedModels_PredictTheSame()
    {
        await Task.Yield();
        using var model = Create(_reference.Checkpoint(), Characters());
        var expected = model.Predict(_reference.Image(0)).ToArray();
        using var loaded = Create(null, Characters());
        loaded.Deserialize(model.Serialize());
        using var clone = Assert.IsType<KimiVLThinking<double>>(model.DeepCopy());
        Assert.Equal(expected, loaded.Predict(_reference.Image(0)).ToArray());
        Assert.Equal(expected, clone.Predict(_reference.Image(0)).ToArray());
    }

    [Fact]
    public void Defaults_AreThePublishedConfiguration()
    {
        var o = new KimiVLThinkingOptions();
        Assert.Equal((2048, 27, 64, 4096, 32768), (o.DecoderDim, o.NumDecoderLayers, o.NumExperts, o.MaxVisualTokens, o.MaxGenerationLength));
        o.NumExperts = 5;
        o.SystemPrompt = "Think.";
        var copy = new KimiVLThinkingOptions(o);
        Assert.Equal((5, 4096, "Think."), (copy.NumExperts, copy.MaxVisualTokens, copy.SystemPrompt));
    }
}
