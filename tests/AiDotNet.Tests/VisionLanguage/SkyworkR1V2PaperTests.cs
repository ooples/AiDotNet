using System;
using System.Threading.Tasks;
using AiDotNet.Agentic.Models;
using AiDotNet.ModelLoading.Pretrained;
using AiDotNet.Tokenization.Interfaces;
using AiDotNet.VisionLanguage.Reasoning;
using Xunit;

namespace AiDotNet.Tests.VisionLanguage;

/// <summary>
/// Skywork R1V2 against the published code it shares with Skywork R1V and its own conversation template
/// (tools/reference-data/skywork_r1v_reference.py).
/// </summary>
public sealed class SkyworkR1V2PaperTests : IDisposable
{
    private readonly VisualChatReference _reference = new("skywork_r1v_reference.json");

    public void Dispose() => _reference.Dispose();

    private static SkyworkR1V2<double> Create(PretrainedSource? source, ITokenizer? tokenizer) =>
        new(SkyworkR1VPaperTests.Architecture(), SkyworkR1VPaperTests.Shrink(new SkyworkR1V2Options(), source, tokenizer), KimiVLPaperTests.Sgd());

    [Fact(Timeout = 600000)]
    public async Task ScoresAndAnswer_MatchThePublishedCode()
    {
        await Task.Yield();
        var expected = SkyworkR1VPaperTests.Part(_reference, "r1v2");
        var tokenizer = SkyworkR1VPaperTests.Characters("<|im_end|>");
        // The published files name InternVL's class.
        using var model = Create(_reference.Checkpoint(config: c => c["model_type"] = "internvl_chat"), tokenizer);
        VisualChatReference.Same(VisualChatReference.Values(expected, "logits"), model.Predict(KimiVLPaperTests.Batch(_reference)), "scores");
        var response = await model.GetResponseAsync(SkyworkR1VPaperTests.Conversation(_reference), new ChatOptions { Temperature = 0 });
        Assert.Equal((string?)expected["answer"], response.Message.Text);
        Assert.Contains((string?)expected["prompt"], tokenizer.Texts);
    }

    [Fact(Timeout = 600000)]
    public async Task SavedAndClonedModels_PredictTheSame()
    {
        await Task.Yield();
        using var model = Create(_reference.Checkpoint(), SkyworkR1VPaperTests.Characters("<|im_end|>"));
        var expected = model.Predict(_reference.Image(0)).ToArray();
        using var loaded = Create(null, SkyworkR1VPaperTests.Characters("<|im_end|>"));
        loaded.Deserialize(model.Serialize());
        using var clone = Assert.IsType<SkyworkR1V2<double>>(model.DeepCopy());
        Assert.Equal(expected, loaded.Predict(_reference.Image(0)).ToArray());
        Assert.Equal(expected, clone.Predict(_reference.Image(0)).ToArray());
    }

    [Fact]
    public void Defaults_AreThePublishedConfiguration()
    {
        var o = new SkyworkR1V2Options();
        Assert.Equal((5120, 64, 40960, 0.4, "QwQ-32B"), (o.DecoderDim, o.NumDecoderLayers, o.MaxSequenceLength, o.DropPathRate, o.LanguageModelName));
        o.VisionFfnDim = 5;
        o.SystemPrompt = "Think.";
        var copy = new SkyworkR1V2Options(o);
        Assert.Equal((5, 40960, "Think."), (copy.VisionFfnDim, copy.MaxSequenceLength, copy.SystemPrompt));
    }
}
