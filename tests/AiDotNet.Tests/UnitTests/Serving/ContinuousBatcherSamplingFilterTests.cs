// Regression tests for #2946: the continuous batcher's sampling filters must follow the Hugging Face
// transformers warpers (TopKLogitsWarper, then TopPLogitsWarper, then MinPLogitsWarper).

using System.Threading.Tasks;
using AiDotNet.Serving.ContinuousBatching;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Serving;

public class ContinuousBatcherSamplingFilterTests
{
    [Fact(Timeout = 60000)]
    public async Task TopKThenTopP_MeasuresTheNucleusOverTheTopKSurvivors()
    {
        await Task.Yield();
        // transformers: softmax(TopPLogitsWarper(0.5)(TopKLogitsWarper(2)(log p))) = [1, 0, 0]. Top-p first kept
        // [0.5333, 0.4667, 0], sampling token 1 47% of the time.
        var probs = new[] { 0.40f, 0.35f, 0.25f };
        ContinuousBatcher<double>.ApplySamplingFilters(probs, topK: 2, topP: 0.5f, minP: 0f);

        Assert.Equal(1.0, probs[0], 6);
        Assert.Equal(0.0f, probs[1]);
        Assert.Equal(0.0f, probs[2]);
    }

    [Fact(Timeout = 60000)]
    public async Task TopP_HeadSummingExactlyToTopP_KeepsNoExtraToken()
    {
        await Task.Yield();
        // transformers TopPLogitsWarper(0.5) on [0.5, 0.25, 0.25] keeps only the first token (the smallest set whose
        // mass is at least top_p); a strict ">" kept [0.6667, 0.3333, 0].
        var probs = new[] { 0.5f, 0.25f, 0.25f };
        ContinuousBatcher<double>.ApplySamplingFilters(probs, topK: 0, topP: 0.5f, minP: 0f);

        Assert.Equal(1.0, probs[0], 6);
        Assert.Equal(0.0f, probs[1]);
        Assert.Equal(0.0f, probs[2]);
    }

    [Fact(Timeout = 60000)]
    public async Task TopP_StillKeepsTheTokenThatCrossesTheThreshold()
    {
        await Task.Yield();
        // [0.4, 0.35, 0.25] with top_p = 0.5: 0.4 < 0.5, so the nucleus is the first two tokens, renormalized.
        var probs = new[] { 0.40f, 0.35f, 0.25f };
        ContinuousBatcher<double>.ApplySamplingFilters(probs, topK: 0, topP: 0.5f, minP: 0f);

        Assert.Equal(0.40 / 0.75, probs[0], 5);
        Assert.Equal(0.35 / 0.75, probs[1], 5);
        Assert.Equal(0.0f, probs[2]);
    }
}
