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

    [Fact(Timeout = 60000)]
    public async Task GreedyArgMax_Decimal_ComparesNativelyAndKeepsFirstIndexOnTies()
    {
        await Task.Yield();
        // 1 and 1.0000000000000000000000000001 are the same double; the decimal argmax must still pick the larger one,
        // and an exact tie keeps the first index (strict greater-than).
        decimal near = decimal.Parse("1.0000000000000000000000000001", System.Globalization.CultureInfo.InvariantCulture);
        var flags = System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Static;
        var lastPosition = typeof(ContinuousBatcher<decimal>).GetMethod("ArgMaxLastPosition", flags);
        var atBatchPosition = typeof(ContinuousBatcher<decimal>).GetMethod("ArgMaxAtBatchPosition", flags);
        Assert.NotNull(lastPosition);
        Assert.NotNull(atBatchPosition);

        // [batch 2, positions 1, vocab 3]: row 0 has the near-tie maximum at index 1, row 1 an exact tie at 0 and 2.
        var logits = new Tensor<decimal>(new[] { 1m, near, 0.5m, 2m, -1m, 2m }, new[] { 2, 1, 3 });

        Assert.Equal(1, (int)atBatchPosition!.Invoke(null, new object[] { logits, 0, 0 })!);
        Assert.Equal(0, (int)atBatchPosition.Invoke(null, new object[] { logits, 1, 0 })!);
        var single = new Tensor<decimal>(new[] { 0m, 1m, near }, new[] { 1, 3 });
        Assert.Equal(2, (int)lastPosition!.Invoke(null, new object[] { single })!);
    }
}
