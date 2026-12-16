using AiDotNet.PromptEngineering;
using AiDotNet.PromptEngineering.Analysis;
using Xunit;

namespace AiDotNet.Tests.PromptEngineering;

/// <summary>
/// Issue #2908: ContextWindowManager.SplitIntoChunks must stop once a chunk reaches the end of the text, and
/// TokenCountAnalyzer.GetModelPrice must price a model by the longest table key its name contains.
/// </summary>
public class ContextWindowAndPricingIssue2908Tests
{
    [Fact]
    public void SplitIntoChunks_StopsAtTheEnd_WithoutShrinkingTailChunks()
    {
        var text = string.Concat(Enumerable.Range(0, 100).Select(i => (char)('a' + i % 26)));

        var chunks = new ContextWindowManager(10).SplitIntoChunks(text, overlapTokens: 2);

        Assert.Equal(new[] { 40, 40, 36 }, chunks.Select(c => c.Length).ToArray());
        Assert.Equal(text.Substring(0, 40), chunks[0]);
        Assert.Equal(text.Substring(32, 40), chunks[1]);
        Assert.Equal(text.Substring(64), chunks[2]);
    }

    [Fact]
    public void SplitIntoChunks_WithoutOverlap_TilesTheText()
    {
        var text = new string('x', 100);

        var chunks = new ContextWindowManager(10).SplitIntoChunks(text);

        Assert.Equal(new[] { 40, 40, 20 }, chunks.Select(c => c.Length).ToArray());
    }

    [Theory]
    [InlineData("gpt-4o-mini", 0.005)]
    [InlineData("gpt-4o-2024-08-06", 0.005)]
    [InlineData("gpt-4-turbo-preview", 0.01)]
    [InlineData("gpt-3.5-turbo-16k-0613", 0.003)]
    [InlineData("gpt-4-0613", 0.03)]
    [InlineData("gpt-4", 0.03)]
    public void GetModelPrice_UsesTheLongestMatchingKey(string model, double expected)
    {
        Assert.Equal((decimal)expected, TokenCountAnalyzer.GetModelPrice(model));
    }
}
