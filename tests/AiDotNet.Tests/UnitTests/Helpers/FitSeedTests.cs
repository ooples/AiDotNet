using AiDotNet.Helpers;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Helpers;

public class FitSeedTests
{
    // These values are a promise: a seed saved by one release must give the same run in the next. If this test fails,
    // the derivation changed and every seeded run with it; do not update the numbers.
    [Theory]
    [InlineData(42, "split", 193460442)]
    [InlineData(42, "init/layer/3", 2036262241)]
    [InlineData(42, "shuffle/epoch/2", 1647478889)]
    [InlineData(42, "search/trial/5/init", 1208850754)]
    [InlineData(0, "split", 188048968)]
    [InlineData(-42, "split", 1764417355)]
    [InlineData(int.MaxValue, "split", 384177323)]
    public void Derive_GivesTheRecordedValue(int seed, string path, int expected)
        => Assert.Equal(expected, FitSeed.Derive(seed, path));

    [Fact]
    public void Start_UsesTheConfiguredSeed_AndRepeats()
    {
        var first = FitSeed.Start(7, out int used);
        var second = FitSeed.Start(used, out _);

        Assert.Equal(7, used);
        Assert.Equal(first.Next(), second.Next());
    }

    [Fact]
    public void Start_WithoutASeed_DrawsOneThatRepeatsTheStream()
    {
        var first = FitSeed.Start(null, out int used);
        var second = FitSeed.Start(used, out _);

        Assert.True(used >= 0);
        Assert.Equal(first.Next(), second.Next());
    }
}
