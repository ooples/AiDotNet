using AiDotNet.Finance.Forecasting.Foundation;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Finance;

/// <summary>The window of a forecaster that decodes one step at a time with a limited context.</summary>
public class StepWindowTests
{
    [Theory]
    [InlineData(1, 1, 4)]
    [InlineData(2, 2, 3)]
    [InlineData(3, 3, 2)]
    public void StepWindow_DropsTheStrideAtOnce(int stride, int secondStart, int kept)
    {
        // A limit of 4 and a sequence that starts at 4: the next step passes the limit.
        var window = new StepWindow(limit: 4, stride);
        window.Advance(4);
        Assert.Equal((0, false, false), (window.Start, window.Continues, window.NextContinues));
        window.Advance(5);
        Assert.Equal((secondStart, false, stride > 1), (window.Start, window.Continues, window.NextContinues));
        Assert.Equal(kept, 5 - window.Start);
        window.Advance(6);
        Assert.Equal(stride > 1, window.Continues);
    }
}
