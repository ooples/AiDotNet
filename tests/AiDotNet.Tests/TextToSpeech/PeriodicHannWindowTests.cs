using AiDotNet.TextToSpeech.Vocoders;
using Xunit;

namespace AiDotNet.Tests.TextToSpeech;

public sealed class PeriodicHannWindowTests
{
    // torch.hann_window(n) (periodic) and scipy.signal.get_window("hann", n).
    [Theory]
    [InlineData(1, new[] { 1.0 })]
    [InlineData(2, new[] { 0.0, 1.0 })]
    [InlineData(4, new[] { 0.0, 0.5, 1.0, 0.5 })]
    public void Coefficients_MatchTorchHannWindow(int length, double[] expected)
    {
        for (int n = 0; n < length; n++)
            Assert.Equal(expected[n], PeriodicHann.Coefficient(n, length), 12);
    }
}
