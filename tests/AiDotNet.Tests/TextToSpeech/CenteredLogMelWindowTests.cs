using System;
using System.Linq;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.TextToSpeech.Vocoders;
using Xunit;

namespace AiDotNet.Tests.TextToSpeech;

/// <summary>A one-sample analysis window in <see cref="CenteredLogMel{T}"/>.</summary>
public class CenteredLogMelWindowTests
{
    /// <summary>
    /// torch.hann_window(1) is [1], so a one-sample window passes its sample through. The periodic formula gives 0,
    /// which left the normalized window's energy at 0 and filled the DFT tables with NaN.
    /// </summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void OneSampleWindow_IsTheUnitWindow(bool normalizedWindow)
    {
        var audio = new Tensor<double>(Enumerable.Range(0, 32).Select(i => Math.Sin(0.3 * i) + 1.5).ToArray(), new[] { 32 });
        var mel = new CenteredLogMel<double>(new CpuEngine(), 16000, 8, 4, 1, 2, 0, 8000, 1e-5,
            normalizedWindow: normalizedWindow, logarithm: false);

        var values = mel.Forward(audio).ToArray();

        Assert.All(values, v => Assert.False(double.IsNaN(v) || double.IsInfinity(v)));
        Assert.Contains(values, v => v > 0);
    }

    [Fact]
    public void OneSampleWindow_NormalizedMatchesUnnormalized()
    {
        // A unit window already has unit energy, so normalizing it changes nothing.
        var audio = new Tensor<double>(Enumerable.Range(0, 32).Select(i => Math.Cos(0.2 * i)).ToArray(), new[] { 32 });
        var plain = new CenteredLogMel<double>(new CpuEngine(), 16000, 8, 4, 1, 2, 0, 8000, 1e-5, logarithm: false);
        var normalized = new CenteredLogMel<double>(new CpuEngine(), 16000, 8, 4, 1, 2, 0, 8000, 1e-5,
            normalizedWindow: true, logarithm: false);

        Assert.Equal(plain.Forward(audio).ToArray(), normalized.Forward(audio).ToArray());
    }
}
