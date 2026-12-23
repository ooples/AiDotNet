using System;
using System.Linq;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.TextToSpeech.EndToEnd;
using Xunit;

namespace AiDotNet.Tests.TextToSpeech.FromPapers;

/// <summary>The speaker embedding over evenly spaced windows (Chung et al. 2020, arXiv:2003.11982, evaluation protocol).</summary>
public class SpeakerWindowAverageTests
{
    private const double Window = 0.1;                                                                // 1600 samples
    private static readonly HaspSpeakerEncoder<double> Encoder = new(AiDotNetEngine.Current, 6, new[] { 2, 2, 2, 2 });

    private static double[] Wave(int samples) =>
        Enumerable.Range(0, samples).Select(i => 0.4 * Math.Sin(0.05 * i + 0.00002 * i * i) + 0.1 * Math.Cos(0.21 * i)).ToArray();

    private static Tensor<double> Audio(double[] samples) => new(samples, new[] { samples.Length });

    [Theory]
    [InlineData(1, new[] { 0 })]
    [InlineData(3, new[] { 0, 1200, 2400 })]
    [InlineData(5, new[] { 0, 600, 1200, 1800, 2400 })]
    public void Embedding_IsTheNormalizedMeanOfTheWindows(int windows, int[] starts)
    {
        var wave = Wave(4000);
        var parts = starts.Select(s => Encoder.Embed(Audio(wave.Skip(s).Take(1600).ToArray())).ToArray()).ToArray();
        var mean = Enumerable.Range(0, 6).Select(d => parts.Average(p => p[d])).ToArray();
        double length = Math.Sqrt(mean.Sum(v => v * v));
        var actual = Encoder.DVector(Audio(wave), windows, Window).ToArray();
        for (int d = 0; d < 6; d++) Assert.Equal(mean[d] / length, actual[d], 8);
        Assert.Equal(1.0, actual.Sum(v => v * v), 8);
    }

    [Theory]
    [InlineData(1000)]
    [InlineData(1600)]
    public void AudioNoLongerThanAWindow_IsEmbeddedAsAWhole(int samples)
    {
        var audio = Audio(Wave(samples));
        Assert.Equal(Encoder.Embed(audio).ToArray(), Encoder.DVector(audio, 10, Window).ToArray());
    }

    [Fact]
    public void Defaults_AreTenWindowsOfFourSeconds()
    {
        var parameters = typeof(HaspSpeakerEncoder<double>).GetMethods().Single(m => m.Name == "DVector").GetParameters();
        Assert.Equal(10, parameters[1].DefaultValue);
        Assert.Equal(4.0, parameters[2].DefaultValue);
    }

    [Fact]
    public void WrongWindows_AreRefused()
    {
        var audio = Audio(Wave(2000));
        Assert.Throws<ArgumentOutOfRangeException>(() => Encoder.DVector(audio, 0, Window));
        Assert.Throws<ArgumentOutOfRangeException>(() => Encoder.DVector(audio, 2, 0));
        Assert.Throws<ArgumentOutOfRangeException>(() => Encoder.DVector(audio, 2, double.NaN));
    }
}
