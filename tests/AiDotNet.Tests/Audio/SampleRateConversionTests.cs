using System;
using System.Linq;
using AiDotNet.Helpers;
using Xunit;

namespace AiDotNet.Tests.Audio;

/// <summary>The sample-rate converter the speech models use: pass-band level and phase, stop-band rejection and length.</summary>
public class SampleRateConversionTests
{
    private static double[] Tone(double frequency, int rate, int samples) =>
        Enumerable.Range(0, samples).Select(i => Math.Sin(2 * Math.PI * frequency * i / rate)).ToArray();

    [Theory]
    [InlineData(24000, 32000)]
    [InlineData(32000, 24000)]
    [InlineData(24000, 16000)]
    [InlineData(32000, 16000)]
    [InlineData(44100, 16000)]
    [InlineData(48000, 16000)]
    [InlineData(16000, 22050)]
    public void PassBandTones_KeepTheirLevelAndTheirTiming(int from, int to)
    {
        double nyquist = Math.Min(from, to) / 2.0;
        foreach (double fraction in new[] { 0.05, 0.25, 0.5, 0.8 })
        {
            double frequency = fraction * nyquist;
            var actual = AudioHelper<double>.ResampleSamples(Tone(frequency, from, from / 2), from, to);
            // The same tone sampled at the new rate: a level error or a delay would both show here.
            var expected = Tone(frequency, to, actual.Length);
            for (int i = actual.Length / 4; i < actual.Length * 3 / 4; i++)
                Assert.True(Math.Abs(expected[i] - actual[i]) <= 1e-4, $"{from} to {to}, {frequency} Hz, sample {i}: {expected[i]} vs {actual[i]}");
        }
    }

    [Theory]
    [InlineData(32000, 24000)]
    [InlineData(24000, 16000)]
    [InlineData(44100, 16000)]
    [InlineData(48000, 16000)]
    public void TonesAboveTheNewNyquist_AreRejected(int from, int to)
    {
        foreach (double fraction in new[] { 1.05, 1.1, 1.2 })
        {
            var actual = AudioHelper<double>.ResampleSamples(Tone(fraction * to / 2.0, from, from / 2), from, to);
            double peak = actual.Skip(actual.Length / 4).Take(actual.Length / 2).Max(v => Math.Abs(v));
            Assert.True(20 * Math.Log10(peak) < -120, $"{from} to {to} at {fraction} of the Nyquist rate: {20 * Math.Log10(peak)} dB");
        }
    }

    [Theory]
    [InlineData(24000, 16000, 1000, 667)]
    [InlineData(44100, 16000, 441, 160)]
    [InlineData(16000, 22050, 320, 441)]
    [InlineData(24000, 32000, 3, 4)]
    [InlineData(24000, 24000, 7, 7)]
    [InlineData(24000, 16000, 0, 0)]
    public void Length_IsTheDurationAtTheNewRate(int from, int to, int samples, int expected) =>
        Assert.Equal(expected, AudioHelper<double>.ResampleSamples(new double[samples], from, to).Length);

    [Theory]
    [InlineData(44100, 16000)]
    [InlineData(44101, 16000)]
    [InlineData(48000, 24000)]
    [InlineData(48001, 24000)]
    [InlineData(48001, 16000)]
    [InlineData(16000, 44101)]
    public void ShortImpulse_MatchesTheKaiserKernelEvenForCoprimeRates(int from, int to)
    {
        const int position = 17;
        var input = new double[37];
        input[position] = 1.0;
        var result = AudioHelper<double>.ResampleSamples(input, from, to);
        Assert.Equal((int)Math.Ceiling((double)input.Length * to / from), result.Length);
        double scale = Math.Min(1.0, (double)to / from) * 0.917347;
        for (int i = 0; i < result.Length; i++)
        {
            double t = (position - (double)i * from / to) * scale;
            double window = AudioHelper<double>.BesselI0(12.9846 * Math.Sqrt(1 - t * t / 2500)) / AudioHelper<double>.BesselI0(12.9846);
            double x = Math.PI * t;
            double expected = scale * window * (x == 0 ? 1.0 : Math.Sin(x) / x);
            Assert.Equal(expected, result[i], 12);
        }
    }

    [Fact]
    public void AnImpulse_StaysAtItsTime()
    {
        var impulse = new double[4800];
        impulse[2400] = 1;                                                    // 0.05 s at 48 kHz
        var actual = AudioHelper<double>.ResampleSamples(impulse, 48000, 16000);
        Assert.Equal(800, Array.IndexOf(actual, actual.Max()));
        for (int k = 1; k < 100; k++) Assert.Equal(actual[800 - k], actual[800 + k], 12);
    }
}
