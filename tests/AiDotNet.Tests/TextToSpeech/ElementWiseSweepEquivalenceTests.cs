using System;
using System.Linq;
using AiDotNet.Tensors.Engines;
using AiDotNet.TextToSpeech.EndToEnd;
using AiDotNet.TextToSpeech.Vocoders;
using Xunit;

namespace AiDotNet.Tests.TextToSpeech;

/// <summary>
/// Pins TTS members whose element loops became bulk array work (#2490) to the per-element arithmetic they replaced.
/// </summary>
public class ElementWiseSweepEquivalenceTests
{
    [Fact]
    public void CenteredLogMel_HtkAreaNormalization_MatchesPerElementFloatProducts()
    {
        const int sampleRate = 16000, fft = 64, mels = 8;
        const double fMin = 0.0, fMax = 8000.0;
        int bins = fft / 2 + 1;
        var transform = new CenteredLogMel<float>(new CpuEngine(), sampleRate, fft, 16, fft, mels, fMin, fMax, 1e-5,
            htkScale: true, htkAreaNormalization: true);

        var bank = HaspSpeakerEncoder<float>.HtkMelFilterbank(bins, mels, sampleRate, fMin, fMax).ToArray();
        double lowMel = 2595 * Math.Log10(1 + fMin / 700), highMel = 2595 * Math.Log10(1 + fMax / 700);
        double Hz(int i) => 700 * (Math.Pow(10, (lowMel + i * (highMel - lowMel) / (mels + 1)) / 2595) - 1);
        var actual = transform.MelFilterbank.ToArray();
        for (int k = 0; k < bins; k++)
            for (int m = 0; m < mels; m++)
            {
                float expected = bank[k * mels + m] * (float)(2 / (Hz(m + 2) - Hz(m)));
                Assert.Equal(expected, actual[k * mels + m]);
            }
    }

    [Fact]
    public void EnergyPriorStd_RepeatsEachFramesClampedLevel()
    {
        var options = new PriorGradOptions { EnergyMin = 0.5, EnergyMax = 3.0, MinStd = 0.1 };
        var energy = new[] { 0.2, 0.9, 2.5, 7.0 };
        const int repeat = 3;

        var std = EnergyPrior.Std<double>(energy, options, repeat);

        Assert.Equal(new[] { 1, 1, energy.Length * repeat }, std.Shape.ToArray());
        var values = std.ToArray();
        for (int f = 0; f < energy.Length; f++)
        {
            double expected = Math.Max((Math.Min(energy[f], 3.0) - 0.5) / (3.0 - 0.5), 0.1);
            for (int i = 0; i < repeat; i++) Assert.Equal(expected, values[f * repeat + i]);
        }
    }
}
