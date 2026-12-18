using System;
using System.Linq;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.TextToSpeech.CodecBased;
using AiDotNet.TextToSpeech.EndToEnd;
using AiDotNet.TextToSpeech.Vocoders;
using AiDotNet.VisionLanguage.VideoLanguage;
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
    public void CsmWriteDraws_FillsTheParameterTensorInPlaceInDrawOrder()
    {
        var weights = new Tensor<float>(new[] { 2, 3 });
        var before = weights;
        int next = 0;
        CSM<float>.WriteDraws(weights, () => 0.1 * ++next);

        Assert.Same(before, weights);
        var values = weights.ToArray();
        for (int i = 0; i < values.Length; i++) Assert.Equal((float)(0.1 * (i + 1)), values[i]);
    }

    /// <summary>A tensor larger than the bounded draw buffer is filled across chunk boundaries in flat draw order.</summary>
    [Fact]
    public void CsmWriteDraws_SpansSeveralChunksInDrawOrder()
    {
        var weights = new Tensor<float>(new[] { 3, 50_001 });   // 150003 values: two full 65536 chunks and a partial one
        var before = weights;
        int next = 0;
        CSM<float>.WriteDraws(weights, () => ++next);

        Assert.Same(before, weights);
        Assert.Equal(weights.Length, next);
        var values = weights.ToArray();
        for (int i = 0; i < values.Length; i++) Assert.Equal((float)(i + 1), values[i]);
    }

    [Fact]
    public void VideoLLaMA3SpatialMerge_MatchesTheSequentialPerElementScan()
    {
        var input = new[] { 1f, 1.1f, 1.3f, -2f, -2.2f, 0.5f, 0.7f, 1e-9f };
        var expected = (float[])input.Clone();
        for (int d = 0; d < expected.Length - 1; d++)
        {
            double a = expected[d], b = expected[d + 1];
            double sim = a * b / ((Math.Abs(a) + 1e-8) * (Math.Abs(b) + 1e-8));
            if (sim > 0.85) expected[d] = expected[d + 1] = (float)((a + b) / 2.0);
        }

        var actual = (float[])input.Clone();
        VideoLLaMA3<float>.MergeSimilarNeighbours(actual, actual.Length, 0.85);

        Assert.Equal(expected, actual);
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
