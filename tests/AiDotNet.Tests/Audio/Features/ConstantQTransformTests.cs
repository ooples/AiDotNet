using System;
using System.Threading.Tasks;
using AiDotNet.Audio.Features;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.Audio.Features;

/// <summary>
/// Invariants of the Constant-Q Transform (Brown 1991): geometric bin centres, one bin per pitch, a
/// linear transform before the magnitude, and a calibrated magnitude.
/// </summary>
/// <remarks>
/// <para>
/// ConstantQTransform is a fixed signal transform: Train does nothing and Predict is Transform. No
/// generated model family describes it, so the scaffold generator excludes it and points here. A
/// construction smoke test was its only coverage.
/// </para>
/// <para>
/// The configuration is small enough to reason about exactly. At 8 kHz with fMin 200 Hz, 12 bins per
/// octave and 2 octaves, Q = 1 / (2^(1/12) - 1), about 16.8, so the longest window, at bin 0, is
/// ceil(Q * 8000 / 200) = 673 samples. Frames are centred on t * hop (librosa.cqt, center=True), so the
/// middle frame of a one-second signal sees a complete window in every bin.
/// </para>
/// </remarks>
public class ConstantQTransformTests
{
    private const int SampleRate = 8000;
    private const double FMin = 200.0;
    private const int BinsPerOctave = 12;
    private const int Octaves = 2;
    private const int Hop = 128;
    private const int Samples = 8000;
    private const int Middle = Samples / 2 / Hop;

    private static ConstantQTransform<double> Create()
        => new(sampleRate: SampleRate, fMin: FMin, binsPerOctave: BinsPerOctave, numOctaves: Octaves, hopLength: Hop);

    private static Tensor<double> Tone(double frequency, double amplitude)
    {
        var audio = new Tensor<double>(new[] { Samples });
        for (int i = 0; i < Samples; i++)
        {
            audio[i] = amplitude * Math.Sin(2.0 * Math.PI * frequency * i / SampleRate);
        }

        return audio;
    }

    [Fact(Timeout = 60000)]
    public async Task Output_HasOneRowPerFrameAndOneColumnPerBin()
    {
        await Task.Yield();
        var cqt = Create();

        var spectrum = cqt.Transform(Tone(440.0, 1.0));

        // Frames are centred on t * hop with zeros outside the signal, as librosa.cqt frames them: 1 + n / hop.
        int expectedFrames = 1 + Samples / Hop;
        Assert.Equal(BinsPerOctave * Octaves, cqt.NumBins);
        Assert.Equal(new[] { expectedFrames, cqt.NumBins }, spectrum.Shape.ToArray());
    }

    [Fact(Timeout = 60000)]
    public async Task BinCentres_AreGeometricFromFMin()
    {
        await Task.Yield();
        var cqt = Create();

        Assert.Equal(FMin, cqt.Frequencies[0], 9);
        for (int k = 0; k + BinsPerOctave < cqt.NumBins; k++)
        {
            // One octave up doubles the frequency: that is what constant Q means.
            Assert.Equal(2.0 * cqt.Frequencies[k], cqt.Frequencies[k + BinsPerOctave], 9);
        }
    }

    [Theory(Timeout = 60000)]
    [InlineData(0)]
    [InlineData(5)]
    [InlineData(12)]
    [InlineData(23)]
    public async Task ToneAtABinCentre_PeaksInThatBin(int bin)
    {
        await Task.Yield();
        var cqt = Create();

        var spectrum = cqt.Transform(Tone(cqt.Frequencies[bin], 1.0));

        int loudest = 0;
        for (int k = 1; k < cqt.NumBins; k++)
        {
            if (spectrum[Middle, k] > spectrum[Middle, loudest]) loudest = k;
        }

        Assert.Equal(bin, loudest);
    }

    [Theory(Timeout = 60000)]
    [InlineData(0)]
    [InlineData(12)]
    [InlineData(23)]
    public async Task ToneAtABinCentre_HasTheCalibratedMagnitude(int bin)
    {
        await Task.Yield();
        var cqt = Create();
        const double amplitude = 0.8;

        var spectrum = cqt.Transform(Tone(cqt.Frequencies[bin], amplitude));

        // Each kernel is a Hann-windowed complex exponential normalised by its length, so a sine of
        // amplitude A at the bin's own frequency gives |sum| = A * mean(window) / 2 = A / 4, up to the
        // negligible image of the negative frequency. A normalisation error would miss by a factor.
        Assert.InRange(spectrum[Middle, bin], 0.95 * amplitude / 4.0, 1.05 * amplitude / 4.0);
    }

    [Fact(Timeout = 60000)]
    public async Task ScalingTheSignal_ScalesTheMagnitudeByTheSameFactor()
    {
        await Task.Yield();
        var cqt = Create();
        var signal = Tone(311.0, 0.5);
        var scaled = Tone(311.0, 1.5);

        var baseline = cqt.Transform(signal);
        var tripled = cqt.Transform(scaled);

        // The transform is linear before the magnitude, and |c z| = |c| |z|.
        for (int i = 0; i < baseline.Length; i++)
        {
            Assert.Equal(3.0 * baseline[i], tripled[i], 9);
        }
    }

    [Fact(Timeout = 60000)]
    public async Task Silence_GivesZero()
    {
        await Task.Yield();
        var cqt = Create();

        var spectrum = cqt.Transform(new Tensor<double>(new[] { Samples }));

        for (int i = 0; i < spectrum.Length; i++)
        {
            Assert.Equal(0.0, spectrum[i]);
        }
    }

    [Fact(Timeout = 60000)]
    public async Task Transform_IsDeterministic()
    {
        await Task.Yield();
        var cqt = Create();
        var signal = Tone(523.25, 0.7);

        var first = cqt.Transform(signal);
        var second = cqt.Transform(signal);

        for (int i = 0; i < first.Length; i++)
        {
            Assert.Equal(first[i], second[i]);
        }
    }

    /// <summary>
    /// Issue #2984: every bin of a frame must describe the same instant. A unit click at sample n peaks, in every
    /// bin, at the frame centred nearest n. The previous kernels started at t * hop, so each bin was centred N_k / 2
    /// samples later and low bins lagged high ones (argmax over frames 43, 53, 58, 60, 61 for the bins below).
    /// </summary>
    /// <remarks>
    /// Expected frames from librosa 1.0.1 (F:/refvenv):
    /// <code>
    /// y = np.zeros(8000); y[pos] = 1.0
    /// C = np.abs(librosa.cqt(y, sr=8000, hop_length=64, fmin=55.0, n_bins=60, bins_per_octave=12))
    /// C.shape                                              # (60, 126)
    /// [int(np.argmax(C[k])) for k in (0, 12, 24, 36, 48, 59)]
    /// # pos 3990 -> [62, 62, 62, 62, 62, 62];  pos 2500 -> [39, 39, 39, 39, 39, 39]
    /// </code>
    /// </remarks>
    [Theory(Timeout = 60000)]
    [InlineData(3990, 62)]
    [InlineData(2500, 39)]
    public async Task Click_PeaksAtTheSameFrameInEveryBin_AsLibrosaCqt(int position, int expectedFrame)
    {
        await Task.Yield();
        var cqt = new ConstantQTransform<double>(sampleRate: 8000, fMin: 55.0, binsPerOctave: 12, numOctaves: 5, hopLength: 64);
        var click = new Tensor<double>(new[] { 8000 });
        click[position] = 1.0;

        var spectrum = cqt.Transform(click);

        Assert.Equal(new[] { 126, 60 }, spectrum.Shape.ToArray());
        foreach (int bin in new[] { 0, 12, 24, 36, 48, 59 })
        {
            int loudest = 0;
            for (int t = 1; t < spectrum.Shape[0]; t++)
            {
                if (spectrum[t, bin] > spectrum[loudest, bin]) loudest = t;
            }

            Assert.Equal(expectedFrame, loudest);
        }
    }

    /// <summary>
    /// Issue #2984: the time axis is the last axis. A [channels, samples] waveform used to be read as one sample long
    /// (output [1, bins] from sample 0); each channel must give exactly its own rank-1 transform.
    /// </summary>
    [Fact(Timeout = 60000)]
    public async Task ChannelsBySamples_TransformsEachChannelAlongTheLastAxis()
    {
        await Task.Yield();
        var cqt = Create();
        var a = Tone(440.0, 0.6);
        var b = Tone(311.0, 0.3);
        var stacked = new Tensor<double>(new[] { 2, Samples });
        for (int i = 0; i < Samples; i++)
        {
            stacked[0, i] = a[i];
            stacked[1, i] = b[i];
        }

        var both = cqt.Transform(stacked);
        var first = cqt.Transform(a);
        var second = cqt.Transform(b);

        Assert.Equal(new[] { 2, 1 + Samples / Hop, cqt.NumBins }, both.Shape.ToArray());
        for (int t = 0; t < first.Shape[0]; t++)
        {
            for (int k = 0; k < cqt.NumBins; k++)
            {
                Assert.Equal(first[t, k], both[0, t, k], 12);
                Assert.Equal(second[t, k], both[1, t, k], 12);
            }
        }

        var complex = cqt.TransformComplex(stacked);
        Assert.Equal(new[] { 2, 1 + Samples / Hop, cqt.NumBins, 2 }, complex.Shape.ToArray());
        double re = complex[1, Middle, 5, 0], im = complex[1, Middle, 5, 1];
        Assert.Equal(second[Middle, 5], Math.Sqrt(re * re + im * im), 12);
    }
}
