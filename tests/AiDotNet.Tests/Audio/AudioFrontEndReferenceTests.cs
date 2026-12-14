using System;
using System.Linq;
using AiDotNet.Audio.Features;
using AiDotNet.Audio.Speaker;
using AiDotNet.Audio.Whisper;
using AiDotNet.Diffusion.Audio;
using AiDotNet.Enums;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.Audio;

/// <summary>
/// Reference checks for the audio front ends of issue #2891 (chroma band, MFCC energy, Whisper log-mel and mel
/// filterbank, ECAPA-TDNN waveform input), each against the librosa / whisper / speechbrain formula computed here.
/// </summary>
public class AudioFrontEndReferenceTests
{
    private static Tensor<double> Tone(double frequency, int sampleRate, int length)
    {
        var t = new Tensor<double>(new[] { length });
        for (int i = 0; i < length; i++) t[i] = 0.5 * Math.Sin(2 * Math.PI * frequency * i / sampleRate);
        return t;
    }

    // librosa.filters.chroma(sr, n_fft, n_chroma=12, tuning=0, ctroct=5.0, octwidth=2, norm=2, base_c=True).
    private static double[,] LibrosaChroma(int sr, int nFft)
    {
        const int n = 12;
        var frqbins = new double[nFft];
        for (int k = 1; k < nFft; k++) frqbins[k] = n * Math.Log(k * (double)sr / nFft / (440.0 / 16), 2);
        frqbins[0] = frqbins[1] - 1.5 * n;
        var binwidth = new double[nFft];
        for (int k = 0; k < nFft - 1; k++) binwidth[k] = Math.Max(frqbins[k + 1] - frqbins[k], 1.0);
        binwidth[nFft - 1] = 1;
        var wts = new double[n, nFft];
        for (int k = 0; k < nFft; k++)
        {
            double norm = 0;
            for (int c = 0; c < n; c++)
            {
                double d = frqbins[k] - c + 6 + 10 * n;
                d = (d % n + n) % n - 6;
                wts[c, k] = Math.Exp(-0.5 * Math.Pow(2 * d / binwidth[k], 2));
                norm += wts[c, k] * wts[c, k];
            }
            double octave = Math.Exp(-0.5 * Math.Pow((frqbins[k] / n - 5.0) / 2.0, 2));
            for (int c = 0; c < n; c++) wts[c, k] = wts[c, k] / Math.Sqrt(norm) * octave;
        }
        int bins = nFft / 2 + 1;
        var rolled = new double[n, bins];
        for (int c = 0; c < n; c++)
            for (int k = 0; k < bins; k++) rolled[c, k] = wts[(c + 3) % n, k]; // np.roll(wts, -3, axis=0)
        return rolled;
    }

    [Theory]
    [InlineData(110.0)]
    [InlineData(440.0)]
    [InlineData(880.0)]
    public void Chroma_MatchesLibrosaChromaStftWeighting_AndPeaksAtA(double frequency)
    {
        const int sr = 16000, nFft = 2048, hop = 512, frame = 5;
        var tone = Tone(frequency, sr, sr);
        var chroma = new ChromaExtractor<double>(new ChromaOptions { SampleRate = sr, FftSize = nFft, HopLength = hop })
            .Extract(tone).ToArray().Skip(frame * 12).Take(12).ToArray();

        // Expected: the L2-normalised librosa chroma filter bank applied to this STFT's power spectrum.
        var engine = AiDotNetEngine.Current;
        var stft = new ShortTimeFourierTransform<double>(nFft: nFft, hopLength: hop).Forward(tone);
        var re = engine.TensorReal(stft).ToArray();
        var im = engine.TensorImag(stft).ToArray();
        int bins = nFft / 2 + 1;
        var fb = LibrosaChroma(sr, nFft);
        var expected = new double[12];
        for (int c = 0; c < 12; c++)
            for (int k = 0; k < bins; k++)
            {
                int i = frame * bins + k;
                expected[c] += fb[c, k] * (re[i] * re[i] + im[i] * im[i]);
            }
        double l2 = Math.Sqrt(expected.Sum(v => v * v));
        for (int c = 0; c < 12; c++) Assert.Equal(expected[c] / l2, chroma[c], 9);

        Assert.Equal(9, Array.IndexOf(chroma, chroma.Max())); // A
    }

    [Fact]
    public void Mfcc_EnergyCoefficient_IsLnOfSummedMelPower()
    {
        var x = Tone(440, 16000, 16000);
        var mfcc = new MfccExtractor<double>(new MfccOptions
        { SampleRate = 16000, FftSize = 512, HopLength = 160, NumMels = 40, IncludeEnergy = true }).Extract(x).ToArray();
        var power = new MelSpectrogram<double>(16000, 40, 512, 160, 0, null, logMel: false).Forward(x).ToArray();

        double expected = Math.Log(power.Skip(10 * 40).Take(40).Sum()); // ln(sum_m power_m) of frame 10
        Assert.Equal(8.007, expected, 3);
        Assert.Equal(expected, mfcc[13 * 10], 6);
    }
}
