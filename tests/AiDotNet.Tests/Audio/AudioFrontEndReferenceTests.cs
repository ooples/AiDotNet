using System;
using System.Collections.Generic;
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

        // ln(sum_m power_m) of frame 10. The issue's 8.007 is this sum through the pre-#2891 floor-binned mel
        // filterbank; with librosa's continuous-frequency triangles (no empty bands) it is 7.919.
        double expected = Math.Log(power.Skip(10 * 40).Take(40).Sum());
        Assert.Equal(7.919, expected, 3);
        Assert.Equal(expected, mfcc[13 * 10], 6);
    }

    [Theory]
    [InlineData(80)]
    [InlineData(128)]
    public void MelSpectrogram_FiltersAreContinuousHtkTriangles_EmptyOnlyWhereLibrosaIsEmpty(int nMels)
    {
        const int sr = 16000, nFft = 400, bins = nFft / 2 + 1;
        var fb = new MelSpectrogram<double>(sr, nMels, nFft, 160, 0, 8000, logMel: true).GetFilterbank().ToArray();

        // librosa.filters.mel(htk=True, norm=None) / torchaudio melscale_fbanks: triangles at f_k = k sr / n_fft,
        // each scaled here to unit sum (MelSpectrogram's normalisation). A band is empty exactly when no bin
        // frequency lies strictly inside its outer edges.
        var htk = MelFilterbanks.Htk(sr, nFft, nMels, 0, 8000);
        double hi = MelFilterbanks.HtkHzToMel(8000);
        var empty = new List<int>();
        for (int m = 0; m < nMels; m++)
        {
            double sum = 0;
            for (int k = 0; k < bins; k++) sum += htk[m, k];
            for (int k = 0; k < bins; k++)
                Assert.Equal(sum > 1e-8 ? htk[m, k] / sum : htk[m, k], fb[m * bins + k], 12);

            double lo = MelFilterbanks.HtkMelToHz(hi * m / (nMels + 1));
            double top = MelFilterbanks.HtkMelToHz(hi * (m + 2) / (nMels + 1));
            bool binInside = Enumerable.Range(0, bins).Any(k => k * (double)sr / nFft > lo && k * (double)sr / nFft < top);
            double rowMax = Enumerable.Range(0, bins).Max(k => fb[m * bins + k]);
            Assert.Equal(binInside, rowMax > 0);
            if (rowMax == 0) empty.Add(m);
        }

        // librosa 0.10.2 filters.mel(sr=16000, n_fft=400, n_mels, htk=True): no empty rows at 80 mels; at 128 mels
        // rows 0, 3, 6 and 13 are empty (librosa warns about them), and those are exactly the empty rows here.
        Assert.Equal(nMels == 80 ? Array.Empty<int>() : new[] { 0, 3, 6, 13 }, empty);
    }

    private sealed class WhisperProbe : WhisperModel<float>
    {
        public WhisperProbe(WhisperOptions options)
            : base(new NeuralNetworkArchitecture<float>(InputType.OneDimensional, NeuralNetworkTaskType.SequenceToSequence,
                inputSize: options.NumMels, outputSize: 51865), options)
        {
        }

        public Tensor<float> Features(Tensor<float> audio) => PreprocessAudio(audio);
    }

    [Fact]
    public void WhisperModel_PreprocessAudio_IsWhisperLogMelSpectrogram()
    {
        const int sr = 16000, nFft = 400, hop = 160, mels = 80, bins = nFft / 2 + 1;
        var tone = Tone(440, sr, sr);
        var model = new WhisperProbe(new WhisperOptions { ModelSize = WhisperModelSize.Tiny, MaxAudioLengthSeconds = 1, NumMels = mels });
        var features = model.Features(tone.Cast<float>());
        Assert.Equal(new[] { sr / hop, mels }, features.Shape.ToArray());

        // whisper.audio.log_mel_spectrogram: reflect-padded centred STFT with a periodic Hann window, stft[..., :-1],
        // librosa.filters.mel(sr=16000, n_fft=400, n_mels=80) (Slaney), log10(max(., 1e-10)), max(x, x.max() - 8),
        // (x + 4) / 4.
        var wave = tone.ToArray();
        int frames = wave.Length / hop;
        var padded = new double[wave.Length + nFft];
        for (int i = 0; i < padded.Length; i++)
        {
            int j = i - nFft / 2;
            if (j < 0) j = -j;
            if (j >= wave.Length) j = 2 * (wave.Length - 1) - j;
            padded[i] = wave[j];
        }
        var filters = MelFilterbanks.Slaney(sr, nFft, mels, 0, 8000);
        var log = new double[frames, mels];
        double max = double.NegativeInfinity;
        var power = new double[bins];
        for (int f = 0; f < frames; f++)
        {
            for (int k = 0; k < bins; k++)
            {
                double r = 0, im = 0;
                for (int n = 0; n < nFft; n++)
                {
                    double v = padded[f * hop + n] * 0.5 * (1 - Math.Cos(2 * Math.PI * n / nFft));
                    r += v * Math.Cos(2 * Math.PI * n * k / nFft);
                    im -= v * Math.Sin(2 * Math.PI * n * k / nFft);
                }
                power[k] = r * r + im * im;
            }
            for (int m = 0; m < mels; m++)
            {
                double s = 0;
                for (int k = 0; k < bins; k++) s += filters[m, k] * power[k];
                log[f, m] = Math.Log10(Math.Max(s, 1e-10));
                max = Math.Max(max, log[f, m]);
            }
        }

        var actual = features.ToArray();
        for (int f = 0; f < frames; f++)
            for (int m = 0; m < mels; m++)
            {
                double expected = (Math.Max(log[f, m], max - 8) + 4) / 4;
                Assert.True(Math.Abs(expected - actual[f * mels + m]) < 1e-3,
                    $"frame {f}, mel {m}: expected {expected}, got {actual[f * mels + m]}");
            }

        // The documented range: at most (max + 4) / 4, at least 2 below it (the 8-decade clamp).
        Assert.InRange(actual.Max(), (max + 4) / 4 - 1e-3, (max + 4) / 4 + 1e-3);
        Assert.True(actual.Min() >= (max + 4) / 4 - 2 - 1e-3);
    }

    [Fact]
    public void EcapaTdnn_ExtractEmbedding_AcceptsAWaveformThroughSpeechBrainFbank()
    {
        var options = new ECAPATDNNSpeakerOptions
        {
            NumMels = 8, Channels = [16, 16, 16, 48], KernelSizes = [5, 3, 3, 1], Dilations = [1, 2, 3, 1],
            Res2NetScale = 4, SEBottleneckDim = 8, AttentionChannels = 8, EmbeddingDim = 12
        };
        var speaker = new ECAPATDNNSpeaker<double>(new NeuralNetworkArchitecture<double>(
            InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: 8, outputSize: 12), options);
        var tone = Tone(200, 16000, 16000);

        var embedding = speaker.ExtractEmbedding(tone);

        Assert.Equal(new[] { 12 }, embedding.Shape.ToArray());
        var e = embedding.ToArray();
        Assert.Equal(1.0, Math.Sqrt(e.Sum(v => v * v)), 9);

        // The waveform path is speechbrain's Fbank of NumMels bands, sentence mean removed.
        var fbank = SpeechBrainFbank.Features(tone.ToArray(), SpeechBrainFbank.Filters(8, 16000));
        int frames = fbank.GetLength(0);
        var features = new Tensor<double>(new[] { frames, 8 });
        for (int f = 0; f < frames; f++)
            for (int m = 0; m < 8; m++) features[f, m] = fbank[f, m];
        var fromFeatures = speaker.ExtractEmbedding(features).ToArray();
        for (int i = 0; i < 12; i++) Assert.Equal(fromFeatures[i], e[i], 9);
    }
}
