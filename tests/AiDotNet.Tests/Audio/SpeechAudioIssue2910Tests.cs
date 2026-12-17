using AiDotNet.Audio.MusicAnalysis;
using AiDotNet.Diffusion.Audio;
using AiDotNet.Metrics;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.Audio;

/// <summary>
/// Issue #2910: GriffinLim momentum (fast Griffin-Lim on the complex spectrogram), BeatTracker's beat sequence (Ellis
/// DP over predecessors in [t - 2p, t - p/2]) and the corpus WER / CER of the batch metrics.
/// </summary>
public class SpeechAudioIssue2910Tests
{
    [Fact]
    public void GriffinLim_MomentumConvergesBetterThanPlainGriffinLim()
    {
        int sr = 16000, n = 8000;
        var sig = Enumerable.Range(0, n)
            .Select(i => 0.5 * Math.Sin(2 * Math.PI * (300 + 400.0 * i / n) * i / sr) + 0.3 * Math.Sin(2 * Math.PI * 1200 * i / sr))
            .ToArray();
        var stft = new ShortTimeFourierTransform<double>(512, 128);
        var magnitude = stft.Magnitude(new Tensor<double>(new[] { n }, new Vector<double>(sig)));

        double Convergence(double momentum)
        {
            var griffinLim = new GriffinLim<double>(512, 128, null, 60, momentum, seed: 1);
            var y = griffinLim.Reconstruct(magnitude, n);
            return griffinLim.ComputeSpectralConvergence(magnitude, y);
        }

        double plain = Convergence(0.0);
        double fast = Convergence(0.99);

        // librosa.griffinlim reaches 0.06-0.08 at momentum 0.99 and about 0.16 at 0 on this signal; the angle
        // extrapolation reached 0.52.
        Assert.True(fast < plain, $"momentum 0.99 gave {fast}, plain Griffin-Lim {plain}");
        Assert.True(fast < 0.12, $"momentum 0.99 spectral convergence {fast}");
    }

    private static Tensor<double> ClickTrack(double bpm, double firstClick, int sampleRate = 22050, double seconds = 10)
    {
        int n = (int)(sampleRate * seconds);
        var x = new double[n];
        double period = 60.0 / bpm;
        for (double t = firstClick; t < seconds; t += period)
        {
            int start = (int)Math.Round(t * sampleRate);
            for (int k = 0; k < sampleRate / 20 && start + k < n; k++)
                x[start + k] += Math.Exp(-k / (0.005 * sampleRate)) * Math.Sin(2 * Math.PI * 1000 * k / sampleRate);
        }

        return new Tensor<double>(new[] { n }, new Vector<double>(x));
    }

    [Theory]
    [InlineData(120.0, 0.25)]
    [InlineData(90.0, 0.1)]
    public void BeatTracker_ClickTrack_BeatsArePeriodicAndOnTheClicks(double bpm, double firstClick)
    {
        var result = new BeatTracker<double>().Track(ClickTrack(bpm, firstClick));
        var beats = result.BeatTimes;
        double period = 60.0 / bpm;

        Assert.True(beats.Count >= (int)(8 / period), $"only {beats.Count} beats");
        for (int i = 1; i < beats.Count; i++)
        {
            double gap = beats[i] - beats[i - 1];
            Assert.True(gap > 0.5 * period, $"beats {beats[i - 1]:F3} and {beats[i]:F3} are {gap:F3} s apart");
        }

        // Every beat sits on a click (the onset envelope lags the click by at most a few frames).
        foreach (double beat in beats)
        {
            double phase = (beat - firstClick) / period;
            double offset = Math.Abs(phase - Math.Round(phase)) * period;
            Assert.True(offset < 0.1, $"beat {beat:F3} is {offset:F3} s from the nearest click");
        }
    }

    [Fact]
    public void BeatTracker_ZeroTempoFlexibility_StillTracksTheClicks()
    {
        // TempoFlexibility = 0 is the documented lower bound: only the exact period is allowed, not a NaN chain.
        var options = new AiDotNet.Audio.MusicAnalysis.BeatTrackerOptions { TempoFlexibility = 0.0 };
        var beats = new BeatTracker<double>(options).Track(ClickTrack(120.0, 0.25)).BeatTimes;

        Assert.True(beats.Count >= 16, $"only {beats.Count} beats");
        Assert.All(beats, beat => Assert.False(double.IsNaN(beat)));
    }

    [Fact]
    public void BeatTracker_TrimBeats_KeepsTheLastQualifyingBeat()
    {
        // Two equally strong beats both pass the threshold; librosa keeps both (the trimmed range is inclusive).
        var trim = typeof(BeatTracker<double>).GetMethod("TrimBeats",
            System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Static)
            ?? throw new InvalidOperationException("TrimBeats not found");
        var kept = (List<int>?)trim.Invoke(null, new object[] { new[] { 1.0, 1.0 }, new List<int> { 0, 1 } })
            ?? throw new InvalidOperationException("TrimBeats returned null");

        Assert.Equal(new[] { 0, 1 }, kept);
    }

    [Fact]
    public void WordErrorRate_ComputeBatch_IsTheCorpusRate()
    {
        var hyp = new[] { "a b c d e f g h i j", "y" };
        var refs = new[] { "a b c d e f g h i j", "x" };

        double wer = new WordErrorRate().ComputeBatch(hyp, refs);

        Assert.Equal(1.0 / 11.0, wer, 12);
        Assert.Equal(TextRecognitionMetrics.WordErrorRate(refs, hyp), wer, 12);
    }

    [Fact]
    public void WordErrorRate_IsCaseSensitiveLikeJiwer()
    {
        Assert.Equal(1.0, new WordErrorRate().Compute("The Cat", "the cat"), 12);
        Assert.Equal(TextRecognitionMetrics.WordErrorRate("the cat", "The Cat"), new WordErrorRate().Compute("The Cat", "the cat"), 12);
    }

    [Fact]
    public void CharacterErrorRate_ComputeBatch_IsTheCorpusRate()
    {
        var hyp = new[] { "abcdefghij", "y" };
        var refs = new[] { "abcdefghij", "x" };

        double cer = new CharacterErrorRate().ComputeBatch(hyp, refs);

        Assert.Equal(1.0 / 11.0, cer, 12);
        Assert.Equal(TextRecognitionMetrics.CharacterErrorRate(refs, hyp), cer, 12);
    }
}
