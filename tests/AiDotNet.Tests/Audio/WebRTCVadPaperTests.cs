using System;
using System.Linq;
using AiDotNet.Audio.VoiceActivity;
using AiDotNet.LossFunctions;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.Audio;

/// <summary>WebRTC's voice activity detector against the original C code, compiled (webrtcvad), and against the values of its own unit tests.</summary>
public class WebRTCVadPaperTests
{
    // Bursts of a gliding voice that grow over noise whose level drifts, so that the four modes disagree.
    private static double[] Signal(int rate)
    {
        var x = new double[rate * 5];
        long r = 7;
        for (int n = 0; n < x.Length; n++)
        {
            r = ((r * 1103515245) + 12345) & 0x7fffffff;
            double t = (double)n / rate, e = Math.Max(0, Math.Sin(2 * Math.PI * 1.3 * t)) * (.01 + (.02 * t)), f = 2 * Math.PI * ((140 * t) + (4 * Math.Sin(3 * t)));
            double v = (e * (Math.Sin(f) + (.7 * Math.Sin((4 * f) + 1)) + (.5 * Math.Sin(9 * f)) + (.2 * Math.Sin((17 * f) + 2))))
                + ((.012 + (.008 * Math.Sin(2 * t))) * (((r >> 12) / 262144.0) - 1));
            x[n] = Math.Max(-32768, Math.Min(32767, Math.Floor((v * 32768) + .5))) / 32768;
        }

        return x;
    }

    internal static WebRTCVad<double> Create(params (string Option, object Value)[] changes)
    {
        var options = BandSplitRNNReference.Changed(new WebRTCVadOptions(), changes);
        return new WebRTCVad<double>(new NeuralNetworkArchitecture<double>(
            inputFeatures: options.SampleRate * options.FrameDurationMs / 1000, outputSize: 1), options);
    }

    private static string Bits(double[] probabilities) => string.Concat(probabilities.Select(p => p == 1 ? '1' : p == 0 ? '0' : '?'));

    [Theory]
    [InlineData(8000, 10, new[] { 817639307u, 817639307u, 2020954236u, 2885772712u })]
    [InlineData(8000, 20, new[] { 3723747746u, 3353096715u, 3851392285u, 3102593313u })]
    [InlineData(8000, 30, new[] { 3502785319u, 3129048224u, 3418927366u, 335150556u })]
    [InlineData(16000, 10, new[] { 2708069180u, 2708069180u, 1280579721u, 923731886u })]
    [InlineData(16000, 20, new[] { 3723747746u, 2288632989u, 2193269429u, 3665047653u })]
    [InlineData(16000, 30, new[] { 3502785319u, 1876264528u, 3071304419u, 3258334776u })]
    [InlineData(32000, 10, new[] { 1154684187u, 1154684187u, 3342044427u, 1564209164u })]
    [InlineData(32000, 20, new[] { 2571821659u, 2571821659u, 4218293049u, 275566052u })]
    [InlineData(32000, 30, new[] { 7501770u, 1139040515u, 2311535580u, 2110755473u })]
    [InlineData(48000, 10, new[] { 3441779071u, 3441779071u, 3148640734u, 1564209164u })]
    [InlineData(48000, 20, new[] { 1340749744u, 3723747746u, 1882936648u, 793869865u })]
    [InlineData(48000, 30, new[] { 2834619334u, 2711689627u, 1247271801u, 4016071167u })]
    public void Decisions_AreThoseOfTheOriginalCode(int rate, int milliseconds, uint[] hashes)
    {
        var audio = new Tensor<double>(Signal(rate), new[] { rate * 5 });
        for (int mode = 0; mode < 4; mode++)
        {
            using var model = Create(("SampleRate", rate), ("FrameDurationMs", milliseconds), ("AggressivenessMode", mode));
            string bits = Bits(model.GetFrameProbabilities(audio));
            if (rate == 16000 && milliseconds == 30 && mode == 1)
                Assert.Equal("1111111111111000000000000001111111111111111000000000111111111111111110000000011111111111111111100000000111111111111111111111111111111111111111111111111100111111111111", bits);
            Assert.Equal(hashes[mode], bits.Aggregate(2166136261u, (h, c) => unchecked((h ^ c) * 16777619u)));
        }
    }

    [Fact]
    public void Features_AreThoseOfTheOriginalUnitTest()
    {
        short[] expected = { 1213, 759, 587, 462, 434, 272, 1479, 1385, 1291, 1200, 1103, 1099, 1732, 1692, 1681, 1629, 1436, 1436 };
        short[] powers = { 48, 11, 11 };
        var detector = new WebRtcVadCore(0);
        for (int i = 0; i < 3; i++)
        {
            var frame = Enumerable.Range(0, 80 * (i + 1)).Select(n => unchecked((short)(n * n))).ToArray();
            Assert.Equal(expected.Skip(6 * i).Take(6), detector.Features(frame, 8000, out short power));
            Assert.Equal(powers[i], power);
        }

        Assert.Equal(new short[] { 368, 368, 272, 176, 176, 176 }, new WebRtcVadCore(0).Features(new short[80], 8000, out short silent));
        Assert.Equal(0, silent);
        Assert.Throws<ArgumentException>(() => detector.Features(new short[100], 8000, out _));
    }

    [Fact]
    public void TrainableRatio_MatchesTheFormulaAndItsGradients()
    {
        double[] bands = { 1213, 759, 587, 462, 434, 272, 1479, 1385, 1291, 1200, 1103, 1099, 1732, 1692, 1681, 1629, 1436, 1436 };
        double[] logits = { -39.51045105394274, 103.70391166984754, 277.094763606607 };
        double[] norms = { 2.0182834005747456, 0.6572506492525243, 24.884562253790957, 4.095917064293522 };
        var layer = new WebRtcVadMixtureLayer<double>(1, 10);
        using var tape = new GradientTape<double>();
        var output = layer.Forward(new Tensor<double>(bands.Select(b => b / 16).ToArray(), new[] { 3, 6 }));
        for (int i = 0; i < 3; i++) Assert.InRange(output[i, 0] - logits[i], -1e-9, 1e-9);
        var loss = new BinaryCrossEntropyWithLogitsLoss<double>().ComputeTapeLoss(output, new Tensor<double>(new double[] { 0, 1, 0 }, new[] { 3, 1 }));
        var sources = layer.GetTrainableParameters().ToArray();
        var gradients = tape.ComputeGradients(loss, sources: sources);
        for (int i = 0; i < 4; i++) Assert.InRange(Math.Sqrt(gradients[sources[i]].ToArray().Sum(g => g * g)) / norms[i], 1 - 1e-8, 1 + 1e-8);
    }

    [Fact]
    public void Predict_ScoresSpeechAboveNoise()
    {
        using var model = Create();
        var x = Signal(16000);
        double Score(int start) => model.Predict(new Tensor<double>(x.Skip(start).Take(480).ToArray(), new[] { 480 }))[0];
        // A burst's middle and the pause after it.
        Assert.True(Score((int)(4.0 * 16000)) > 0);
        Assert.True(Score((int)(4.3 * 16000)) < Score((int)(4.0 * 16000)));
        Assert.True(model.Predict(new Tensor<double>(new[] { 480 }))[0] < 0);
        Assert.Throws<ArgumentException>(() => model.Predict(new Tensor<double>(new[] { 100 })));
    }

    [Fact]
    public void Training_FitsTheGaussiansTheDetectorStartsFrom()
    {
        using var model = Create(("LearningRate", 0.05), ("AggressivenessMode", 2));
        // A faint low hum counts as background at first, in every band and overall; teach the model that it is speech.
        var hum = new Tensor<double>(new[] { 4, 480 });
        for (int b = 0; b < 4; b++)
            for (int n = 0; n < 480; n++) hum[b, n] = (0.002 * Math.Sin((0.1 * n) + b)) + (0.002 * Math.Sin((0.2 * n) + b));
        var first = new Tensor<double>(hum.ToArray().Take(480).ToArray(), new[] { 480 });
        Assert.True(model.Predict(first)[0] < 0);
        Assert.False(model.DetectSpeech(first));
        for (int i = 0; i < 1500; i++) model.Train(hum, new Tensor<double>(new double[] { 1, 1, 1, 1 }, new[] { 4, 1 }));
        // The detector rounds the ratios to whole powers of two, so it needs a clear answer.
        for (int i = 0; i < 40 && model.Predict(first)[0] < 5; i++)
            for (int k = 0; k < 100; k++) model.Train(hum, new Tensor<double>(new double[] { 1, 1, 1, 1 }, new[] { 4, 1 }));
        Assert.True(model.Predict(first)[0] > 0, model.Predict(first)[0].ToString());
        ((AiDotNet.Interfaces.IVoiceActivityDetector<double>)model).ResetState();
        Assert.True(model.DetectSpeech(first));
        using var copy = Assert.IsType<WebRTCVad<double>>(model.DeepCopy());
        Assert.Equal(model.Predict(first).ToArray(), copy.Predict(first).ToArray());
    }

    [Fact]
    public void AStream_CarriesOnAfterAWholeRecording_UntilItIsReset()
    {
        using var model = Create(("AggressivenessMode", 2));
        var samples = Signal(16000);
        Tensor<double> Chunk(int i) => new(samples.Skip(i * 480).Take(480).ToArray(), new[] { 480 });
        int chunks = samples.Length / 480;
        string expected = Bits(model.GetFrameProbabilities(new Tensor<double>(samples, new[] { samples.Length })));
        var heard = new double[chunks];
        for (int i = 0; i < chunks; i++)
        {
            if (i % 40 == 20) model.DetectSpeechSegments(new Tensor<double>(samples, new[] { samples.Length }));
            if (i % 40 == 30) model.GetFrameProbabilities(new Tensor<double>(new[] { 960 }));
            // Two equal channels are the same frame.
            heard[i] = i % 3 == 0 ? model.ProcessChunk(new Tensor<double>(Chunk(i).ToArray().Concat(Chunk(i).ToArray()).ToArray(), new[] { 2, 480 })).Probability
                : model.ProcessChunk(Chunk(i)).Probability;
        }

        Assert.Equal(expected, Bits(heard));
        model.ResetState();
        Assert.Equal(expected.Substring(0, 60), Bits(Enumerable.Range(0, 60).Select(i => model.ProcessChunk(Chunk(i)).Probability).ToArray()));
    }

    [Fact]
    public void Segments_CoverTheDetectedFrames()
    {
        using var model = Create(("AggressivenessMode", 2));
        var audio = new Tensor<double>(Signal(16000), new[] { 80000 });
        string bits = Bits(model.GetFrameProbabilities(audio));
        var segments = model.DetectSpeechSegments(audio);
        Assert.NotEmpty(segments);
        foreach (var (start, end) in segments)
        {
            Assert.Equal('1', bits[start / 480]);
            Assert.True(end == audio.Length || bits[end / 480] == '0');
        }

        // Longer minimums leave fewer or shorter segments.
        model.MinSpeechDurationMs = 5000;
        Assert.Empty(model.DetectSpeechSegments(audio));
        model.MinSpeechDurationMs = 250;
        model.MinSilenceDurationMs = 5000;
        Assert.Single(model.DetectSpeechSegments(audio));
    }

    [Theory]
    [InlineData("SampleRate", 22050)]
    [InlineData("FrameDurationMs", 25)]
    [InlineData("AggressivenessMode", 4)]
    public void Options_OutsideWebRtcsAreRefused(string option, int value)
        => Assert.Throws<ArgumentOutOfRangeException>(() => Create((option, value)));
}
