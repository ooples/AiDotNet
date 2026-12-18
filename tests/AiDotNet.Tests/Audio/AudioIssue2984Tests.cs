using System;
using System.Threading.Tasks;
using AiDotNet.Audio.Speaker;
using AiDotNet.Audio.VoiceActivity;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.Audio;

/// <summary>
/// Regression tests for issue #2984: SileroVad setters, and speaker models after a Serialize/Deserialize round trip.
/// (The ConstantQTransform part of the issue is covered in <c>ConstantQTransformTests</c>.)
/// </summary>
public class AudioIssue2984Tests
{
    private const int FrameSize = 512;

    private static SileroVad<double> SmallVad()
        => new(new NeuralNetworkArchitecture<double>(inputFeatures: FrameSize, outputSize: 1),
            options: new SileroVadOptions { SampleRate = 16000, FrameSize = FrameSize, ConvFilters = 4, LstmHiddenDim = 4, NumLstmLayers = 1 });

    private static Tensor<double> Sine(int samples, double frequency, double sampleRate = 16000)
    {
        var x = new Tensor<double>(new[] { samples });
        for (int i = 0; i < samples; i++) x[i] = 0.5 * Math.Sin(2 * Math.PI * frequency * i / sampleRate);
        return x;
    }

    /// <summary>
    /// Silero applies threshold and both durations per call (get_speech_timestamps(threshold=...,
    /// min_speech_duration_ms=..., min_silence_duration_ms=...)); the IVoiceActivityDetector setters used to be empty.
    /// </summary>
    [Fact(Timeout = 120000)]
    public async Task SileroVad_SettersUpdateTheValuesDetectionUses()
    {
        await Task.Yield();
        IVoiceActivityDetector<double> vad = SmallVad();

        vad.Threshold = 0.95;
        vad.MinSpeechDurationMs = 1000;
        vad.MinSilenceDurationMs = 500;
        Assert.Equal((0.95, 1000, 500), (vad.Threshold, vad.MinSpeechDurationMs, vad.MinSilenceDurationMs));

        // The probability is a sigmoid output strictly inside (0, 1): threshold 0 accepts it, threshold 1 rejects it.
        var frame = Sine(FrameSize, 440.0);
        vad.Threshold = 0.0;
        Assert.True(vad.DetectSpeech(frame));
        vad.Threshold = 1.0;
        Assert.False(vad.DetectSpeech(frame));

        Assert.Throws<ArgumentOutOfRangeException>(() => vad.Threshold = 1.5);
        Assert.Throws<ArgumentOutOfRangeException>(() => vad.MinSpeechDurationMs = -1);
        Assert.Throws<ArgumentOutOfRangeException>(() => vad.MinSilenceDurationMs = -1);
    }

    private static void AssertSamePrediction(Tensor<double> expected, Tensor<double> actual)
    {
        Assert.Equal(expected.Shape.ToArray(), actual.Shape.ToArray());
        for (int i = 0; i < expected.Length; i++) Assert.Equal(expected[i], actual[i], 12);
    }

    private static double MaxAbsDifference(Tensor<double> a, Tensor<double> b)
    {
        double max = 0;
        for (int i = 0; i < a.Length; i++) max = Math.Max(max, Math.Abs(a[i] - b[i]));
        return max;
    }

    /// <summary>
    /// The x-vector network held the constructor's layers, so after Deserialize replaced the canonical layers
    /// Predict kept running the old ones (difference 0.177 on the issue's repro).
    /// </summary>
    [Fact(Timeout = 300000)]
    public async Task SpeakerEmbeddingExtractor_DeserializeRestoresThePrediction()
    {
        await Task.Yield();
        SpeakerEmbeddingExtractor<double> Make(int seed) => new(
            new NeuralNetworkArchitecture<double>(inputFeatures: 8, outputSize: 8),
            options: new SpeakerEmbeddingOptions { HiddenDim = 16, PoolingDim = 24, EmbeddingDimension = 8, Seed = seed });
        var x = Sine(16000, 500.0);
        var a = Make(1);
        var b = Make(2);
        var expected = a.Predict(x);
        Assert.True(MaxAbsDifference(expected, b.Predict(x)) > 1e-6, "Different seeds must start from different weights.");

        b.Deserialize(a.Serialize());

        AssertSamePrediction(expected, b.Predict(x));
    }

    /// <summary>SpeakerVerifier runs its extractor's x-vector network, so it inherited the bug (0.737).</summary>
    [Fact(Timeout = 300000)]
    public async Task SpeakerVerifier_DeserializeRestoresThePrediction()
    {
        await Task.Yield();
        SpeakerVerifier<double> Make(int seed) => new(
            new NeuralNetworkArchitecture<double>(inputFeatures: 8, outputSize: 8),
            options: new SpeakerVerifierOptions { EmbeddingDimension = 8, HiddenDim = 16, Seed = seed });
        var x = Sine(16000, 500.0);
        var a = Make(1);
        var b = Make(2);
        var expected = a.Predict(x);
        Assert.True(MaxAbsDifference(expected, b.Predict(x)) > 1e-6, "Different seeds must start from different weights.");

        b.Deserialize(a.Serialize());

        AssertSamePrediction(expected, b.Predict(x));
    }

    /// <summary>SpeakerDiarizer runs its extractor's x-vector network, so it inherited the bug (0.244).</summary>
    [Fact(Timeout = 300000)]
    public async Task SpeakerDiarizer_DeserializeRestoresThePrediction()
    {
        await Task.Yield();
        SpeakerDiarizer<double> Make(int seed) => new(
            new NeuralNetworkArchitecture<double>(inputFeatures: 16, outputSize: 16),
            new SpeakerDiarizerOptions { EmbeddingDimension = 16, Seed = seed });
        var x = Sine(16000, 500.0);
        var a = Make(1);
        var b = Make(2);
        var expected = a.Predict(x);
        Assert.True(MaxAbsDifference(expected, b.Predict(x)) > 1e-6, "Different seeds must start from different weights.");

        b.Deserialize(a.Serialize());

        AssertSamePrediction(expected, b.Predict(x));
    }
}
