using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tests.TextToSpeech;
using Xunit;

namespace AiDotNet.Tests.Audio;

public class AudioPalmAsrInputContractTests
{
    [Fact]
    public void PublicPredictionAcceptsWaveformsAndMatchesTranscription()
    {
        using var model = AudioPaLMFixture.Asr<double>();
        var recording = AudioPaLMFixture.Tones<double>(0.25);
        Assert.Equal(LayerInputDomainKind.Continuous, model.GetInputDomain(recording.Shape.ToArray()).Kind);
        var ids = model.Predict(recording).Select(value => (int)value).ToArray();
        var transcript = model.Transcribe(recording, includeTimestamps: false);
        Assert.Equal(model.Core.DecodeText(ids), transcript.Text);
        Assert.Equal(0.25, transcript.DurationSeconds);
        Assert.False(double.IsNaN(transcript.Confidence) || double.IsInfinity(transcript.Confidence));
    }

    [Fact]
    public void BroadTokenizer_GivesTheGeneratedProbesDifferentAudioTokens()
    {
        // The two-tone recordings the generated different-inputs tests compare (CreateDistinctProbe at levels 0.1 and 0.9).
        // Steady levels promise nothing here: the tokens are nearest centroids, and 0.1 and 0.9 can share theirs.
        using var model = AudioPaLMFixture.AsrOverBroadAudio<double>();
        var low = AudioPaLMFixture.Tones<double>(0.5, 200.0, 500.0);
        var high = AudioPaLMFixture.Tones<double>(0.5, 360.0, 740.0);

        Assert.NotEqual(model.Core.AudioTokensOf(low), model.Core.AudioTokensOf(high));
    }
}
