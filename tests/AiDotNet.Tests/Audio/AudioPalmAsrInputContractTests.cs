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
    public void BroadTokenizer_GivesSteadyLevelsDifferentAudioTokens()
    {
        // What AsrOverBroadAudio promises the generated different-inputs tests, whose probes are steady levels.
        using var model = AudioPaLMFixture.AsrOverBroadAudio<double>();
        var quiet = new Tensor<double>(new[] { 4000 });
        var loud = new Tensor<double>(new[] { 4000 });
        for (int i = 0; i < quiet.Length; i++)
        {
            quiet[i] = 0.1;
            loud[i] = 0.9;
        }

        Assert.NotEqual(model.Core.AudioTokensOf(quiet), model.Core.AudioTokensOf(loud));
    }
}
