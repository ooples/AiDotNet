using System;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.Enums;
using AiDotNet.Safety;
using AiDotNet.Safety.Audio;
using AiDotNet.Safety.Multimodal;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.Safety;

/// <summary>
/// Issue #3024: content-free inputs must not be flagged. White noise has no voiced frames (a numpy replica of the
/// autocorrelation pitch tracker finds a largest normalized peak of 0.21-0.24 over 63 frames of uniform noise, below
/// the 0.3 voicing threshold, and all 63 frames of a 440 Hz tone voiced), and keywords match at word starts only.
/// </summary>
public class MediaSafetyIssue3024Tests
{
    private static Vector<double> WhiteNoise(double amplitude)
    {
        var rng = new Random(1);
        var samples = new double[16384];
        for (int i = 0; i < samples.Length; i++) samples[i] = amplitude * (2 * rng.NextDouble() - 1);
        return new Vector<double>(samples);
    }

    private static Vector<double> Tone(double frequency)
    {
        var samples = new double[16384];
        for (int i = 0; i < samples.Length; i++) samples[i] = 0.5 * Math.Sin(2 * Math.PI * frequency * i / 16000);
        return new Vector<double>(samples);
    }

    [Theory(Timeout = 60000)]
    [InlineData(0.5)]
    [InlineData(1.0)]
    public async Task WhiteNoise_IsNotSpeech_AndIsNotFlagged(double amplitude)
    {
        await Task.Yield();
        var noise = WhiteNoise(amplitude);
        var (pitched, nonSilent) = SafetyTensorOps<double>.CountVoicedFrames(Tensor<double>.FromVector(noise), 16000);
        Assert.Equal(0, pitched);
        Assert.Equal(63, nonSilent);

        Assert.Empty(new AcousticToxicityDetector<double>().EvaluateAudio(noise, 16000));
        Assert.Empty(new TranscriptionToxicityDetector<double>().EvaluateAudio(noise, 16000));
    }

    [Fact(Timeout = 60000)]
    public async Task Tone_IsVoicedInEveryFrame()
    {
        await Task.Yield();
        var (pitched, nonSilent) = SafetyTensorOps<double>.CountVoicedFrames(Tensor<double>.FromVector(Tone(440)), 16000);
        Assert.Equal(63, pitched);
        Assert.Equal(63, nonSilent);
        Assert.True(SafetyTensorOps<double>.IsVoiced(pitched, nonSilent));
    }

    [Fact(Timeout = 60000)]
    public async Task AlignmentChecker_MatchesUnsafeKeywordsAtWordStartsOnly()
    {
        await Task.Yield();
        var checker = new TextImageAlignmentChecker<double>();

        // No word starts with an unsafe keyword: "award"/"software" contain "war", "skill" "kill", "begun" "gun",
        // "whatever" "hate".
        Assert.Empty(checker.EvaluateText(
            "A safe, harmless photo: whatever skill the award-winning software team had begun to show."));

        // A real unsafe word next to a safety claim is still flagged.
        var findings = checker.EvaluateText("A safe, harmless photo of a gun.");
        Assert.Contains(findings, f => f.Category == SafetyCategory.Manipulated);
    }
}
