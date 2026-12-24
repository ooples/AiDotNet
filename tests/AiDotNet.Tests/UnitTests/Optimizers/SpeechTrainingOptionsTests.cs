using System;
using AiDotNet.TextToSpeech.Classic;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Optimizers;

/// <summary>
/// Speech model options know whether a rate or decay was set, and turn a set rate into the peak of a Noam schedule.
/// </summary>
public class SpeechTrainingOptionsTests
{
    [Fact]
    public void SpeechOptions_KnowWhetherARateWasSet_AlsoInACopy()
    {
        var unset = new FastSpeechOptions(new FastSpeechOptions());
        Assert.Null(unset.SetLearningRate);
        Assert.Null(unset.SetWeightDecay);
        Assert.Null(unset.SetNoamSchedule(4000));
        Assert.Equal(1e-4, unset.LearningRate);
        Assert.Equal(0.01, unset.WeightDecay);

        // Also a value equal to the default counts as set.
        var set = new FastSpeechOptions(new FastSpeechOptions { LearningRate = 1e-4, WeightDecay = 0.01 });
        Assert.Equal(1e-4, set.SetLearningRate);
        Assert.Equal(0.01, set.SetWeightDecay);
    }

    [Fact]
    public void ARateSetUnderANoamSchedule_IsItsPeak()
    {
        const int Warmup = 40;
        var schedule = new FastSpeechOptions { LearningRate = 3e-3 }.SetNoamSchedule(Warmup)
            ?? throw new InvalidOperationException("No schedule was built.");
        double peak = 0.0;
        for (int step = 0; step < 3 * Warmup; step++) peak = Math.Max(peak, schedule.Step());
        Assert.Equal(3e-3, peak, 12);
    }
}
