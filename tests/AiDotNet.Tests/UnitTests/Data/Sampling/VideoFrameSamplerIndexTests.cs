using AiDotNet.Data.Video.Sampling;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Data.Sampling;

/// <summary>
/// Regression tests for issue #2939 item 1: the video frame samplers use exact integer arithmetic, so the last
/// frame is reachable (torch.linspace(0, T-1, n).long()) and segment boundaries do not overlap.
/// </summary>
public class VideoFrameSamplerIndexTests
{
    [Fact(Timeout = 60000)]
    public async Task DenseSampler_MatchesLinspaceAndReachesLastFrame()
    {
        await Task.Yield();
        Assert.Equal(new[] { 0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 15 }, new DenseSampler().SampleFrameIndices(16, 12));

        var sampler = new DenseSampler();
        for (int t = 2; t <= 300; t++)
        {
            for (int n = 2; n <= 64; n++)
            {
                var idx = sampler.SampleFrameIndices(t, n);
                Assert.Equal(t - 1, idx[n - 1]);
                for (int i = 0; i < n; i++)
                {
                    Assert.Equal((int)((long)i * (t - 1) / (n - 1)), idx[i]);
                }
            }
        }
    }

    [Fact(Timeout = 60000)]
    public async Task SlowFastSampler_BothPathwaysReachLastFrame()
    {
        await Task.Yield();
        var sampler = new SlowFastSampler(alpha: 2);
        foreach (var (t, n) in new[] { (16, 12), (31, 12), (30, 26), (16, 7) })
        {
            var idx = sampler.SampleFrameIndices(t, n);
            Assert.Equal(t - 1, idx[n - 1]);           // slow pathway
            Assert.Equal(t - 1, idx[idx.Length - 1]);  // fast pathway
        }
    }

    [Fact(Timeout = 60000)]
    public async Task TemporalSegmentSampler_SegmentsDoNotOverlap()
    {
        await Task.Yield();
        var sampler = new TemporalSegmentSampler(seed: 5);
        const int t = 30, n = 22;
        for (int rep = 0; rep < 50; rep++)
        {
            var idx = sampler.SampleFrameIndices(t, n);
            for (int i = 0; i < n; i++)
            {
                int start = i * t / n;
                int end = (i + 1) * t / n;
                Assert.InRange(idx[i], start, Math.Max(start, end - 1));
            }
        }
    }
}
