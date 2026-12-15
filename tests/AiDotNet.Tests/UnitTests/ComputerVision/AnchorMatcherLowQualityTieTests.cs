using AiDotNet.Augmentation.Image;
using AiDotNet.ComputerVision.Detection.Anchors;
using Xunit;

namespace AiDotNet.Tests.UnitTests.ComputerVision;

/// <summary>
/// Regression test for issue #2940: low-quality matching marks EVERY anchor tied for a ground truth's highest
/// IoU as positive (torchvision Matcher.set_low_quality_matches_), not just the first.
/// </summary>
public class AnchorMatcherLowQualityTieTests
{
    [Fact(Timeout = 60000)]
    public async Task LowQualityMatching_KeepsAllTiedBestAnchors()
    {
        await Task.Yield();
        var anchors = new AnchorGenerator<double>(new double[] { 16 }, new double[] { 1.0 }, new double[] { 1.0 }, new[] { 8 })
            .GenerateAnchorsForLevel(6, 6, 8, 16);
        var gts = new List<BoundingBox<double>>
        {
            new(8, 8, 24, 24),
            new(30, 2, 41, 13),
            new(26, 26, 46, 40),
        };

        var m = new AnchorMatcher<double>(0.7, 0.3, allowLowQualityMatches: true).Match(anchors, gts);
        var positives = Enumerable.Range(0, anchors.Count).Where(i => m.Labels[i] == MatchLabel.Positive).ToArray();

        // torchvision Matcher(0.7, 0.3, allow_low_quality_matches=True)
        Assert.Equal(new[] { 4, 7, 8, 13, 14, 28 }, positives);

        // The four anchors tied at IoU 0.3913 with the first ground truth keep their own best match (GT 0).
        foreach (int i in new[] { 7, 8, 13, 14 })
        {
            Assert.Equal(0, m.MatchedGtIndices[i]);
        }
    }

    [Fact(Timeout = 60000)]
    public async Task LowQualityMatching_KeepsTheAnchorsOwnBestGroundTruth()
    {
        await Task.Yield();

        // The anchor is GT1's best (IoU 0.2) but its own best match is GT0 (IoU 0.6): as in torchvision, the
        // low-quality pass makes it positive while it keeps matched index 0 and IoU 0.6.
        var anchors = new List<BoundingBox<double>> { new(0, 0, 3, 2) };
        var gts = new List<BoundingBox<double>> { new(0, 0, 5, 2), new(2, 0, 5, 2) };

        var m = new AnchorMatcher<double>(0.9, 0.3, allowLowQualityMatches: true).Match(anchors, gts);

        Assert.Equal(MatchLabel.Positive, m.Labels[0]);
        Assert.Equal(0, m.MatchedGtIndices[0]);
        Assert.Equal(0.6, m.MatchedIoUs[0], 12);
    }
}
