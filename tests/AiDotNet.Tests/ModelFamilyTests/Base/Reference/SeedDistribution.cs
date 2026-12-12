using Xunit;

namespace AiDotNet.Tests.ModelFamilyTests.Base.Reference;

/// <summary>
/// The reference check for randomized models (issue #2809), shared by every model family.
/// <para>
/// The statistic: a fixture stores, for a randomized reference (random starts, random sampling), one value per
/// reference seed 1..50: how far that run is from a fixed anchor (mismatched rows against the reference's seed-0
/// output for clustering, or an error against the ground truth for continuous outputs). The AiDotNet model is run
/// with seeds 0..9 and measured against the same anchor. The median of its ten values must lie within the 5th..95th
/// percentile (linear interpolation, numpy's default) of the 50 reference values.
/// </para>
/// <para>
/// Why: the anchor seed is left out of the reference sample, because comparing it with itself adds a 0 that biases
/// the interval low. Fifty seeds sample the reference's own seed-to-seed variability. The 5th..95th percentile is
/// stable where the min..max of a small sample is not. The AiDotNet median means one unlucky seed cannot fail the
/// check, and one lucky seed cannot pass it.
/// </para>
/// </summary>
public static class SeedDistribution
{
    /// <summary>The seeds the AiDotNet model is run with: 0..AiDotNetSeedCount-1.</summary>
    public const int AiDotNetSeedCount = 10;

    /// <summary>The reference seed whose output is the anchor (when a family anchors on the reference's output).</summary>
    public const int AnchorSeed = 0;

    /// <summary>The reference seeds each fixture stores one value for: 1..ReferenceSeedCount.</summary>
    public const int ReferenceSeedCount = 50;

    /// <summary>The lower percentile of the reference interval.</summary>
    public const double LowerPercentile = 5;

    /// <summary>The upper percentile of the reference interval.</summary>
    public const double UpperPercentile = 95;

    /// <summary>Runs <paramref name="measure"/> for seeds 0..count-1 and returns the values in seed order.</summary>
    public static double[] Measure(Func<int, double> measure, int count = AiDotNetSeedCount)
        => Enumerable.Range(0, count).Select(measure).ToArray();

    /// <summary>The median (the mean of the two middle values for an even count).</summary>
    public static double Median(IReadOnlyList<double> values) => Percentile(values, 50);

    /// <summary>
    /// The <paramref name="percent"/>th percentile with linear interpolation between closest ranks (numpy's
    /// default): position (n - 1) * percent / 100 in the sorted values.
    /// </summary>
    public static double Percentile(IReadOnlyList<double> values, double percent)
    {
        if (values.Count == 0) throw new ArgumentException("No values.", nameof(values));
        if (percent < 0 || percent > 100) throw new ArgumentOutOfRangeException(nameof(percent));
        var sorted = values.OrderBy(v => v).ToArray();
        double position = (sorted.Length - 1) * percent / 100.0;
        int below = (int)Math.Floor(position);
        int above = Math.Min(below + 1, sorted.Length - 1);
        return sorted[below] + (sorted[above] - sorted[below]) * (position - below);
    }

    /// <summary>
    /// Asserts that the median of <paramref name="aiDotNetPerSeed"/> (seeds 0..9) lies within the
    /// <see cref="LowerPercentile"/>th..<see cref="UpperPercentile"/>th percentile of
    /// <paramref name="referencePerSeed"/> (reference seeds 1..50, anchor excluded). The failure message lists both
    /// sets of values and <paramref name="details"/>.
    /// </summary>
    /// <param name="subject">What is compared (case name and measure), for the message.</param>
    /// <param name="aiDotNetPerSeed">The AiDotNet model's value for each seed.</param>
    /// <param name="referencePerSeed">The reference's value for each reference seed, from the fixture.</param>
    /// <param name="details">Anything else worth printing on failure, such as one run's raw output.</param>
    public static void AssertMedianWithinReferenceInterval(
        string subject, IReadOnlyList<double> aiDotNetPerSeed, IReadOnlyList<double> referencePerSeed, string? details = null)
    {
        if (referencePerSeed.Count == 0) throw new ArgumentException("No reference values.", nameof(referencePerSeed));
        double median = Median(aiDotNetPerSeed);
        double low = Percentile(referencePerSeed, LowerPercentile), high = Percentile(referencePerSeed, UpperPercentile);
        Assert.True(median >= low && median <= high,
            $"{subject}: the AiDotNet median over seeds is {median:G6}, outside the reference's " +
            $"{LowerPercentile:G}th..{UpperPercentile:G}th percentile {low:G6}..{high:G6}. AiDotNet per seed: " +
            $"{string.Join(", ", aiDotNetPerSeed.Select(v => v.ToString("G6")))}; reference per seed: " +
            $"{string.Join(", ", referencePerSeed.Select(v => v.ToString("G6")))}." +
            (details is null ? string.Empty : " " + details));
    }
}
