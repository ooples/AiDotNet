using Xunit;

namespace AiDotNet.Tests.ModelFamilyTests.Base.Reference;

/// <summary>
/// The reference check for randomized models (issue #2809), shared by every model family. The fixture stores the
/// reference's statistic for reference seeds 1..50, each measured against a fixed anchor (the ground truth, or the
/// reference's own seed-0 output, which is therefore left out of the sample). The AiDotNet model runs seeds 0..9 and
/// is measured the same way against the same anchor; the median of its values must lie within the 5th..95th
/// percentile of the reference's (linear interpolation, numpy's default). One unlucky or lucky seed cannot decide it.
/// </summary>
public static class SeedDistribution
{
    /// <summary>The seeds the AiDotNet model runs with: 0..SeedCount-1.</summary>
    public const int SeedCount = 10;

    /// <summary>The lower and upper percentiles of the reference sample the AiDotNet median must fall between.</summary>
    public const double LowerPercentile = 5.0, UpperPercentile = 95.0;

    /// <summary>Runs <paramref name="measure"/> for seeds 0..count-1 and returns the values in seed order.</summary>
    public static double[] Measure(Func<int, double> measure, int count = SeedCount)
        => Enumerable.Range(0, count).Select(measure).ToArray();

    /// <summary>The median (the mean of the two middle values for an even count).</summary>
    public static double Median(IReadOnlyList<double> values) => Percentile(values, 50.0);

    /// <summary>
    /// The <paramref name="percent"/>th percentile by linear interpolation between closest ranks (numpy's default):
    /// position (n - 1) * percent / 100 in the sorted values.
    /// </summary>
    public static double Percentile(IReadOnlyList<double> values, double percent)
    {
        if (values.Count == 0) throw new ArgumentException("No values.", nameof(values));
        var sorted = values.OrderBy(v => v).ToArray();
        double position = (sorted.Length - 1) * percent / 100.0;
        int lower = (int)Math.Floor(position);
        int upper = Math.Min(lower + 1, sorted.Length - 1);
        return sorted[lower] + (position - lower) * (sorted[upper] - sorted[lower]);
    }

    /// <summary>
    /// Asserts that the median of <paramref name="aiDotNetPerSeed"/> lies within the 5th..95th percentile of
    /// <paramref name="referencePerSeed"/>; the message lists both sets of values and <paramref name="details"/>.
    /// </summary>
    /// <param name="subject">What is compared (case name and measure), for the message.</param>
    /// <param name="aiDotNetPerSeed">The AiDotNet model's value for each of its seeds.</param>
    /// <param name="referencePerSeed">The reference's value for each of its seeds, from the fixture.</param>
    /// <param name="details">Anything else worth printing on failure, such as one run's raw output.</param>
    public static void AssertMedianWithinReferenceRange(
        string subject, IReadOnlyList<double> aiDotNetPerSeed, IReadOnlyList<double> referencePerSeed, string? details = null)
    {
        if (referencePerSeed.Count == 0) throw new ArgumentException("No reference values.", nameof(referencePerSeed));
        double median = Median(aiDotNetPerSeed);
        double low = Percentile(referencePerSeed, LowerPercentile), high = Percentile(referencePerSeed, UpperPercentile);
        Assert.True(median >= low && median <= high,
            $"{subject}: the AiDotNet median over seeds is {median:G6}, outside the reference's " +
            $"{LowerPercentile:G}th..{UpperPercentile:G}th percentile {low:G6}..{high:G6}. " +
            $"AiDotNet per seed: {string.Join(", ", aiDotNetPerSeed.Select(v => v.ToString("G6")))}; " +
            $"reference per seed: {string.Join(", ", referencePerSeed.Select(v => v.ToString("G6")))}." +
            (details is null ? string.Empty : " " + details));
    }
}
