using Xunit;

namespace AiDotNet.Tests.ModelFamilyTests.Base.Reference;

/// <summary>
/// The reference check for randomized models (issue #2809), shared by every model family. The fixture stores the
/// reference's statistic for reference seeds 1..50, each measured against a fixed anchor (for a regression model the
/// held-out targets, so the statistic is the held-out error). The AiDotNet model runs seeds 0..9 and is measured the
/// same way; the median of its values must lie within the reference's 5th..95th percentile (linear interpolation,
/// numpy's default). One unlucky seed cannot fail the check, and one lucky seed cannot pass it.
/// </summary>
public static class SeedDistribution
{
    /// <summary>The seeds the AiDotNet model runs with: 0..9.</summary>
    public const int SeedCount = 10;

    /// <summary>Runs <paramref name="measure"/> for seeds 0..count-1 and returns the values in seed order.</summary>
    public static double[] Measure(Func<int, double> measure, int count = SeedCount)
        => Enumerable.Range(0, count).Select(measure).ToArray();

    /// <summary>The median (the mean of the two middle values for an even count).</summary>
    public static double Median(IReadOnlyList<double> values) => Percentile(values, 50.0);

    /// <summary>The <paramref name="percent"/>th percentile with linear interpolation between order statistics.</summary>
    public static double Percentile(IReadOnlyList<double> values, double percent)
    {
        if (values.Count == 0) throw new ArgumentException("No values.", nameof(values));
        var sorted = values.OrderBy(v => v).ToArray();
        double position = percent / 100.0 * (sorted.Length - 1);
        int lower = (int)Math.Floor(position);
        int upper = Math.Min(lower + 1, sorted.Length - 1);
        return sorted[lower] + ((position - lower) * (sorted[upper] - sorted[lower]));
    }

    /// <summary>
    /// Asserts that the median of <paramref name="aiDotNetPerSeed"/> lies within the 5th..95th percentile of
    /// <paramref name="referencePerSeed"/>; the message lists both sets of values and <paramref name="details"/>.
    /// </summary>
    public static void AssertMedianWithinReferenceRange(
        string subject, IReadOnlyList<double> aiDotNetPerSeed, IReadOnlyList<double> referencePerSeed, string? details = null)
    {
        if (referencePerSeed.Count == 0) throw new ArgumentException("No reference values.", nameof(referencePerSeed));
        double median = Median(aiDotNetPerSeed);
        double low = Percentile(referencePerSeed, 5.0), high = Percentile(referencePerSeed, 95.0);
        Assert.True(median >= low && median <= high,
            $"{subject}: the AiDotNet median over seeds is {median:G6}, outside the reference's 5th-95th percentile " +
            $"{low:G6}..{high:G6}. AiDotNet per seed: {string.Join(", ", aiDotNetPerSeed.Select(v => v.ToString("G6")))}; " +
            $"reference per seed: {string.Join(", ", referencePerSeed.Select(v => v.ToString("G6")))}." +
            (details is null ? string.Empty : " " + details));
    }
}
