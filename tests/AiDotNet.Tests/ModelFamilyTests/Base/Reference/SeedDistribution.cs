using Xunit;

namespace AiDotNet.Tests.ModelFamilyTests.Base.Reference;

/// <summary>
/// The reference check for randomized models (issue #2809), shared by every model family. A randomized reference
/// (random starts, random sampling) is run with seeds 0..9 and the fixture stores one value per seed: how far that
/// run is from the reference answer the tests compare against (mismatched rows for clustering, an error for
/// continuous outputs). The AiDotNet model is run with the same ten seeds and measured the same way; the median of
/// its ten values must lie within the reference's own range, min..max of the stored values. One unlucky seed cannot
/// fail the check, and one lucky seed cannot pass it.
/// </summary>
public static class SeedDistribution
{
    /// <summary>The seeds both the reference generator and the AiDotNet model run with.</summary>
    public const int SeedCount = 10;

    /// <summary>Runs <paramref name="measure"/> for seeds 0..count-1 and returns the values in seed order.</summary>
    public static double[] Measure(Func<int, double> measure, int count = SeedCount)
        => Enumerable.Range(0, count).Select(measure).ToArray();

    /// <summary>The median (the mean of the two middle values for an even count).</summary>
    public static double Median(IReadOnlyList<double> values)
    {
        if (values.Count == 0) throw new ArgumentException("No values.", nameof(values));
        var sorted = values.OrderBy(v => v).ToArray();
        int middle = sorted.Length / 2;
        return sorted.Length % 2 == 1 ? sorted[middle] : (sorted[middle - 1] + sorted[middle]) / 2.0;
    }

    /// <summary>
    /// Asserts that the median of <paramref name="aiDotNetPerSeed"/> lies within min..max of
    /// <paramref name="referencePerSeed"/>; the message lists both sets of values and <paramref name="details"/>.
    /// </summary>
    /// <param name="subject">What is compared (case name and measure), for the message.</param>
    /// <param name="aiDotNetPerSeed">The AiDotNet model's value for each seed.</param>
    /// <param name="referencePerSeed">The reference's value for each seed, from the fixture.</param>
    /// <param name="details">Anything else worth printing on failure, such as one run's raw output.</param>
    public static void AssertMedianWithinReferenceRange(
        string subject, IReadOnlyList<double> aiDotNetPerSeed, IReadOnlyList<double> referencePerSeed, string? details = null)
    {
        if (referencePerSeed.Count == 0) throw new ArgumentException("No reference values.", nameof(referencePerSeed));
        double median = Median(aiDotNetPerSeed);
        double low = referencePerSeed.Min(), high = referencePerSeed.Max();
        Assert.True(median >= low && median <= high,
            $"{subject}: the AiDotNet median over seeds is {median:G6}, outside the reference's own range " +
            $"{low:G6}..{high:G6}. AiDotNet per seed: {string.Join(", ", aiDotNetPerSeed.Select(v => v.ToString("G6")))}; " +
            $"reference per seed: {string.Join(", ", referencePerSeed.Select(v => v.ToString("G6")))}." +
            (details is null ? string.Empty : " " + details));
    }
}
