using AiDotNet.Evaluation.Options;
using AiDotNet.Preprocessing.FeatureSelection.Helpers;

namespace AiDotNet.CausalDiscovery;

/// <summary>
/// Adjusted p-values for several tests made at once. A test is significant at a level when its adjusted p-value is at most that level.
/// </summary>
/// <remarks>
/// <para>
/// Bonferroni and Holm (1979) limit the chance of even one false finding. Benjamini and Hochberg (1995) and Benjamini and
/// Yekutieli (2001) limit the expected share of false findings among all findings; the latter holds under any dependence between
/// the tests.
/// </para>
/// <para>
/// <b>For Beginners:</b> with 100 tests at the 5% level, about five look like a finding by chance alone. The correction raises the
/// p-values to make up for that.
/// </para>
/// </remarks>
internal static class PValueCorrection
{
    /// <summary>
    /// The adjusted p-values, in the order of <paramref name="pValues"/>. A missing p-value (NaN) counts as a test with p-value 1,
    /// except with <see cref="MultipleTestingCorrectionMethod.None"/>, which returns the values unchanged.
    /// </summary>
    public static double[] Adjust(double[] pValues, MultipleTestingCorrectionMethod method)
    {
        Guard.NotNull(pValues);
        foreach (double p in pValues)
            if (p < 0 || p > 1) throw new ArgumentOutOfRangeException(nameof(pValues), p, "p-values must lie in [0, 1].");

        return method switch
        {
            MultipleTestingCorrectionMethod.None => (double[])pValues.Clone(),
            MultipleTestingCorrectionMethod.Bonferroni
                => StatisticalTestHelper.BonferroniCorrection(new Vector<double>(pValues)).ToArray(),
            MultipleTestingCorrectionMethod.BonferroniHolm => Holm(pValues),
            MultipleTestingCorrectionMethod.BenjaminiHochberg
                => StatisticalTestHelper.BenjaminiHochbergCorrection(new Vector<double>(pValues)).ToArray(),
            MultipleTestingCorrectionMethod.BenjaminiYekutieli => BenjaminiYekutieli(pValues),
            _ => throw new ArgumentOutOfRangeException(nameof(method), method, "Unknown correction method.")
        };
    }

    /// <summary>For the p-value of rank r of n: the largest min(1, (n - r' + 1) p_(r')) over the ranks r' up to r.</summary>
    private static double[] Holm(double[] pValues)
    {
        int n = pValues.Length;
        var sorted = Array.ConvertAll(pValues, p => double.IsNaN(p) ? 1 : p);
        var order = Enumerable.Range(0, n).ToArray();
        Array.Sort(sorted, order);

        var adjusted = new double[n];
        double largest = 0;
        for (int r = 0; r < n; r++)
        {
            largest = Math.Max(largest, Math.Min(1, (n - r) * sorted[r]));
            adjusted[order[r]] = largest;
        }

        return adjusted;
    }

    /// <summary>The Benjamini-Hochberg values times 1 + 1/2 + ... + 1/n, at most 1.</summary>
    private static double[] BenjaminiYekutieli(double[] pValues)
    {
        double factor = 0;
        for (int i = pValues.Length; i >= 1; i--) factor += 1.0 / i;
        var adjusted = StatisticalTestHelper.BenjaminiHochbergCorrection(new Vector<double>(pValues)).ToArray();
        return Array.ConvertAll(adjusted, p => Math.Min(1, factor * p));
    }
}
