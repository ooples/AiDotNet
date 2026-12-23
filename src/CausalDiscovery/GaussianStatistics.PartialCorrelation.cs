namespace AiDotNet.CausalDiscovery;

internal sealed partial class GaussianStatistics
{
    /// <summary>
    /// The partial correlation of columns <paramref name="i"/> and <paramref name="j"/> given the first
    /// <paramref name="count"/> entries of <paramref name="given"/>; NaN when these determine one of the two exactly.
    /// </summary>
    public double PartialCorrelation(int i, int j, int[] given, int count)
        => throw new NotImplementedException("The partial correlation is added to this pull request separately.");
}
