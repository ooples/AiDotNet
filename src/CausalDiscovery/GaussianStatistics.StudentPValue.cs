namespace AiDotNet.CausalDiscovery;

internal sealed partial class GaussianStatistics
{
    /// <summary>
    /// The two-sided p-value of Student's t-test that a partial correlation from <paramref name="observations"/> samples, given
    /// <paramref name="count"/> variables, is zero; 1 when there are too few samples.
    /// </summary>
    public static double StudentPValue(double partialCorrelation, int observations, int count)
        => throw new NotImplementedException("The p-value of a partial correlation is added separately.");
}
