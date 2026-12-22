namespace AiDotNet.CausalDiscovery;

/// <summary>A conditional independence test on one data set.</summary>
internal interface IIndependenceTest
{
    /// <summary>Number of variables.</summary>
    int Variables { get; }

    /// <summary>
    /// The p-value of the hypothesis that <paramref name="i"/> and <paramref name="j"/> are independent given the first
    /// <paramref name="count"/> entries of <paramref name="given"/>.
    /// </summary>
    double PValue(int i, int j, int[] given, int count);
}
