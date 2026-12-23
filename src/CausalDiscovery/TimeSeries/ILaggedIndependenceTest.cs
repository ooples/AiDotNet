namespace AiDotNet.CausalDiscovery.TimeSeries;

/// <summary>
/// A conditional independence test between lagged variables, where (variable, lag) stands for X_variable(t - lag).
/// </summary>
internal interface ILaggedIndependenceTest
{
    /// <summary>The number of variables.</summary>
    int Variables { get; }

    /// <summary>The largest lag a node may have.</summary>
    int History { get; }

    /// <summary>Tests whether <paramref name="x"/> and <paramref name="y"/> are independent given <paramref name="given"/>.</summary>
    /// <returns>The strength of the dependence and the p-value of independence.</returns>
    (double Statistic, double PValue) Test((int Variable, int Lag) x, (int Variable, int Lag) y,
        IReadOnlyList<(int Variable, int Lag)> given);
}
