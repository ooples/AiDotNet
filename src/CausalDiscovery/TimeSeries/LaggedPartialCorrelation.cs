namespace AiDotNet.CausalDiscovery.TimeSeries;

/// <summary>
/// The partial-correlation test for lagged variables: <see cref="PartialCorrelationTest"/> with one column per
/// (variable, lag), all taken from the same <see cref="LaggedSamples"/>.
/// </summary>
internal sealed class LaggedPartialCorrelation : ILaggedIndependenceTest
{
    private readonly PartialCorrelationTest _test;

    /// <summary>Computes the correlations of all lagged variables.</summary>
    public LaggedPartialCorrelation(LaggedSamples samples)
    {
        Guard.NotNull(samples);
        Variables = samples.Variables;
        History = samples.History;
        int lags = History + 1;
        _test = new PartialCorrelationTest(samples.Count, checked(Variables * lags),
            node => samples.Column(node / lags, node % lags));
    }

    /// <inheritdoc/>
    public int Variables { get; }

    /// <inheritdoc/>
    public int History { get; }

    /// <inheritdoc/>
    /// <exception cref="ArgumentException">When x, y and the conditions are not all different nodes.</exception>
    public (double Statistic, double PValue) Test((int Variable, int Lag) x, (int Variable, int Lag) y,
        IReadOnlyList<(int Variable, int Lag)> given)
    {
        Guard.NotNull(given);
        var conditions = new int[given.Count];
        for (int i = 0; i < conditions.Length; i++) conditions[i] = Node(given[i]);
        return _test.Test(Node(x), Node(y), conditions);
    }

    private int Node((int Variable, int Lag) node)
    {
        if (node.Variable < 0 || node.Variable >= Variables)
            throw new ArgumentOutOfRangeException(nameof(node), $"The variable must be in [0, {Variables - 1}], got {node.Variable}.");
        if (node.Lag < 0 || node.Lag > History)
            throw new ArgumentOutOfRangeException(nameof(node), $"The lag must be in [0, {History}], got {node.Lag}.");
        return node.Variable * (History + 1) + node.Lag;
    }
}
