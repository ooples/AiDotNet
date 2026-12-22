using AiDotNet.Helpers;

namespace AiDotNet.CausalDiscovery.ConstraintBased;

/// <summary>
/// The chi-square and the likelihood-ratio (G) test of independence in the contingency tables of categorical data, one
/// table for every combination of values of the given variables. Results equal those of causal-learn's
/// <c>chisq</c> and <c>gsq</c>.
/// </summary>
internal sealed class CountIndependence : IIndependenceTest
{
    private readonly int[][] _codes;
    private readonly int _samples;
    private readonly bool _likelihoodRatio;

    /// <param name="values">Row-major [samples x variables].</param>
    public CountIndependence(double[] values, int samples, int variables, bool likelihoodRatio)
    {
        _samples = samples;
        Variables = variables;
        _likelihoodRatio = likelihoodRatio;
        _codes = new int[variables][];
        for (int j = 0; j < variables; j++)
        {
            var codes = new Dictionary<double, int>();
            _codes[j] = new int[samples];
            for (int i = 0; i < samples; i++)
            {
                double value = values[(i * variables) + j];
                if (!codes.TryGetValue(value, out int code)) codes[value] = code = codes.Count;
                _codes[j][i] = code;
            }
        }
    }

    public int Variables { get; }

    /// <summary>
    /// A category that doesn't occur in a table takes no degree of freedom there. Without any degree of freedom there is
    /// no evidence against independence, and the p-value is 1.
    /// </summary>
    public double PValue(int i, int j, int[] given, int count)
    {
        // The table each sample belongs to, refined by one given variable at a time.
        var table = new int[_samples];
        int tables = 1;
        for (int g = 0; g < count; g++)
        {
            var codes = new Dictionary<(int, int), int>();
            var column = _codes[given[g]];
            for (int s = 0; s < _samples; s++)
            {
                var key = (table[s], column[s]);
                if (!codes.TryGetValue(key, out int code)) codes[key] = code = codes.Count;
                table[s] = code;
            }

            tables = codes.Count;
        }

        var cells = new Dictionary<(int Table, int X, int Y), int>();
        var rows = new Dictionary<(int, int), int>();
        var columns = new Dictionary<(int, int), int>();
        var totals = new double[tables];
        for (int s = 0; s < _samples; s++)
        {
            int t = table[s], x = _codes[i][s], y = _codes[j][s];
            cells[(t, x, y)] = cells.TryGetValue((t, x, y), out int cell) ? cell + 1 : 1;
            rows[(t, x)] = rows.TryGetValue((t, x), out int row) ? row + 1 : 1;
            columns[(t, y)] = columns.TryGetValue((t, y), out int col) ? col + 1 : 1;
            totals[t]++;
        }

        // Only cells with a count matter: sum (O - E)^2 / E = N (sum O^2 / (R C) - 1) for one table.
        double statistic = _likelihoodRatio ? 0 : -_samples;
        foreach (var entry in cells)
        {
            var (t, x, y) = entry.Key;
            double observed = entry.Value;
            double ratio = observed * totals[t] / ((double)rows[(t, x)] * columns[(t, y)]);
            statistic += _likelihoodRatio ? 2 * observed * Math.Log(ratio) : observed * ratio;
        }

        var rowCount = new int[tables];
        var columnCount = new int[tables];
        foreach (var (t, _) in rows.Keys) rowCount[t]++;
        foreach (var (t, _) in columns.Keys) columnCount[t]++;
        double degreesOfFreedom = 0;
        for (int t = 0; t < tables; t++) degreesOfFreedom += (rowCount[t] - 1.0) * (columnCount[t] - 1.0);
        return degreesOfFreedom == 0
            ? 1
            : StatisticalSpecialFunctions.RegularizedGammaQ(degreesOfFreedom / 2, Math.Max(0, statistic) / 2);
    }
}
