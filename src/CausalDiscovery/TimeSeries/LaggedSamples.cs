namespace AiDotNet.CausalDiscovery.TimeSeries;

/// <summary>
/// The aligned samples of lagged variables that every independence test of one time-series causal discovery run
/// shares. A node (variable, lag) stands for X_variable(t - lag).
/// </summary>
/// <remarks>
/// <para>
/// The methods of Runge et al. (arXiv:1702.07007) and Runge (arXiv:2003.03685) test conditional independence
/// between lagged variables of a stationary process, where each time t gives one sample of all of them. A time t
/// is a sample here when the whole window t - History, ..., t
/// <list type="bullet">
/// <item>lies inside one recording, so no sample joins values of two recordings, and</item>
/// <item>has a value for every variable: a missing value (NaN) removes each window that contains it.</item>
/// </list>
/// Removing whole windows, rather than only the samples a particular test would need, keeps the sample set the
/// same for all tests, so their statistics are comparable and their correlations fit together in one positive
/// semidefinite matrix. The estimates stay consistent when values are missing independently of the process.
/// </para>
/// </remarks>
internal sealed class LaggedSamples
{
    private readonly double[] _values;
    private readonly int[] _times;

    /// <summary>Finds the usable samples of a table.</summary>
    /// <param name="values">The table row by row; one row per time, one column per variable, NaN where missing.</param>
    /// <param name="rows">The number of rows.</param>
    /// <param name="variables">The number of variables.</param>
    /// <param name="history">The largest lag any test may use.</param>
    /// <param name="seriesLengths">
    /// The number of rows of each recording, in table order; null when the table is one recording.
    /// </param>
    /// <exception cref="ArgumentException">
    /// When the sizes don't fit together, a value is infinite, or no window is complete.
    /// </exception>
    public LaggedSamples(double[] values, int rows, int variables, int history, int[]? seriesLengths)
    {
        Guard.NotNull(values);
        if (rows < 0) throw new ArgumentOutOfRangeException(nameof(rows), "The number of rows must not be negative.");
        if (variables < 1) throw new ArgumentOutOfRangeException(nameof(variables), "At least one variable is needed.");
        if (history < 0) throw new ArgumentOutOfRangeException(nameof(history), "The history must not be negative.");
        if (values.Length != (long)rows * variables)
        {
            throw new ArgumentException(
                $"Expected {rows} x {variables} values, got {values.Length}.", nameof(values));
        }

        int[] lengths = seriesLengths ?? new[] { rows };
        if (seriesLengths is not null) CheckLengths(seriesLengths, rows, history);

        var times = new List<int>(rows);
        int start = 0;
        foreach (int length in lengths)
        {
            int completeRows = 0;
            for (int t = start; t < start + length; t++)
            {
                completeRows = IsComplete(values, t, variables) ? completeRows + 1 : 0;
                if (completeRows > history) times.Add(t);
            }

            start += length;
        }

        if (times.Count == 0)
        {
            throw new ArgumentException(
                $"No usable sample: a lag of up to {history} needs at least {(long)history + 1} consecutive rows " +
                $"without missing values inside one recording, and the data ({rows} rows, {lengths.Length} " +
                "recording(s)) have none.", nameof(values));
        }

        _values = values;
        _times = times.ToArray();
        Variables = variables;
        History = history;
    }

    /// <summary>The number of samples, i.e. of time points t.</summary>
    public int Count => _times.Length;

    /// <summary>The number of variables.</summary>
    public int Variables { get; }

    /// <summary>The largest lag.</summary>
    public int History { get; }

    /// <summary>The rows t of the table that are samples, in increasing order.</summary>
    public IReadOnlyList<int> Times => _times;

    /// <summary>Copies the samples of X_variable(t - lag), in the order of <see cref="Times"/>.</summary>
    public double[] Column(int variable, int lag)
    {
        if (variable < 0 || variable >= Variables)
            throw new ArgumentOutOfRangeException(nameof(variable), $"The variable must be in [0, {Variables - 1}].");
        if (lag < 0 || lag > History)
            throw new ArgumentOutOfRangeException(nameof(lag), $"The lag must be in [0, {History}].");

        var column = new double[_times.Length];
        for (int s = 0; s < column.Length; s++)
            column[s] = _values[(_times[s] - lag) * Variables + variable];
        return column;
    }

    private static void CheckLengths(int[] seriesLengths, int rows, int history)
    {
        long total = 0;
        foreach (int length in seriesLengths)
        {
            if (length <= history)
            {
                throw new ArgumentException(
                    $"Every entry of SeriesLengths must be larger than the largest lag used ({history}), got {length}.",
                    nameof(seriesLengths));
            }

            total += length;
        }

        if (total != rows)
        {
            throw new ArgumentException(
                $"SeriesLengths must add up to the number of rows ({rows}), but add up to {total}.",
                nameof(seriesLengths));
        }
    }

    private static bool IsComplete(double[] values, int row, int variables)
    {
        bool complete = true;
        for (int i = row * variables; i < (row + 1) * variables; i++)
        {
            if (double.IsInfinity(values[i]))
            {
                throw new ArgumentException(
                    $"Row {row}, variable {i - row * variables} is infinite; mark missing values with NaN.",
                    nameof(values));
            }

            if (double.IsNaN(values[i])) complete = false;
        }

        return complete;
    }
}
