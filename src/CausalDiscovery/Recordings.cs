using AiDotNet.Models.Options;

namespace AiDotNet.CausalDiscovery;

/// <summary>
/// Where the separate recordings of a table of time series begin and end
/// (<see cref="CausalDiscoveryOptions.SeriesLengths"/>). A row of one recording never counts as the past of a row of another.
/// </summary>
internal sealed class Recordings
{
    private const string Missing = "The handling of recordings is added separately.";

    /// <param name="rows">The number of rows of the table.</param>
    /// <param name="lengths">The rows of each recording; null when the table is one recording.</param>
    /// <param name="maxLag">The largest lag, which every one of several recordings must exceed.</param>
    /// <exception cref="ArgumentException">The lengths do not add up to the rows, or one is too short.</exception>
    public Recordings(int rows, int[]? lengths = null, int maxLag = 0) => throw new NotImplementedException(Missing);

    /// <summary>The rows that have at least <paramref name="history"/> earlier rows in their own recording.</summary>
    public int[] Times(int history) => throw new NotImplementedException(Missing);

    /// <summary>
    /// Subtracts from every column of a table, given row by row, its mean within each recording. A column that does not vary
    /// within a recording becomes exactly zero there.
    /// </summary>
    public void Centre(double[] x, int columns) => throw new NotImplementedException(Missing);

    /// <summary>
    /// A copy of a column in which each recording starts at a later row and continues with its beginning. The number of rows is
    /// <paramref name="share"/>, from 0 to 1, of the possible ones; 0 rows is not possible.
    /// </summary>
    public double[] Shifted(double[] column, double share) => throw new NotImplementedException(Missing);
}
