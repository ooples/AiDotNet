namespace AiDotNet.Statistics;

/// <summary>Up to how many rows a save on this thread calculates statistics that compare every pair of rows.</summary>
internal static class PairwiseStatisticLimit
{
    /// <summary>About four million pairs, which take a fraction of a second.</summary>
    internal const int Default = 2000;

    [ThreadStatic]
    private static int? s_rows;

    internal static int Rows => s_rows ?? Default;

    /// <summary>Uses another limit until the returned scope is disposed.</summary>
    internal static Scope Use(int rows)
    {
        var scope = new Scope(s_rows);
        s_rows = rows;
        return scope;
    }

    /// <summary>Restores the limit that was in effect before.</summary>
    internal readonly struct Scope : IDisposable
    {
        private readonly int? _outer;

        internal Scope(int? outer) => _outer = outer;

        /// <inheritdoc/>
        public void Dispose() => s_rows = _outer;
    }
}
