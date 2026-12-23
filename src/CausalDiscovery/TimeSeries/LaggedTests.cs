using AiDotNet.Enums;

namespace AiDotNet.CausalDiscovery.TimeSeries;

/// <summary>A link X_source(t - lag) — X_target(t) that a search found, with its marks.</summary>
internal readonly record struct LaggedLink(int Source, int Target, int Lag, double Weight, double PValue,
    EdgeEndpoint AtSource, EdgeEndpoint AtTarget);

/// <summary>
/// The independence tests of one search over lagged variables. Each test is made once and remembered. A node is one number,
/// variable + lag * <see cref="Variables"/>, so ascending nodes go from recent to old.
/// </summary>
internal sealed class LaggedTests
{
    private readonly ILaggedIndependenceTest _test;
    private readonly Dictionary<int[], (double Statistic, double PValue)> _known = new(new SameNodes());

    public LaggedTests(ILaggedIndependenceTest test)
    {
        Guard.NotNull(test);
        _test = test;
    }

    /// <summary>Number of variables, which is also the distance between a node and the same variable one step earlier.</summary>
    public int Variables => _test.Variables;

    /// <summary>
    /// The test statistic and p-value of the hypothesis that nodes <paramref name="x"/> and <paramref name="y"/> are independent
    /// given <paramref name="given"/>, which may be in any order.
    /// </summary>
    public (double Statistic, double PValue) Test(int x, int y, IReadOnlyCollection<int> given)
    {
        var key = new int[given.Count + 2];
        int k = 2;
        foreach (int node in given) key[k++] = node;
        Array.Sort(key, 2, given.Count);
        key[0] = Math.Min(x, y);
        key[1] = Math.Max(x, y);
        if (_known.TryGetValue(key, out var known)) return known;

        var result = _test.Test(Pair(key[0]), Pair(key[1]), key.Skip(2).Select(Pair).ToArray());
        _known.Add(key, result);
        return result;
    }

    /// <summary>Every choice of <paramref name="size"/> of <paramref name="items"/>, those with the first items first.</summary>
    public static IEnumerable<int[]> Subsets(IReadOnlyList<int> items, int size)
    {
        if (size > items.Count) yield break;
        var chosen = Enumerable.Range(0, size).ToArray();
        while (true)
        {
            yield return Array.ConvertAll(chosen, position => items[position]);
            int last = size - 1;
            while (last >= 0 && chosen[last] == items.Count - size + last) last--;
            if (last < 0) yield break;
            chosen[last]++;
            for (int k = last + 1; k < size; k++) chosen[k] = chosen[k - 1] + 1;
        }
    }

    /// <summary>
    /// For every variable the lagged nodes that may be its causes, strongest first (Runge et al. 2019, algorithm S1 with one
    /// condition set per size; Runge 2020, algorithm 1). A candidate goes when it is independent of the variable given the p
    /// strongest other candidates, for p = 0, 1, 2, ...
    /// </summary>
    /// <param name="level">A candidate with a larger p-value goes.</param>
    /// <param name="firstLag">The smallest lag, at least 1.</param>
    /// <param name="lastLag">The largest lag.</param>
    /// <param name="untilStable">Whether to repeat the last round until nothing goes, as the 2026 correction of Runge (2020)
    /// requires.</param>
    /// <param name="maxSize">The largest p.</param>
    public int[][] SelectConditions(double level, int firstLag, int lastLag, bool untilStable, int maxSize = int.MaxValue)
    {
        var selected = new int[Variables][];
        for (int target = 0; target < Variables; target++)
        {
            var kept = Enumerable.Range(firstLag * Variables, Math.Max(0, lastLag - firstLag + 1) * Variables).ToArray();
            var weakest = kept.ToDictionary(node => node, _ => double.PositiveInfinity);
            bool removed = false;
            for (int p = 0; kept.Length > 0 && p <= maxSize && (kept.Length - 1 >= p || (untilStable && removed)); p++)
            {
                p = Math.Min(p, kept.Length - 1);
                var stay = new List<int>();
                foreach (int candidate in kept)
                {
                    var (statistic, pValue) = Test(candidate, target, kept.Where(node => node != candidate).Take(p).ToArray());
                    weakest[candidate] = Math.Min(weakest[candidate], Math.Abs(statistic));
                    if (pValue <= level) stay.Add(candidate);
                }

                removed = stay.Count < kept.Length;
                kept = stay.OrderByDescending(node => weakest[node]).ThenBy(node => node).ToArray();
            }

            selected[target] = kept;
        }

        return selected;
    }

    /// <summary>
    /// The conditions of the momentary conditional independence test of <paramref name="source"/> (a node) and
    /// <paramref name="target"/> (a variable at lag 0): the first <paramref name="maxTarget"/> candidates of the target other than
    /// the source, and the first <paramref name="maxSource"/> candidates of the source, moved to its time.
    /// </summary>
    public HashSet<int> MomentaryConditions(int[][] candidates, int source, int target, int maxTarget, int maxSource)
    {
        int shift = source - (source % Variables);
        var given = new HashSet<int>(candidates[target].Where(node => node != source).Take(maxTarget));
        given.UnionWith(candidates[source % Variables].Take(maxSource).Select(node => node + shift));
        return given;
    }

    private (int Variable, int Lag) Pair(int node) => (node % Variables, node / Variables);

    /// <summary>Compares arrays of nodes by their contents.</summary>
    internal sealed class SameNodes : IEqualityComparer<int[]>
    {
        public bool Equals(int[]? x, int[]? y)
            => ReferenceEquals(x, y) || (x is not null && y is not null && x.AsSpan().SequenceEqual(y));

        public int GetHashCode(int[] nodes)
        {
            unchecked
            {
                int hash = 17;
                foreach (int node in nodes) hash = (hash * 31) + node;
                return hash;
            }
        }
    }
}
