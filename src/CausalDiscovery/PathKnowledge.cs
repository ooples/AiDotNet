namespace AiDotNet.CausalDiscovery;

/// <summary>Which directed paths between variables, direct or through others, are known to exist or not to exist.</summary>
internal sealed class PathKnowledge
{
    private readonly HashSet<(int From, int To)> _required;
    private readonly HashSet<(int From, int To)> _forbidden;
    private readonly HashSet<(int First, int Second)> _order = new();

    /// <param name="required">Pairs with a directed path.</param>
    /// <param name="forbidden">Pairs without a directed path.</param>
    /// <param name="softly">Whether the knowledge only guides the search instead of fixing the order.</param>
    /// <exception cref="ArgumentException">A path is impossible or the paths contradict each other.</exception>
    public PathKnowledge((int From, int To)[]? required, (int From, int To)[]? forbidden, bool softly)
    {
        _required = new HashSet<(int, int)>(required ?? Array.Empty<(int, int)>());
        _forbidden = new HashSet<(int, int)>(forbidden ?? Array.Empty<(int, int)>());
        Softly = softly;
        foreach (var (path, option) in _required.Select(p => (p, "RequiredPaths"))
                     .Concat(_forbidden.Select(p => (p, "ForbiddenPaths"))))
        {
            if (path.From < 0 || path.To < 0)
                throw new ArgumentException($"{option} has {path.From} -> {path.To}, and indices must not be negative.");
            if (path.From == path.To)
                throw new ArgumentException($"{option} has a path from variable {path.From} to itself.");
        }

        var implied = Closure(_required);
        if (implied.Any(p => p.From == p.To)) throw new ArgumentException("RequiredPaths form a cycle.");
        foreach (var (from, to) in _forbidden)
            if (implied.Contains((from, to)))
                throw new ArgumentException($"ForbiddenPaths has {from} -> {to}, but RequiredPaths imply that path.");
        if (softly) return;

        // As in lingam, "no path from a to b" puts b before a, unless both directions are forbidden.
        _order.UnionWith(_required);
        foreach (var (from, to) in _forbidden)
            if (!_forbidden.Contains((to, from))) _order.Add((to, from));
        if (Closure(_order).Any(p => p.From == p.To))
        {
            throw new ArgumentException(
                "RequiredPaths and ForbiddenPaths leave no causal order: a path forbidden in one direction only puts its end "
                + "before its start, and together the paths form a cycle. Forbid the path in both directions if the two "
                + "variables don't affect each other, or set ApplyPathsSoftly.");
        }
    }

    public bool Softly { get; }

    /// <summary>Whether the known order puts another of the remaining variables before this one.</summary>
    public bool HasEarlier(int variable, IEnumerable<int> remaining) => remaining.Any(r => _order.Contains((r, variable)));

    public bool Requires(int from, int to) => _required.Contains((from, to));

    public bool Forbids(int from, int to) => _forbidden.Contains((from, to));

    /// <summary>Throws when a path names a variable that the data don't have.</summary>
    public void CheckVariables(int count)
    {
        foreach (var (from, to) in _required.Concat(_forbidden))
        {
            if (from >= count || to >= count)
                throw new ArgumentException($"RequiredPaths or ForbiddenPaths has {from} -> {to}, but the data have {count} variables.");
        }
    }

    private static HashSet<(int From, int To)> Closure(HashSet<(int From, int To)> paths)
    {
        var next = paths.ToLookup(p => p.From, p => p.To);
        var result = new HashSet<(int, int)>();
        foreach (int start in paths.Select(p => p.From).Distinct())
        {
            var pending = new Stack<int>(next[start]);
            while (pending.Count > 0)
            {
                int reached = pending.Pop();
                if (!result.Add((start, reached))) continue;
                foreach (int further in next[reached]) pending.Push(further);
            }
        }

        return result;
    }
}
