using AiDotNet.Models.Options;

namespace AiDotNet.CausalDiscovery;

/// <summary>What the caller already knows: edges that are required or forbidden.</summary>
internal sealed class EdgeKnowledge
{
    private readonly HashSet<(int From, int To)> _required;
    private readonly HashSet<(int From, int To)> _forbidden;

    /// <exception cref="ArgumentException">An edge is impossible or contradicts another one.</exception>
    public EdgeKnowledge((int From, int To)[]? required, (int From, int To)[]? forbidden)
    {
        _required = new HashSet<(int, int)>(required ?? Array.Empty<(int, int)>());
        _forbidden = new HashSet<(int, int)>(forbidden ?? Array.Empty<(int, int)>());
        foreach (var (edge, option) in _required.Select(e => (e, "RequiredEdges"))
                     .Concat(_forbidden.Select(e => (e, "ForbiddenEdges"))))
        {
            if (edge.From < 0 || edge.To < 0)
                throw new ArgumentException($"{option} has {edge.From} -> {edge.To}, and indices must not be negative.");
            if (edge.From == edge.To)
                throw new ArgumentException($"{option} has an edge from variable {edge.From} to itself.");
        }

        foreach (var (from, to) in _required)
            if (_forbidden.Contains((from, to)))
                throw new ArgumentException($"The edge {from} -> {to} is both required and forbidden.");

        // Variables that no remaining required edge points to can be taken away one by one unless there is a cycle.
        var remaining = new HashSet<(int From, int To)>(_required);
        while (remaining.Count > 0)
        {
            var effects = new HashSet<int>(remaining.Select(e => e.To));
            if (remaining.RemoveWhere(e => !effects.Contains(e.From)) == 0)
                throw new ArgumentException("RequiredEdges form a cycle.");
        }
    }

    public IEnumerable<(int From, int To)> Required => _required;

    public IEnumerable<(int From, int To)> Forbidden => _forbidden;

    /// <summary>Whether <paramref name="from"/> cannot cause <paramref name="to"/> directly.</summary>
    public bool Forbids(int from, int to) => _forbidden.Contains((from, to)) || _required.Contains((to, from));

    /// <summary>Whether <paramref name="from"/> is known to cause <paramref name="to"/> directly.</summary>
    public bool Requires(int from, int to) => _required.Contains((from, to));

    /// <summary>Whether the two variables cannot be adjacent.</summary>
    public bool Separates(int a, int b) => _forbidden.Contains((a, b)) && _forbidden.Contains((b, a));

    /// <summary>Throws when an edge names a variable that the data don't have.</summary>
    public void CheckVariables(int count)
    {
        foreach (var (from, to) in _required.Concat(_forbidden))
        {
            if (from >= count || to >= count)
                throw new ArgumentException($"RequiredEdges or ForbiddenEdges has {from} -> {to}, but the data have {count} variables.");
        }
    }
}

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

/// <summary>
/// The <see cref="CausalDiscoveryOptions"/> that only some methods have. A method that does not have one of them
/// refuses options in which it is set, instead of ignoring it.
/// </summary>
[Flags]
internal enum MethodSpecificOptions
{
    None = 0,
    MaxPathLength = 8,
    WeightDecay = 16,
    ColliderPriority = 32,
    RequiredEdges = 64,
    ForbiddenEdges = 128,
    IndependenceTest = 256,
    OrderIndependentOrientation = 512,
    ForbiddenEdgesAllowHiddenCauses = 1024,
    /// <summary><see cref="CausalDiscoveryOptions.LingamMeasure"/>.</summary>
    LingamMeasure = 2048,
    /// <summary><see cref="CausalDiscoveryOptions.RequiredPaths"/>.</summary>
    RequiredPaths = 4096,
    /// <summary><see cref="CausalDiscoveryOptions.ForbiddenPaths"/>.</summary>
    ForbiddenPaths = 8192,
    /// <summary><see cref="CausalDiscoveryOptions.ApplyPathsSoftly"/>.</summary>
    ApplyPathsSoftly = 16384,
    /// <summary><see cref="CausalDiscoveryOptions.LagSelection"/>.</summary>
    LagSelection = 32768,
    /// <summary><see cref="CausalDiscoveryOptions.PruneLaggedEffects"/>.</summary>
    PruneLaggedEffects = 65536,
    /// <summary><see cref="CausalDiscoveryOptions.CentreSeries"/>.</summary>
    CentreSeries = 131072
}

internal static class MethodSpecificOptionsExtensions
{
    /// <summary>Throws when an option is set that is not among <paramref name="honoured"/>.</summary>
    public static void RejectOthers(this MethodSpecificOptions honoured, CausalDiscoveryOptions? options, string method)
    {
        if (options is null) return;
        Check(MethodSpecificOptions.MaxPathLength, options.MaxPathLength.HasValue);
        Check(MethodSpecificOptions.WeightDecay, options.WeightDecay.HasValue);
        Check(MethodSpecificOptions.ColliderPriority, options.ColliderPriority.HasValue);
        Check(MethodSpecificOptions.RequiredEdges, options.RequiredEdges is not null);
        Check(MethodSpecificOptions.ForbiddenEdges, options.ForbiddenEdges is not null);
        Check(MethodSpecificOptions.IndependenceTest, options.IndependenceTest.HasValue);
        Check(MethodSpecificOptions.OrderIndependentOrientation, options.OrderIndependentOrientation.HasValue);
        Check(MethodSpecificOptions.ForbiddenEdgesAllowHiddenCauses, options.ForbiddenEdgesAllowHiddenCauses.HasValue);
        Check(MethodSpecificOptions.LingamMeasure, options.LingamMeasure.HasValue);
        Check(MethodSpecificOptions.RequiredPaths, options.RequiredPaths is not null);
        Check(MethodSpecificOptions.ForbiddenPaths, options.ForbiddenPaths is not null);
        Check(MethodSpecificOptions.ApplyPathsSoftly, options.ApplyPathsSoftly.HasValue);
        Check(MethodSpecificOptions.LagSelection, options.LagSelection.HasValue);
        Check(MethodSpecificOptions.PruneLaggedEffects, options.PruneLaggedEffects.HasValue);
        Check(MethodSpecificOptions.CentreSeries, options.CentreSeries.HasValue);

        void Check(MethodSpecificOptions option, bool isSet)
        {
            if (isSet && (honoured & option) == 0)
                throw new ArgumentException($"{method} has no {option} option. Leave it unset (null).", nameof(options));
        }
    }
}
