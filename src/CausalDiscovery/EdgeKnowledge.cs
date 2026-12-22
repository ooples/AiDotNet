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
