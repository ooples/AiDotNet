using AiDotNet.Enums;
using AiDotNet.Evaluation.Options;

namespace AiDotNet.CausalDiscovery.TimeSeries;

/// <summary>The settings of a PCMCI+ search.</summary>
internal sealed class PcmciPlusSettings
{
    public double Level { get; set; } = 0.01;
    public int MinLag { get; set; }
    public int MaxLag { get; set; } = 5;
    public ColliderRule ColliderRule { get; set; } = ColliderRule.Majority;
    public bool MarkConflicts { get; set; } = true;
    public bool RetestLaggedLinks { get; set; }
    public bool RepeatSelection { get; set; } = true;
    public bool CountOnlyTestedLinks { get; set; }
    public int MaxConditions { get; set; } = int.MaxValue;
    public int MaxTargetConditions { get; set; } = int.MaxValue;
    public int MaxSourceConditions { get; set; } = int.MaxValue;
    public int MaxLaggedSourceConditions { get; set; } = int.MaxValue;
    public MultipleTestingCorrectionMethod Correction { get; set; } = MultipleTestingCorrectionMethod.None;
}

/// <summary>
/// The search of PCMCI+, written from the pseudocode of Runge (2020), arXiv:2003.03685 version 3: algorithm 1 (lagged phase, with
/// the correction of 2026), algorithm 2 (contemporaneous phase), algorithm S2 (colliders) and algorithm S3 (orientation rules).
/// </summary>
/// <remarks>
/// <para>Where the paper leaves something open:</para>
/// <list type="bullet">
/// <item>Correction for many tests: the paper has none. Runge et al. (2019) correct over the whole graph, so every possible link counts, also
/// those the lagged phase removed. <see cref="PcmciPlusSettings.CountOnlyTestedLinks"/> leaves these out. The correction comes before the
/// directions, so they are derived from the links that are reported.</item>
/// <item>Rule R3 needs an unambiguous triple k — i — l. The pseudocode asks for "unambiguous triples" but writes them as i — k → j, which
/// is never ambiguous because i and j are linked. The rule's proof uses that k — i — l is no collider. Applying it to an ambiguous
/// one could give a wrong direction where theorem 2 promises a correct graph, so there is no option for that.</item>
/// <item>A separating set counts once in the vote, even when it is found from both ends of a pair.</item>
/// </list>
/// </remarks>
internal sealed class PcmciPlusSearch
{
    private readonly LaggedTests _tests;
    private readonly PcmciPlusSettings _settings;
    private readonly int _variables;
    private readonly int[][] _candidates;

    /// <summary>[source node, target]: whether the two are linked. Links at lag 0 stand in both directions.</summary>
    private readonly bool[,] _linked;

    /// <summary>[source node, target]: the test with the largest p-value in the contemporaneous phase.</summary>
    private readonly (double Statistic, double PValue)[,] _weakest;

    /// <summary>The first separating set found, for pairs that the contemporaneous phase separated.</summary>
    private readonly Dictionary<(int Source, int Target), int[]> _separators = new();

    /// <summary>[from, to]: the link at lag 0 points from the first to the second; true both ways in a conflict.</summary>
    private readonly bool[,] _points;

    /// <summary>Unshielded triples (source node, middle, target) whose separating sets contradict each other.</summary>
    private readonly HashSet<(int Source, int Middle, int Target)> _ambiguous = new();

    public PcmciPlusSearch(ILaggedIndependenceTest test, PcmciPlusSettings settings)
    {
        _tests = new LaggedTests(test);
        _settings = settings;
        _variables = _tests.Variables;
        _candidates = _tests.SelectConditions(settings.Level, Math.Max(1, settings.MinLag), settings.MaxLag,
            settings.RepeatSelection);

        int nodes = _variables * (settings.MaxLag + 1);
        _linked = new bool[nodes, _variables];
        _weakest = new (double, double)[nodes, _variables];
        _points = new bool[_variables, _variables];
        for (int target = 0; target < _variables; target++)
        {
            var lagged = settings.RetestLaggedLinks
                ? Enumerable.Range(0, nodes).Where(node => node >= Math.Max(1, settings.MinLag) * _variables)
                : _candidates[target];
            foreach (int source in lagged) _linked[source, target] = true;
            for (int source = 0; source < _variables && settings.MinLag == 0; source++) _linked[source, target] = source != target;
        }
    }

    /// <summary>The lagged candidates of every variable after algorithm 1, strongest first.</summary>
    public IReadOnlyList<int[]> Candidates => _candidates;

    public List<LaggedLink> Run()
    {
        FindSkeleton();
        CorrectForManyTests();
        OrientColliders();
        ApplyRules();

        var links = new List<LaggedLink>();
        for (int source = 0; source < _linked.GetLength(0); source++)
        {
            for (int target = 0; target < _variables; target++)
            {
                if (!_linked[source, target]) continue;
                var (statistic, pValue) = _weakest[source, target];
                if (source >= _variables)
                {
                    links.Add(new LaggedLink(source % _variables, target, source / _variables, statistic, pValue,
                        EdgeEndpoint.Tail, EdgeEndpoint.Arrow));
                    continue;
                }

                bool forward = _points[source, target], backward = _points[target, source];
                if (forward && !backward)
                    links.Add(new LaggedLink(source, target, 0, statistic, pValue, EdgeEndpoint.Tail, EdgeEndpoint.Arrow));
                else if (source < target && forward == backward)
                {
                    var mark = forward ? EdgeEndpoint.Conflict : EdgeEndpoint.Tail;
                    links.Add(new LaggedLink(source, target, 0, statistic, pValue, mark, mark));
                }
            }
        }

        return links;
    }

    /// <summary>Algorithm 2. The neighbours stay as they were at the start of a round, so the order of the pairs doesn't matter.</summary>
    private void FindSkeleton()
    {
        int nodes = _linked.GetLength(0);
        var smallest = new double[_variables, _variables];
        for (int i = 0; i < _variables; i++)
            for (int j = 0; j < _variables; j++) smallest[i, j] = double.PositiveInfinity;

        for (int source = 0; source < nodes; source++)
            for (int target = 0; target < _variables; target++) _weakest[source, target] = (0, -1);

        for (int p = 0; p <= _settings.MaxConditions; p++)
        {
            var neighbours = Enumerable.Range(0, _variables).Select(target => Neighbours(target)
                .OrderByDescending(node => smallest[node, target]).ThenBy(node => node).ToArray()).ToArray();
            bool any = false;
            for (int source = 0; source < nodes; source++)
            {
                for (int target = 0; target < _variables; target++)
                {
                    if (!_linked[source, target]) continue;
                    var others = neighbours[target].Where(node => node != source).ToArray();
                    if (others.Length < p) continue;
                    any = true;
                    foreach (var chosen in LaggedTests.Subsets(others, p))
                    {
                        var result = Momentary(source, target, chosen);
                        if (source < _variables)
                            smallest[source, target] = Math.Min(smallest[source, target], Math.Abs(result.Statistic));
                        if (result.PValue > _weakest[source, target].PValue)
                        {
                            _weakest[source, target] = result;
                            if (source < _variables && result.PValue > _weakest[target, source].PValue)
                                _weakest[target, source] = result;
                        }

                        if (result.PValue <= _settings.Level) continue;
                        Unlink(source, target);
                        _separators[(source, target)] = chosen;
                        if (source < _variables) _separators[(target, source)] = chosen;
                        break;
                    }
                }
            }

            if (!any) break;
        }

        // Both directions of a link at lag 0 report the same test.
        for (int i = 0; i < _variables; i++)
        {
            for (int j = i + 1; j < _variables; j++)
            {
                var larger = _weakest[i, j].PValue >= _weakest[j, i].PValue ? _weakest[i, j] : _weakest[j, i];
                _weakest[i, j] = _weakest[j, i] = larger;
            }
        }
    }

    /// <summary>
    /// Adjusts the largest p-value of every pair for the number of pairs and removes the links that are no longer significant.
    /// A pair that the lagged phase separated counts as a test with p-value 1, or not at all.
    /// </summary>
    private void CorrectForManyTests()
    {
        if (_settings.Correction == MultipleTestingCorrectionMethod.None) return;
        var pairs = new List<(int Source, int Target)>();
        for (int source = _settings.MinLag * _variables; source < _linked.GetLength(0); source++)
            for (int target = 0; target < _variables; target++)
                if ((source >= _variables || source < target)
                    && (!_settings.CountOnlyTestedLinks || _weakest[source, target].PValue >= 0)) pairs.Add((source, target));

        var adjusted = PValueCorrection.Adjust(
            pairs.Select(pair => _weakest[pair.Source, pair.Target].PValue is >= 0 and var p ? p : 1).ToArray(), _settings.Correction);
        for (int k = 0; k < adjusted.Length; k++)
        {
            var (source, target) = pairs[k];
            _weakest[source, target].PValue = adjusted[k];
            if (source < _variables) _weakest[target, source].PValue = adjusted[k];
            if (adjusted[k] > _settings.Level) Unlink(source, target);
        }
    }

    /// <summary>Algorithm S2.</summary>
    private void OrientColliders()
    {
        var arrows = new List<(int From, int To)>();
        foreach (var (source, middle, target) in UnshieldedTriples())
        {
            if (IsCollider(source, middle, target) is not { } collider)
            {
                _ambiguous.Add((source, middle, target));
                continue;
            }

            if (!collider) continue;
            arrows.Add((target, middle));
            if (source < _variables) arrows.Add((source, middle));
        }

        Orient(arrows);
    }

    /// <summary>Whether the triple is a collider, or null when that is undecided.</summary>
    private bool? IsCollider(int source, int middle, int target)
    {
        if (_settings.ColliderRule == ColliderRule.FirstSeparatingSet)
        {
            // The lagged phase uses no conditions at lag 0. A link that only the correction removed has no separating set.
            if (_separators.TryGetValue((source, target), out var found)) return !found.Contains(middle);
            return source >= _variables && !_candidates[target].Contains(source) && !_settings.RetestLaggedLinks ? true : null;
        }

        var separating = new HashSet<int[]>(new LaggedTests.SameNodes());
        Collect(Neighbours(target).Where(node => node != source).ToArray());
        if (source < _variables) Collect(Neighbours(source).Where(node => node != target).ToArray());
        if (separating.Count == 0) return null;

        int with = separating.Count(set => set.Contains(middle));
        if (_settings.ColliderRule == ColliderRule.Conservative)
            return with == 0 ? true : with == separating.Count ? false : null;
        return 2 * with < separating.Count ? true : 2 * with > separating.Count ? false : null;

        void Collect(int[] neighbours)
        {
            for (int p = 0; p <= Math.Min(neighbours.Length, _settings.MaxConditions); p++)
                foreach (var chosen in LaggedTests.Subsets(neighbours, p))
                    if (Momentary(source, target, chosen).PValue > _settings.Level) separating.Add(chosen);
        }
    }

    /// <summary>Algorithm S3.</summary>
    private void ApplyRules()
    {
        while (Orient(RuleOne()) | Orient(RuleTwo()) | Orient(RuleThree()))
        {
        }
    }

    /// <summary>R1: a → k — j with a and j not linked gives k → j, because the triple is no collider.</summary>
    private IEnumerable<(int From, int To)> RuleOne()
    {
        foreach (var (source, middle, target) in UnshieldedTriples())
            if ((source >= _variables || Directed(source, middle)) && Open(middle, target)
                && !_ambiguous.Contains((source, middle, target)))
                yield return (middle, target);
    }

    /// <summary>R2: i → k → j with i — j gives i → j, because the other direction would close a cycle.</summary>
    private IEnumerable<(int From, int To)> RuleTwo()
    {
        for (int i = 0; i < _variables; i++)
            for (int j = 0; j < _variables; j++)
                for (int k = 0; k < _variables; k++)
                    if (Directed(i, k) && Directed(k, j) && Open(i, j)) yield return (i, j);
    }

    /// <summary>
    /// R3: i — k → j and i — l → j with k and l not linked and i — j gives i → j. The rule rests on k — i — l being no collider,
    /// so that triple must not be ambiguous.
    /// </summary>
    private IEnumerable<(int From, int To)> RuleThree()
    {
        for (int i = 0; i < _variables; i++)
            for (int j = 0; j < _variables; j++)
                for (int k = 0; k < _variables; k++)
                    for (int l = k + 1; l < _variables; l++)
                        if (Open(i, k) && Directed(k, j) && Open(i, l) && Directed(l, j) && !_linked[k, l] && Open(i, j)
                            && !_ambiguous.Contains((k, i, l)))
                            yield return (i, j);
    }

    /// <summary>
    /// Sets the arrows. With conflict marks all of them are collected first, and a link that gets both directions is marked.
    /// Without, each one is set at once and the first direction of a link stays.
    /// </summary>
    private bool Orient(IEnumerable<(int From, int To)> arrows)
    {
        bool changed = false;
        foreach (var (from, to) in _settings.MarkConflicts ? arrows.ToArray() : arrows)
        {
            if (_points[from, to] || (_points[to, from] && !_settings.MarkConflicts)) continue;
            _points[from, to] = true;
            changed = true;
        }

        return changed;
    }

    /// <summary>
    /// Triples a — k — j with k and j at lag 0, a → k when a is earlier, and a and j not linked; at lag 0 in both directions.
    /// </summary>
    private IEnumerable<(int Source, int Middle, int Target)> UnshieldedTriples()
    {
        for (int source = 0; source < _linked.GetLength(0); source++)
            for (int middle = 0; middle < _variables; middle++)
                for (int target = 0; target < _variables; target++)
                    if (source != target && _linked[source, middle] && _linked[middle, target] && !_linked[source, target])
                        yield return (source, middle, target);
    }

    private (double Statistic, double PValue) Momentary(int source, int target, int[] chosen)
    {
        int maxSource = source < _variables ? _settings.MaxSourceConditions : _settings.MaxLaggedSourceConditions;
        var given = _tests.MomentaryConditions(_candidates, source, target, _settings.MaxTargetConditions, maxSource);
        given.UnionWith(chosen);
        return _tests.Test(source, target, given);
    }

    private IEnumerable<int> Neighbours(int target) => Enumerable.Range(0, _variables).Where(node => _linked[node, target]);

    private bool Directed(int from, int to) => _linked[from, to] && _points[from, to] && !_points[to, from];

    private bool Open(int i, int j) => _linked[i, j] && !_points[i, j] && !_points[j, i];

    private void Unlink(int source, int target)
    {
        _linked[source, target] = false;
        if (source < _variables) _linked[target, source] = false;
    }
}
