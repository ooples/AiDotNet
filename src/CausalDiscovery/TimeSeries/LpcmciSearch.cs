using AiDotNet.Enums;

namespace AiDotNet.CausalDiscovery.TimeSeries;

/// <summary>
/// The search of LPCMCI, written from Gerhardus and Runge (2020), arXiv:2007.01884: algorithm 1, the removal phases (algorithms S2
/// and S3), the orientation phase (algorithm S4) and the rules of section S4.
/// </summary>
/// <remarks>
/// <para>
/// The graph is kept over the window t - MaxLag .. t. An edge is stored once for all its copies at other times. Each end has a mark, and
/// says whether the search for a separating set among the possible ancestors of that end is finished. The middle marks of the paper
/// follow from that, without an order of the variables: "L" means finished at the smaller end, "R" at the larger, "!" at both, and "?" at
/// neither. An edge with an empty middle mark is certain.
/// </para>
/// <para>
/// Where the paper leaves a choice, this class decides as follows. Results of a pass over the edges are applied together at its end, so
/// no pair sees changes that depend on the order of the pairs. The majority vote searches separating sets of every size, because the
/// paper limits only the last removal phase; that can take long in dense graphs, so there is a separate limit for it. Rule R4 is used where the edges of its path are certain.
/// </para>
/// </remarks>
internal sealed class LpcmciSearch
{
    private const int NoLimit = int.MaxValue;

    private readonly LaggedTests _tests;
    private readonly double _level;
    private readonly int _variables;
    private readonly int _maxLag;
    private readonly int _preliminaryPhases;
    private readonly int _firstLimit;
    private readonly int _lastLimit;
    private readonly int _voteLimit;
    private readonly int _nodes;

    // One entry for each ordered pair of variables and time difference; it describes the edge at its second node.
    private readonly EdgeEndpoint[] _marks;
    private readonly bool[] _searched;
    private readonly bool[] _certain;
    private readonly bool[] _wasParent;
    private readonly (double Statistic, double PValue)[] _weakest;

    private readonly Dictionary<int, HashSet<int[]>> _separators = new();
    private readonly Dictionary<(int A, int C), HashSet<int[]>> _votes = new();

    /// <param name="test">The independence test; its history must be at least twice <paramref name="maxLag"/>.</param>
    /// <param name="level">Significance level.</param>
    /// <param name="maxLag">Length of the time window.</param>
    /// <param name="preliminaryPhases">The k of the paper.</param>
    /// <param name="maxConditions">Largest number of searched conditions in every phase; null for no limit in the first removal
    /// phase and 3 in the last, as in the paper's experiments.</param>
    /// <param name="maxVoteConditions">Largest number of searched conditions behind the majority vote; null for
    /// <paramref name="maxConditions"/>.</param>
    public LpcmciSearch(ILaggedIndependenceTest test, double level, int maxLag, int preliminaryPhases, int? maxConditions = null,
        int? maxVoteConditions = null)
    {
        _tests = new LaggedTests(test);
        _level = level;
        _variables = _tests.Variables;
        _maxLag = maxLag;
        _preliminaryPhases = preliminaryPhases;
        _firstLimit = maxConditions ?? NoLimit;
        _lastLimit = maxConditions ?? 3;
        _voteLimit = maxVoteConditions ?? _firstLimit;
        _nodes = _variables * (maxLag + 1);

        int slots = _variables * _variables * ((2 * maxLag) + 1);
        _marks = new EdgeEndpoint[slots];
        _searched = new bool[slots];
        _certain = new bool[slots];
        _wasParent = new bool[slots];
        _weakest = new (double, double)[slots];
    }

    public List<LaggedLink> Run()
    {
        Initialize(Array.Empty<int>());
        for (int phase = 0; phase < _preliminaryPhases; phase++)
        {
            RemoveByAncestors();
            Initialize(Enumerable.Range(0, _marks.Length).Where(slot =>
                _marks[slot] == EdgeEndpoint.Arrow && _marks[Reverse(slot)] == EdgeEndpoint.Tail).ToArray());
        }

        RemoveByAncestors();
        RemoveByNonAncestors();

        var links = new List<LaggedLink>();
        foreach (var (a, b) in AllEdges())
        {
            var (statistic, pValue) = _weakest[Slot(a, b)];
            EdgeEndpoint atA = At(b, a), atB = At(a, b);
            links.Add(atA == EdgeEndpoint.Arrow && atB == EdgeEndpoint.Tail
                ? new LaggedLink(b, a, 0, statistic, pValue, atB, atA)
                : new LaggedLink(a % _variables, b, a / _variables, statistic, pValue, atA, atB));
        }

        return links;
    }

    // ---- The graph -------------------------------------------------------------------------------------------------------------

    private int Lag(int node) => node / _variables;

    private int Slot(int from, int to)
        => (((from % _variables) * _variables) + (to % _variables)) * ((2 * _maxLag) + 1) + Lag(from) - Lag(to) + _maxLag;

    private int Reverse(int slot)
    {
        int lags = (2 * _maxLag) + 1, pair = slot / lags;
        return ((((pair % _variables) * _variables) + (pair / _variables)) * lags) + (lags - 1 - (slot % lags));
    }

    /// <summary>The mark at <paramref name="at"/> of the edge from <paramref name="other"/>; None when there is no edge.</summary>
    private EdgeEndpoint At(int other, int at)
        => Math.Abs(Lag(other) - Lag(at)) > _maxLag ? EdgeEndpoint.None : _marks[Slot(other, at)];

    private bool Linked(int a, int b) => At(a, b) != EdgeEndpoint.None;

    private bool Certain(int a, int b) => _certain[Slot(a, b)];

    private bool Directed(int from, int to) => At(from, to) == EdgeEndpoint.Arrow && At(to, from) == EdgeEndpoint.Tail;

    private bool PotentiallyDirected(int from, int to)
        => At(to, from) is EdgeEndpoint.Circle or EdgeEndpoint.Tail && At(from, to) is EdgeEndpoint.Circle or EdgeEndpoint.Arrow;

    private IEnumerable<int> Window => Enumerable.Range(0, _nodes);

    /// <summary>The edges at one lag, or with -1 the edges of variables with themselves; one copy each, ending at time t.</summary>
    private IEnumerable<(int A, int B)> Edges(int lag)
    {
        for (int b = 0; b < _variables; b++)
        {
            if (lag < 0)
            {
                for (int l = 1; l <= _maxLag; l++)
                    if (Linked(b + (l * _variables), b)) yield return (b + (l * _variables), b);
                continue;
            }

            for (int i = 0; i < _variables; i++)
                if ((lag == 0 ? i < b : i != b) && Linked(i + (lag * _variables), b)) yield return (i + (lag * _variables), b);
        }
    }

    private IEnumerable<(int A, int B)> AllEdges() => Enumerable.Range(-1, _maxLag + 2).SelectMany(Edges);

    /// <summary>Algorithm 1, lines 1 and 4: the complete graph, with the given edges (by slot) known to be directed.</summary>
    private void Initialize(int[] directed)
    {
        _separators.Clear();
        _votes.Clear();
        for (int from = 0; from < _nodes; from++)
        {
            for (int to = 0; to < _nodes; to++)
            {
                int slot = Slot(from, to);
                bool later = Lag(to) < Lag(from);
                _marks[slot] = from == to || (Lag(from) == Lag(to) && from % _variables == to % _variables) ? EdgeEndpoint.None
                    : later ? EdgeEndpoint.Arrow : EdgeEndpoint.Circle;

                // The later node is no ancestor of the earlier one, so the search among the earlier one's ancestors is not needed.
                _searched[slot] = Lag(to) > Lag(from);
                _certain[slot] = false;
                _wasParent[slot] = false;
                _weakest[slot] = (double.PositiveInfinity, -1);
            }
        }

        foreach (int slot in directed)
        {
            _marks[slot] = EdgeEndpoint.Arrow;
            _marks[Reverse(slot)] = EdgeEndpoint.Tail;
            _searched[slot] = _searched[Reverse(slot)] = false;
            _wasParent[slot] = true;
        }
    }

    private int[] Parents(int a, int b)
        => Window.Where(node => node != a && node != b && (Directed(node, a) || Directed(node, b))).ToArray();

    /// <summary>Definition S4: the neighbours of <paramref name="at"/> that may be its ancestors.</summary>
    private int[] PossibleAncestors(int at, int other)
        => Window.Where(node => node != other && Lag(node) >= Lag(at) && Linked(node, at) && At(at, node) != EdgeEndpoint.Arrow)
            .ToArray();

    /// <summary>
    /// Definition S5: nodes that can matter for separating two nodes of which neither is an ancestor of the other. The paths of its
    /// part 3 are followed edge by edge without checking that a node isn't visited twice, so the set may be larger, never smaller.
    /// </summary>
    private HashSet<int> PossibleSeparators(int at, int other)
    {
        var result = new HashSet<int>(PossibleAncestors(at, other).Where(node => At(node, other) != EdgeEndpoint.Tail));
        var steps = new Queue<(int From, int To)>();
        var seen = new HashSet<(int, int)>();
        int later = Math.Min(Lag(at), Lag(other));
        foreach (int first in Window)
        {
            if (first == other || !Linked(first, at) || At(first, at) == EdgeEndpoint.Tail) continue;
            if (At(other, first) == EdgeEndpoint.Arrow || Lag(first) < Lag(other)) continue;
            Visit(at, first);
        }

        while (steps.Count > 0)
        {
            var (from, node) = steps.Dequeue();
            var mark = At(from, node);
            if (mark == EdgeEndpoint.Tail) continue;
            foreach (int next in Window)
            {
                if (next == at || next == other || next == from || !Linked(node, next) || At(next, node) == EdgeEndpoint.Tail) continue;
                if (!Linked(from, next) && (mark != EdgeEndpoint.Arrow || At(next, node) != EdgeEndpoint.Arrow)) continue;
                if (At(next, at) == EdgeEndpoint.Tail || At(next, other) == EdgeEndpoint.Tail || Lag(next) < later) continue;
                if (At(at, next) == EdgeEndpoint.Arrow && At(other, next) == EdgeEndpoint.Arrow) continue;
                Visit(node, next);
            }
        }

        return result;

        void Visit(int from, int node)
        {
            if (!seen.Add((from, node))) return;
            result.Add(node);
            steps.Enqueue((from, node));
        }
    }

    /// <summary>The nodes with the strongest dependence on <paramref name="at"/> first.</summary>
    private int[] Strongest(IEnumerable<int> nodes, int at)
        => nodes.OrderByDescending(node => Math.Abs(_weakest[Slot(node, at)].Statistic))
            .ThenBy(node => node).ToArray();

    // ---- The removal phases ----------------------------------------------------------------------------------------------------

    /// <summary>Algorithm S2: separates pairs of which one may be an ancestor of the other.</summary>
    private void RemoveByAncestors()
    {
        int p = 0;
        while (AllEdges().Any(edge => !Certain(edge.A, edge.B)
            && !(_searched[Slot(edge.A, edge.B)] && _searched[Slot(edge.B, edge.A)])))
        {
            bool removed = RemovalRound((a, b, pass) =>
            {
                var known = Parents(a, b);
                foreach (var (end, other) in new[] { (b, a), (a, b) })
                {
                    if (_searched[Slot(other, end)]) continue;
                    var search = Strongest(PossibleAncestors(end, other).Except(known), end);
                    if (search.Length < p || p > _firstLimit) pass.Finished.Add(Slot(other, end));
                    else pass.Search(a, b, search, p, known);
                }
            });

            if (removed) Orient(FirstRules(), laggedOnly: true);
            p = removed ? 0 : p + 1;
        }

        Orient(AllRules(), laggedOnly: false);
    }

    /// <summary>Algorithm S3: separates pairs of which neither is an ancestor of the other.</summary>
    private void RemoveByNonAncestors()
    {
        int p = 0;
        while (AllEdges().Any(edge => !Certain(edge.A, edge.B)))
        {
            bool removed = RemovalRound((a, b, pass) =>
            {
                var parents = Parents(a, b);
                var ever = Window.Where(node => node != a && node != b && (WasParent(node, a) || WasParent(node, b))).ToArray();
                var ends = Lag(a) == 0 ? new[] { (b, a), (a, b) } : new[] { (b, a) };
                var plans = new List<(int[] Search, int[] Known)>();
                foreach (var (end, other) in ends)
                {
                    var possible = PossibleSeparators(end, other);
                    plans.Add((Strongest(possible.Except(parents).Except(ever), end),
                        parents.Union(ever.Where(possible.Contains)).ToArray()));
                }

                if (p > _lastLimit || plans.Any(plan => plan.Search.Length < p))
                {
                    pass.Certain.Add(Slot(a, b));
                    return;
                }

                foreach (var (search, known) in plans) pass.Search(a, b, search, p, known);
            });

            if (removed) Orient(AllRules(), laggedOnly: false);
            p = removed ? 0 : p + 1;
        }

        Orient(AllRules(), laggedOnly: false);
    }

    private bool WasParent(int node, int of) => Math.Abs(Lag(node) - Lag(of)) <= _maxLag && _wasParent[Slot(node, of)];

    /// <summary>
    /// One value of p: first the edges of variables with themselves, then the others by lag. What a pass finds is applied at its end.
    /// </summary>
    private bool RemovalRound(Action<int, int, Pass> examine)
    {
        bool removed = false;
        for (int lag = -1; lag <= _maxLag; lag++)
        {
            var pass = new Pass(this);
            foreach (var (a, b) in Edges(lag))
                if (!Certain(a, b)) examine(a, b, pass);

            foreach (int slot in pass.Finished) _searched[slot] = true;
            foreach (int slot in pass.Certain) _certain[slot] = _certain[Reverse(slot)] = true;
            foreach (var (a, b, result) in pass.Results) Remember(a, b, result);
            foreach (var (a, b, set) in pass.Separated)
            {
                Remove(a, b, set);
                removed = true;
            }

            _votes.Clear();
        }

        return removed;
    }

    /// <summary>The results of one pass over the edges.</summary>
    private sealed class Pass
    {
        private readonly LpcmciSearch _owner;

        public Pass(LpcmciSearch owner) => _owner = owner;

        public List<int> Finished { get; } = new();
        public List<int> Certain { get; } = new();
        public List<(int A, int B, (double Statistic, double PValue) Result)> Results { get; } = new();
        public List<(int A, int B, int[] Set)> Separated { get; } = new();

        public void Search(int a, int b, int[] search, int size, int[] known)
        {
            foreach (var chosen in LaggedTests.Subsets(search, size))
            {
                var given = chosen.Concat(known).ToArray();
                var result = _owner._tests.Test(a, b, given);
                Results.Add((a, b, result));
                if (result.PValue <= _owner._level) continue;
                Separated.Add((a, b, given));
                break;
            }
        }
    }

    private void Remember(int a, int b, (double Statistic, double PValue) result)
    {
        var (statistic, pValue) = _weakest[Slot(a, b)];
        if (Math.Abs(result.Statistic) < Math.Abs(statistic)) statistic = result.Statistic;
        _weakest[Slot(a, b)] = _weakest[Slot(b, a)] = (statistic, Math.Max(pValue, result.PValue));
    }

    private void Remove(int a, int b, int[] separator)
    {
        _marks[Slot(a, b)] = _marks[Slot(b, a)] = EdgeEndpoint.None;
        var (first, second, shift) = Canonical(a, b);
        int slot = Slot(first, second);
        if (!_separators.TryGetValue(slot, out var sets))
            _separators.Add(slot, sets = new HashSet<int[]>(new LaggedTests.SameNodes()));
        sets.Add(separator.Select(node => node - shift).OrderBy(node => node).ToArray());
    }

    /// <summary>The copy of a pair whose later node is at time t, the earlier (or lower) node first, and how far it was moved.</summary>
    private (int First, int Second, int Shift) Canonical(int a, int b)
    {
        int shift = Math.Min(Lag(a), Lag(b)) * _variables;
        return a > b ? (a - shift, b - shift, shift) : (b - shift, a - shift, shift);
    }

    // ---- Separating sets -------------------------------------------------------------------------------------------------------

    private HashSet<int[]> Found(int a, int c)
    {
        var (first, second, _) = Canonical(a, c);
        return _separators.TryGetValue(Slot(first, second), out var sets) ? sets : new HashSet<int[]>();
    }

    /// <summary>
    /// The found separating sets of a and c, and all others among their possible ancestors (the modified majority rule, section S5).
    /// </summary>
    private HashSet<int[]> AllFound(int a, int c)
    {
        var (first, second, _) = Canonical(a, c);
        if (_votes.TryGetValue((first, second), out var sets)) return sets;
        sets = new HashSet<int[]>(Found(a, c), new LaggedTests.SameNodes());
        var known = Parents(first, second);
        foreach (var (end, other) in new[] { (second, first), (first, second) })
        {
            var search = PossibleAncestors(end, other).Except(known).ToArray();
            for (int size = 0; size <= Math.Min(search.Length, _voteLimit); size++)
            {
                foreach (var chosen in LaggedTests.Subsets(search, size))
                {
                    var given = chosen.Concat(known).OrderBy(node => node).ToArray();
                    if (_tests.Test(first, second, given).PValue > _level) sets.Add(given);
                }
            }
        }

        _votes.Add((first, second), sets);
        return sets;
    }

    /// <summary>Compares twice the number of sets with <paramref name="node"/> with the number of sets.</summary>
    private static int Vote(HashSet<int[]> sets, int node)
        => sets.Count == 0 ? 0 : (2 * sets.Count(set => node >= 0 && set.Contains(node))).CompareTo(sets.Count);

    private int Moved(int node, int a, int c) => node - Canonical(a, c).Shift;

    private bool InSeparator(int node, int a, int c)
        => Vote(Linked(a, node) && Linked(node, c) && Certain(a, node) && Certain(node, c) ? AllFound(a, c) : Found(a, c),
            Moved(node, a, c)) > 0;

    private bool NotInSeparator(int node, int a, int c) => Vote(AllFound(a, c), Moved(node, a, c)) < 0;

    /// <summary>
    /// Leaves out nodes that aren't known ancestors of a or b while the rest still separates them, the one whose absence leaves the
    /// largest p-value first.
    /// </summary>
    private int[] WeaklyMinimal(int a, int b, int[] separator)
    {
        // The rules are the same at every time, so ancestors are followed beyond the window too.
        var ancestors = new HashSet<int> { a, b };
        var open = new Stack<int>(ancestors);
        while (open.Count > 0)
        {
            int node = open.Pop();
            for (int cause = 0; cause < _variables * ((2 * _maxLag) + 1); cause++)
                if (Directed(cause, node) && ancestors.Add(cause)) open.Push(cause);
        }

        var set = separator;
        while (true)
        {
            var shorter = set.Where(node => !ancestors.Contains(node)).OrderBy(node => node)
                .Select(node => set.Where(other => other != node).ToArray())
                .Select(rest => (Nodes: rest, _tests.Test(a, b, rest).PValue))
                .Where(option => option.PValue > _level).OrderByDescending(option => option.PValue).ToArray();
            if (shorter.Length == 0) return set;
            set = shorter[0].Nodes;
        }
    }

    // ---- The orientation phase -------------------------------------------------------------------------------------------------

    private Action<Proposals>[] FirstRules() => new Action<Proposals>[] { RuleEight, RuleTwo, RuleOne, RuleNine, RuleTen };

    private Action<Proposals>[] AllRules() => new Action<Proposals>[]
    {
        RuleEight, RuleTwo, RuleOne, RuleZeroD, RuleZeroC, RuleThree, RuleFour, RuleNine, RuleTen, RuleZeroB, RuleZeroA
    };

    /// <summary>
    /// Algorithm S4: applies the first rule that changes something and starts again, until none does. A rule makes all its proposals
    /// before any is applied.
    /// </summary>
    private void Orient(Action<Proposals>[] rules, bool laggedOnly)
    {
        UpdateMiddleMarks();
        for (int i = 0; i < rules.Length; i++)
        {
            var proposals = new Proposals(this);
            rules[i](proposals);
            if (!Apply(proposals, laggedOnly)) continue;
            UpdateMiddleMarks();
            i = -1;
        }
    }

    /// <summary>What one rule proposes. A mark is named by the slot whose second node it stands at.</summary>
    private sealed class Proposals
    {
        private readonly LpcmciSearch _owner;

        public Proposals(LpcmciSearch owner) => _owner = owner;

        public HashSet<int> Heads { get; } = new();
        public HashSet<int> Tails { get; } = new();
        public List<(int A, int B, int[] Set)> Removals { get; } = new();

        public void Head(int other, int at) => Heads.Add(_owner.Slot(other, at));

        public void Direct(int from, int to)
        {
            Heads.Add(_owner.Slot(from, to));
            Tails.Add(_owner.Slot(to, from));
        }
    }

    private bool Apply(Proposals proposals, bool laggedOnly)
    {
        bool changed = false;
        foreach (int slot in proposals.Heads.Union(proposals.Tails).ToArray())
        {
            // The middle entry of a pair of variables is lag 0.
            if (laggedOnly && slot % ((2 * _maxLag) + 1) == _maxLag) continue;
            bool head = proposals.Heads.Contains(slot), tail = proposals.Tails.Contains(slot);
            var proposed = head && tail ? EdgeEndpoint.Conflict : head ? EdgeEndpoint.Arrow : EdgeEndpoint.Tail;
            var current = _marks[slot];
            if (current == proposed || current == EdgeEndpoint.Conflict) continue;
            _marks[slot] = current == EdgeEndpoint.Circle ? proposed : EdgeEndpoint.Conflict;
            changed = true;
        }

        var removals = proposals.Removals
            .Select(removal => (removal.A, removal.B, Set: WeaklyMinimal(removal.A, removal.B, removal.Set))).ToArray();
        foreach (var (a, b, set) in removals)
        {
            Remove(a, b, set);
            changed = true;
        }

        if (changed) _votes.Clear();
        return changed;
    }

    /// <summary>
    /// The rules MMR and APR. A head at b says that b is no ancestor of a, so the search among a's ancestors is done; and with a → b
    /// and the search among b's ancestors done, the edge is certain. Also remembers every parent (for algorithm S3).
    /// </summary>
    private void UpdateMiddleMarks()
    {
        bool changed = false;
        for (int slot = 0; slot < _marks.Length; slot++)
        {
            if (_marks[slot] != EdgeEndpoint.Arrow) continue;
            int back = Reverse(slot);
            _searched[back] = true;
            if (_marks[back] != EdgeEndpoint.Tail) continue;
            _wasParent[slot] = true;
            if (!_searched[slot] || _certain[slot]) continue;
            _certain[slot] = _certain[back] = true;
            changed = true;
        }

        if (changed) _votes.Clear();
    }

    /// <summary>All a — b — c with a and c not linked, in both directions, one copy in time each.</summary>
    private IEnumerable<(int A, int B, int C)> UnshieldedTriples(bool everyCopy = false)
    {
        for (int b = 0; b < _nodes; b++)
        {
            var linked = Window.Where(node => Linked(node, b)).ToArray();
            foreach (int a in linked)
                foreach (int c in linked)
                    if (a != c && !Linked(a, c) && (everyCopy || Math.Min(a, Math.Min(b, c)) < _variables)) yield return (a, b, c);
        }
    }

    private void RuleZeroA(Proposals proposals)
    {
        foreach (var (a, b, c) in UnshieldedTriples())
        {
            if (a > c) continue;
            bool first = Certain(a, b) || Dependent(a, b, a, c, proposals);
            bool second = Certain(c, b) || Dependent(c, b, a, c, proposals);
            if (!first || !second || At(a, b) is EdgeEndpoint.Tail or EdgeEndpoint.Conflict
                || At(c, b) is EdgeEndpoint.Tail or EdgeEndpoint.Conflict || !NotInSeparator(b, a, c)) continue;
            proposals.Head(a, b);
            proposals.Head(c, b);
        }
    }

    private void RuleZeroB(Proposals proposals)
    {
        foreach (var (a, b, c) in UnshieldedTriples())
            if (At(a, b) == EdgeEndpoint.Arrow && HalfSearched(b, c) && (Certain(a, b) || Dependent(a, b, a, c, proposals))
                && NotInSeparator(b, a, c))
                proposals.Head(c, b);
    }

    private void RuleZeroC(Proposals proposals)
    {
        foreach (var (a, b, c) in UnshieldedTriples())
            if (Certain(a, b) && HalfSearched(b, c) && NotInSeparator(b, a, c)) proposals.Head(c, b);
    }

    private void RuleZeroD(Proposals proposals)
    {
        foreach (var (a, b, c) in UnshieldedTriples())
        {
            if (!Certain(a, b) || !Certain(b, c) || At(c, b) != EdgeEndpoint.Circle
                || At(a, b) is not (EdgeEndpoint.Circle or EdgeEndpoint.Arrow) || !NotInSeparator(b, a, c)) continue;
            proposals.Head(a, b);
            proposals.Head(c, b);
        }
    }

    /// <summary>b o—⋆ c, not certain, with the search among c's ancestors finished: "!", or the letter of c's end.</summary>
    private bool HalfSearched(int b, int c)
        => At(c, b) == EdgeEndpoint.Circle && At(b, c) != EdgeEndpoint.Conflict && !Certain(b, c) && _searched[Slot(b, c)];

    /// <summary>
    /// Whether x and y stay dependent given each found separating set of a and c with the parents of x and y, without nodes later than
    /// both. If not, their edge is proposed for removal.
    /// </summary>
    private bool Dependent(int x, int y, int a, int c, Proposals proposals)
    {
        int back = Canonical(a, c).Shift, shift = Canonical(x, y).Shift;
        var parents = Parents(x, y);
        bool dependent = true;
        foreach (var set in Found(a, c))
        {
            var given = set.Select(node => node + back).Union(parents)
                .Where(node => node != x && node != y && node >= shift).Select(node => node - shift).ToArray();
            if (_tests.Test(x - shift, y - shift, given).PValue <= _level) continue;
            proposals.Removals.Add((x - shift, y - shift, given));
            dependent = false;
        }

        return dependent;
    }

    private void RuleOne(Proposals proposals)
    {
        foreach (var (a, b, c) in UnshieldedTriples())
            if (At(a, b) == EdgeEndpoint.Arrow && At(c, b) == EdgeEndpoint.Circle && At(b, c) != EdgeEndpoint.Conflict
                && InSeparator(b, a, c))
                proposals.Direct(b, c);
    }

    private void RuleTwo(Proposals proposals)
    {
        foreach (var (a, b, c) in Triangles())
            if (At(a, c) == EdgeEndpoint.Circle && At(c, a) != EdgeEndpoint.Conflict
                && ((Directed(a, b) && At(b, c) == EdgeEndpoint.Arrow) || (At(a, b) == EdgeEndpoint.Arrow && Directed(b, c))))
                proposals.Head(a, c);
    }

    private void RuleEight(Proposals proposals)
    {
        foreach (var (a, b, c) in Triangles())
            if (Directed(a, b) && Directed(b, c) && At(c, a) == EdgeEndpoint.Circle && At(a, c) != EdgeEndpoint.Conflict)
                proposals.Direct(a, c);
    }

    private IEnumerable<(int A, int B, int C)> Triangles()
    {
        for (int b = 0; b < _nodes; b++)
        {
            var linked = Window.Where(node => Linked(node, b)).ToArray();
            foreach (int a in linked)
                foreach (int c in linked)
                    if (Linked(a, c) && Math.Min(a, Math.Min(b, c)) < _variables) yield return (a, b, c);
        }
    }

    private void RuleThree(Proposals proposals)
    {
        foreach (var (a, b, c) in UnshieldedTriples(everyCopy: true))
        {
            if (At(a, b) != EdgeEndpoint.Arrow || At(c, b) != EdgeEndpoint.Arrow) continue;
            foreach (int d in Window)
                if (OpenAt(a, d) && OpenAt(c, d) && OpenAt(d, b) && InSeparator(d, a, c)) proposals.Head(d, b);
        }

        // A circle at the second node, and no conflict at the first.
        bool OpenAt(int other, int at) => At(other, at) == EdgeEndpoint.Circle && At(at, other) != EdgeEndpoint.Conflict;
    }

    /// <summary>
    /// The discriminating path rule: d *→ v1 ↔ ... ↔ a *—* b o—* c, where every node between d and b is a collider and a parent of c, and
    /// d and c are not linked.
    /// </summary>
    private void RuleFour(Proposals proposals)
    {
        for (int c = 0; c < _nodes; c++)
        {
            foreach (int b in Window)
            {
                if (At(c, b) != EdgeEndpoint.Circle || !Certain(b, c)) continue;
                foreach (int a in Window)
                {
                    if (a == c || At(b, a) != EdgeEndpoint.Arrow || !Certain(a, b) || !Directed(a, c)) continue;
                    foreach (int d in PathStarts(a, b, c))
                    {
                        if (InSeparator(b, d, c))
                        {
                            proposals.Direct(b, c);
                        }
                        else if (NotInSeparator(b, d, c))
                        {
                            proposals.Head(a, b);
                            proposals.Head(c, b);
                            proposals.Head(b, c);
                        }
                    }
                }
            }
        }
    }

    private List<int> PathStarts(int a, int b, int c)
    {
        var starts = new List<int>();
        var seen = new HashSet<int> { a, b, c };
        var open = new Queue<int>(new[] { a });
        while (open.Count > 0)
        {
            int node = open.Dequeue();
            foreach (int before in Window)
            {
                if (seen.Contains(before) || At(before, node) != EdgeEndpoint.Arrow || !Certain(before, node)) continue;
                bool linked = Linked(before, c);
                if (linked && !(Directed(before, c) && At(node, before) == EdgeEndpoint.Arrow)) continue;
                seen.Add(before);
                if (linked) open.Enqueue(before);
                else starts.Add(before);
            }
        }

        return starts;
    }

    private void RuleNine(Proposals proposals)
    {
        foreach (var (first, last) in CircleHeadEdges())
            if (Window.Any(second => second != last && !Linked(second, last) && Step(last, first, second)
                && Reaches(new List<int> { first, second }, node => node == last, -1)))
                proposals.Direct(first, last);
    }

    private void RuleTen(Proposals proposals)
    {
        foreach (var (a, d) in CircleHeadEdges())
        {
            var starts = Window.Where(node => node != d && PotentiallyDirected(a, node)
                && Reaches(new List<int> { a, node }, end => Directed(end, d), d)).ToArray();
            if (LaggedTests.Subsets(starts, 2).Any(pair => !Linked(pair[0], pair[1]) && InSeparator(a, pair[0], pair[1])))
                proposals.Direct(a, d);
        }
    }

    private IEnumerable<(int From, int To)> CircleHeadEdges()
    {
        foreach (var (a, b) in AllEdges().ToArray())
        {
            if (At(b, a) == EdgeEndpoint.Circle && At(a, b) == EdgeEndpoint.Arrow) yield return (a, b);
            if (At(a, b) == EdgeEndpoint.Circle && At(b, a) == EdgeEndpoint.Arrow) yield return (b, a);
        }
    }

    /// <summary>
    /// Whether an uncovered potentially directed path may go on from <paramref name="node"/> to <paramref name="next"/>, and the node is
    /// an ancestor of its neighbours on the path or already points on.
    /// </summary>
    private bool Step(int previous, int node, int next)
        => PotentiallyDirected(node, next) && !Linked(previous, next)
            && (Directed(node, next) || InSeparator(node, next, previous));

    private bool Reaches(List<int> path, Func<int, bool> isEnd, int avoid)
    {
        int node = path[path.Count - 1], previous = path[path.Count - 2];
        if (isEnd(node)) return true;
        foreach (int next in Window)
        {
            if (next == avoid || path.Contains(next) || !Step(previous, node, next)) continue;
            path.Add(next);
            bool found = Reaches(path, isEnd, avoid);
            path.RemoveAt(path.Count - 1);
            if (found) return true;
        }

        return false;
    }
}
