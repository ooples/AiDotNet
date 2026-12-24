using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Models.Options;

namespace AiDotNet.CausalDiscovery.ConstraintBased;

/// <summary>
/// FCI (Fast Causal Inference) — constraint-based discovery with latent confounders.
/// </summary>
/// <remarks>
/// <para>
/// FCI extends the PC algorithm to handle latent (unmeasured) variables. It outputs a
/// Partial Ancestral Graph (PAG) which uses different edge marks (→, ←→, o→) to indicate
/// whether edges are definitely directed, bidirected (due to a latent common cause), or uncertain.
/// </para>
/// <para>
/// The steps are the order-independent adjacency search of PC, the orientation of colliders, a second search for
/// separating sets among the variables on possibly d-connecting paths (Possible-D-SEP), and the ten orientation rules
/// of Zhang (2008), which find every mark that the independences determine. An arrowhead at x means that x is not a
/// cause of the other variable, a tail that it is one (or, for x — y, that there is selection bias), and a circle
/// that the data cannot tell. The defaults are those of <c>causallearn.search.ConstraintBased.FCI.fci</c>.
/// </para>
/// <para>
/// causal-learn 0.1.4.8 can give a different graph. It skips the first candidate set of every size in the
/// Possible-D-SEP search, applies R4 only after R1 to R3 changed something, and accepts paths in R5 and R10 that are not
/// uncovered. The graphs can also differ when the independence tests of a small sample contradict each other, because
/// the marks then depend on the order in which the rules are applied.
/// </para>
/// <para>
/// <b>For Beginners:</b> Sometimes two variables appear related not because one causes the other,
/// but because a hidden third variable causes both. FCI can detect this pattern.
/// </para>
/// <para>
/// References: Spirtes, Glymour, and Scheines (2000), "Causation, Prediction, and Search"; Zhang (2008), "On the
/// completeness of orientation rules for causal discovery in the presence of latent confounders and selection bias".
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelDomain(ModelDomain.Causal)]
[ModelCategory(ModelCategory.CausalModel)]
[ModelCategory(ModelCategory.Statistical)]
[ModelTask(ModelTask.CausalInference)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Matrix<>), typeof(Matrix<>))]
[ResearchPaper("Causation, Prediction, and Search", "https://doi.org/10.7551/mitpress/1754.001.0001", Year = 2000, Authors = "Peter Spirtes, Clark Glymour, Richard Scheines")]
public class FCIAlgorithm<T> : ConstraintBasedBase<T>
{
    /// <inheritdoc/>
    public override string Name => "FCI";

    /// <inheritdoc/>
    public override bool SupportsLatentConfounders => true;

    /// <inheritdoc/>
    public override bool SupportsNonlinear => false;

    private readonly int _maxPathLength = int.MaxValue;
    private readonly bool _orderIndependent;
    private readonly bool _allowHiddenCauses;

    private protected override MethodSpecificOptions HonouredOptions
        => MethodSpecificOptions.MaxPathLength | MethodSpecificOptions.RequiredEdges
            | MethodSpecificOptions.ForbiddenEdges | MethodSpecificOptions.IndependenceTest
            | MethodSpecificOptions.OrderIndependentOrientation | MethodSpecificOptions.ForbiddenEdgesAllowHiddenCauses;

    /// <summary>Initializes the FCI algorithm with optional configuration.</summary>
    /// <param name="options">
    /// <see cref="CausalDiscoveryOptions.SignificanceLevel"/> (default 0.05),
    /// <see cref="CausalDiscoveryOptions.MaxConditioningSetSize"/> (default: no limit; applies to both searches),
    /// <see cref="CausalDiscoveryOptions.MaxPathLength"/> (default: no limit; the longest discriminating path, in edges,
    /// that rule R4 uses), <see cref="CausalDiscoveryOptions.IndependenceTest"/> (default: Fisher's z-test),
    /// <see cref="CausalDiscoveryOptions.RequiredEdges"/> and <see cref="CausalDiscoveryOptions.ForbiddenEdges"/> (none)
    /// are used, and <see cref="CausalDiscoveryOptions.OrderIndependentOrientation"/> and
    /// <see cref="CausalDiscoveryOptions.ForbiddenEdgesAllowHiddenCauses"/> (both false).
    /// </param>
    public FCIAlgorithm(CausalDiscoveryOptions? options = null)
    {
        MaxConditioningSetSize = int.MaxValue;
        ApplyConstraintOptions(options);
        if (options?.MaxPathLength is int length)
        {
            if (length < 0) throw new ArgumentOutOfRangeException(nameof(options), "MaxPathLength must not be negative.");
            _maxPathLength = length;
        }

        _orderIndependent = options?.OrderIndependentOrientation ?? false;
        _allowHiddenCauses = options?.ForbiddenEdgesAllowHiddenCauses ?? false;
    }

    /// <inheritdoc/>
    protected override Matrix<T> DiscoverStructureCore(Matrix<T> data)
    {
        var statistics = StatisticsOf(data);
        var test = IndependenceTestOf(data);
        var (adjacent, separators) = StableSkeleton(test);

        int d = data.Columns;
        var marks = new EdgeEndpoint[d, d];
        for (int i = 0; i < d; i++)
            for (int j = 0; j < d; j++)
                if (adjacent[i, j]) marks[i, j] = EdgeEndpoint.Circle;

        var pag = new Pag(marks, separators, test, Knowledge, Alpha, MaxConditioningSetSize, _maxPathLength,
            _orderIndependent, _allowHiddenCauses);
        pag.OrientColliders();
        pag.RemoveEdgesByPossibleDSep();
        pag.OrientColliders();
        pag.ApplyRules();

        DiscoveredEdgeMarks = marks;
        return StructuralWeights(statistics, marks);
    }

    /// <summary>
    /// A partial ancestral graph under construction. <c>marks[i, j]</c> is the mark at the j end of the edge between
    /// i and j, or None when they are not adjacent.
    /// </summary>
    internal sealed class Pag
    {
        private readonly EdgeEndpoint[,] _marks;
        private readonly Dictionary<(int, int), HashSet<int>> _separators;
        private readonly IIndependenceTest _test;
        private readonly EdgeKnowledge _knowledge;
        private readonly double _alpha;
        private readonly int _maxConditioningSetSize;
        private readonly int _maxPathLength;
        private readonly bool _orderIndependent;
        private readonly bool _allowHiddenCauses;
        private readonly List<(int From, int At, EdgeEndpoint Mark)> _pending = new();
        private readonly int _count;

        public Pag(EdgeEndpoint[,] marks, Dictionary<(int, int), HashSet<int>> separators, IIndependenceTest test,
            EdgeKnowledge knowledge, double alpha, int maxConditioningSetSize, int maxPathLength,
            bool orderIndependent, bool allowHiddenCauses)
        {
            _orderIndependent = orderIndependent;
            _allowHiddenCauses = allowHiddenCauses;
            _marks = marks;
            _separators = separators;
            _test = test;
            _knowledge = knowledge;
            _alpha = alpha;
            _maxConditioningSetSize = maxConditioningSetSize;
            _maxPathLength = maxPathLength;
            _count = marks.GetLength(0);
        }

        private bool Adjacent(int i, int j) => _marks[i, j] != EdgeEndpoint.None;

        private bool Arrow(int from, int at) => _marks[from, at] == EdgeEndpoint.Arrow;

        private bool Tail(int from, int at) => _marks[from, at] == EdgeEndpoint.Tail;

        private bool Circle(int from, int at) => _marks[from, at] == EdgeEndpoint.Circle;

        /// <summary>Whether i -> j.</summary>
        private bool Parent(int i, int j) => Arrow(i, j) && Tail(j, i);

        private HashSet<int> Separator(int i, int j) => _separators[i < j ? (i, j) : (j, i)];

        private bool Independent(int i, int j, int[] given)
            => _test.PValue(i, j, given, given.Length) > _alpha;

        /// <summary>
        /// R0: resets every mark to a circle, marks the edges with a forbidden direction, then puts
        /// arrowheads at y for every x *-* y *-* z in which x and z are not adjacent and were separated without y.
        /// </summary>
        public void OrientColliders()
        {
            for (int i = 0; i < _count; i++)
                for (int j = 0; j < _count; j++)
                    if (Adjacent(i, j)) _marks[i, j] = EdgeEndpoint.Circle;

            for (int i = 0; i < _count; i++)
            {
                for (int j = 0; j < _count; j++)
                {
                    if (!Adjacent(i, j) || !_knowledge.Forbids(j, i)) continue;
                    _marks[i, j] = EdgeEndpoint.Arrow;
                    if (!_allowHiddenCauses || _knowledge.Requires(i, j)) _marks[j, i] = EdgeEndpoint.Tail;
                }
            }

            for (int y = 0; y < _count; y++)
            {
                for (int x = 0; x < _count; x++)
                {
                    if (!Adjacent(x, y)) continue;
                    for (int z = x + 1; z < _count; z++)
                    {
                        if (z == y || !Adjacent(z, y) || Adjacent(x, z) || Separator(x, z).Contains(y)) continue;
                        if (Tail(x, y) || Tail(z, y)) continue; // known to cause x or z
                        _marks[x, y] = EdgeEndpoint.Arrow;
                        _marks[z, y] = EdgeEndpoint.Arrow;
                    }
                }
            }
        }

        /// <summary>
        /// Removes the edge a - b when a subset of Possible-D-SEP(a, b) or Possible-D-SEP(b, a) separates them.
        /// Subsets of the neighbours of a or of b were tested by the adjacency search.
        /// </summary>
        public void RemoveEdgesByPossibleDSep()
        {
            if (_orderIndependent)
            {
                RemoveEdgesTogether();
                return;
            }

            for (int a = 0; a < _count; a++)
                for (int b = a + 1; b < _count; b++)
                    if (Adjacent(a, b) && (Separate(a, b, PossibleDSep(a, b)) || Separate(a, b, PossibleDSep(b, a))))
                    {
                        _marks[a, b] = EdgeEndpoint.None;
                        _marks[b, a] = EdgeEndpoint.None;
                    }
        }

        /// <summary>
        /// <see cref="RemoveEdgesByPossibleDSep"/> without an effect of the order: edges are removed after all tests, and
        /// the separating set is the union of all separating sets of the smallest size.
        /// </summary>
        private void RemoveEdgesTogether()
        {
            var separated = new List<(int A, int B, HashSet<int> Separator)>();
            for (int a = 0; a < _count; a++)
            {
                for (int b = a + 1; b < _count; b++)
                {
                    if (!Adjacent(a, b)) continue;
                    var pools = new[] { PossibleDSep(a, b), PossibleDSep(b, a) };
                    int largest = Math.Min(_maxConditioningSetSize, Math.Max(pools[0].Length, pools[1].Length));
                    var separator = new HashSet<int>();
                    for (int size = 2; size <= largest && separator.Count == 0; size++)
                    {
                        foreach (var pool in pools)
                        {
                            foreach (int[] subset in Subsets(pool.Length, size))
                            {
                                var given = subset.Select(index => pool[index]).ToArray();
                                if (given.All(v => Adjacent(a, v)) || given.All(v => Adjacent(b, v))) continue;
                                if (Independent(a, b, given)) separator.UnionWith(given);
                            }
                        }
                    }

                    if (separator.Count > 0) separated.Add((a, b, separator));
                }
            }

            foreach (var (a, b, separator) in separated)
            {
                _marks[a, b] = EdgeEndpoint.None;
                _marks[b, a] = EdgeEndpoint.None;
                _separators[(a, b)] = separator;
            }
        }

        private bool Separate(int a, int b, int[] candidates)
        {
            for (int size = 2; size <= Math.Min(candidates.Length, _maxConditioningSetSize); size++)
            {
                foreach (int[] subset in Subsets(candidates.Length, size))
                {
                    var given = subset.Select(index => candidates[index]).ToArray();
                    if (given.All(v => Adjacent(a, v)) || given.All(v => Adjacent(b, v))) continue;
                    if (!Independent(a, b, given)) continue;
                    _separators[(a, b)] = new HashSet<int>(given);
                    return true;
                }
            }

            return false;
        }

        /// <summary>
        /// The variables that can be reached from x on a path on which every inner variable is a collider or closes a
        /// triangle, restricted to possible ancestors of x or of the variable itself as in Tetrad and causal-learn;
        /// without x and y, in descending order. causal-learn checks the restriction when it reaches a variable, before all
        /// paths are known; an order-independent result checks it at the end.
        /// </summary>
        private int[] PossibleDSep(int x, int y)
        {
            var result = new HashSet<int>();
            var visited = new HashSet<(int, int)>();
            var queue = new Queue<(int From, int To)>();
            var previous = new HashSet<int>[_count];
            for (int v = 0; v < _count; v++) previous[v] = new HashSet<int>();

            for (int b = 0; b < _count; b++)
            {
                if (b == y || !Adjacent(x, b)) continue;
                queue.Enqueue((x, b));
                visited.Add((x, b));
                previous[x].Add(b);
                result.Add(b);
            }

            bool Belongs(int v)
                => previous[v].Any(r => r != v && r != x && (PossibleAncestor(r, x) || PossibleAncestor(r, v)));

            var reached = new HashSet<int>();
            while (queue.Count > 0)
            {
                var (a, b) = queue.Dequeue();
                if (_orderIndependent) reached.Add(b);
                else if (Belongs(b)) result.Add(b);

                for (int c = 0; c < _count; c++)
                {
                    if (c == a || c == x || c == y || !Adjacent(b, c)) continue;
                    previous[c].Add(b);
                    // Continue along the actual edge b-c. A triangle also permits the shortcut a-c.
                    bool triangle = Adjacent(a, c);
                    if ((triangle || (Arrow(a, b) && Arrow(c, b))) && visited.Add((b, c))) queue.Enqueue((b, c));
                    if (triangle && visited.Add((a, c))) queue.Enqueue((a, c));
                }
            }

            result.UnionWith(reached.Where(Belongs));
            result.Remove(x);
            result.Remove(y);
            return result.OrderByDescending(v => v).ToArray();
        }

        /// <summary>Whether a path leads from <paramref name="from"/> to <paramref name="to"/> on which no edge has an
        /// arrowhead at its first variable.</summary>
        private bool PossibleAncestor(int from, int to)
        {
            var seen = new bool[_count];
            var queue = new Queue<int>();
            queue.Enqueue(from);
            while (queue.Count > 0)
            {
                int u = queue.Dequeue();
                for (int v = 0; v < _count; v++)
                {
                    if (seen[v] || !Adjacent(u, v) || Arrow(v, u)) continue;
                    if (v == to) return true;
                    seen[v] = true;
                    queue.Enqueue(v);
                }
            }

            return false;
        }

        /// <summary>Applies Zhang's rules R1 to R10 until no mark changes.</summary>
        public void ApplyRules()
        {
            bool changed = true;
            while (changed)
            {
                changed = Commit(ApplyR1());
                changed |= Commit(ApplyR2());
                changed |= Commit(ApplyR3());
                changed |= Commit(_orderIndependent ? CollectR4() : ApplyR4());
                changed |= Commit(ApplyR5());
                changed |= Commit(ApplyR6AndR7());
                changed |= Commit(ApplyR8ToR10());
            }
        }

        /// <summary>Sets a mark, or, for an order-independent result, notes it until the rule has seen every edge.</summary>
        private void Mark(int from, int at, EdgeEndpoint mark)
        {
            if (_orderIndependent) _pending.Add((from, at, mark));
            else _marks[from, at] = mark;
        }

        /// <summary>
        /// Sets the noted marks, where a circle is left, with arrowheads before tails. Returns whether the rule changed the
        /// graph.
        /// </summary>
        private bool Commit(bool changed)
        {
            if (!_orderIndependent) return changed;
            changed = false;
            foreach (var kind in new[] { EdgeEndpoint.Arrow, EdgeEndpoint.Tail })
            {
                foreach (var (from, at, mark) in _pending)
                {
                    if (mark != kind || !Circle(from, at)) continue;
                    _marks[from, at] = mark;
                    changed = true;
                }
            }

            _pending.Clear();
            return changed;
        }

        /// <summary>R1: a *-> b o-* c with a and c not adjacent gives b -> c.</summary>
        private bool ApplyR1()
        {
            bool changed = false;
            for (int b = 0; b < _count; b++)
            {
                for (int a = 0; a < _count; a++)
                {
                    if (!Arrow(a, b)) continue;
                    for (int c = 0; c < _count; c++)
                    {
                        if (c == a || !Circle(c, b) || Tail(b, c) || Adjacent(a, c)) continue;
                        Mark(c, b, EdgeEndpoint.Tail);
                        Mark(b, c, EdgeEndpoint.Arrow);
                        changed = true;
                    }
                }
            }

            return changed;
        }

        /// <summary>R2: a -> b *-> c or a *-> b -> c with a *-o c gives a *-> c.</summary>
        private bool ApplyR2()
        {
            bool changed = false;
            for (int a = 0; a < _count; a++)
            {
                for (int c = 0; c < _count; c++)
                {
                    if (!Circle(a, c)) continue;
                    for (int b = 0; b < _count; b++)
                    {
                        if (!Arrow(a, b) || !Arrow(b, c) || (!Tail(b, a) && !Tail(c, b))) continue;
                        Mark(a, c, EdgeEndpoint.Arrow);
                        changed = true;
                        break;
                    }
                }
            }

            return changed;
        }

        /// <summary>
        /// R3: a *-> b &lt;-* c and a *-o t o-* c with a and c not adjacent and t *-o b gives t *-> b.
        /// </summary>
        private bool ApplyR3()
        {
            bool changed = false;
            for (int t = 0; t < _count; t++)
            {
                for (int b = 0; b < _count; b++)
                {
                    for (int a = 0; a < _count && Circle(t, b); a++)
                    {
                        if (!Arrow(a, b) || !Circle(a, t)) continue;
                        for (int c = a + 1; c < _count; c++)
                        {
                            if (!Arrow(c, b) || !Circle(c, t) || Adjacent(a, c) || !Separator(a, c).Contains(t)) continue;
                            Mark(t, b, EdgeEndpoint.Arrow);
                            changed = true;
                            break;
                        }
                    }
                }
            }

            return changed;
        }

        /// <summary>R4: orients b o-* c at the end of a discriminating path for b.</summary>
        private bool ApplyR4()
        {
            bool changed = false;
            for (int b = 0; b < _count; b++)
            {
                for (int c = 0; c < _count; c++)
                {
                    for (int a = 0; a < _count && Circle(c, b) && Arrow(b, c); a++)
                        if (Arrow(b, a) && Parent(a, c)) changed |= OrientDiscriminatingPath(a, b, c);
                }
            }

            return changed;
        }

        /// <summary>
        /// R4 for an order-independent result: every shortest discriminating path for b counts, and the set that separates
        /// its first variable from c decides, as Zhang (2008) defines the rule.
        /// </summary>
        private bool CollectR4()
        {
            for (int b = 0; b < _count; b++)
            {
                for (int c = 0; c < _count; c++)
                {
                    if (!Circle(c, b) || !Arrow(b, c)) continue;
                    for (int a = 0; a < _count; a++)
                    {
                        if (!Arrow(b, a) || !Parent(a, c)) continue;
                        foreach (int x in StartsOfShortestPaths(a, b, c))
                        {
                            if (Separator(x, c).Contains(b))
                            {
                                Mark(c, b, EdgeEndpoint.Tail);
                            }
                            else if (!Tail(a, b))
                            {
                                Mark(a, b, EdgeEndpoint.Arrow);
                                Mark(c, b, EdgeEndpoint.Arrow);
                            }
                        }
                    }
                }
            }

            return false;
        }

        /// <summary>The first variables of the shortest discriminating paths for b that end in a, b, c.</summary>
        private HashSet<int> StartsOfShortestPaths(int a, int b, int c)
        {
            var starts = new HashSet<int>();
            var visited = new HashSet<int> { a };
            var level = new HashSet<(int Node, int Next)> { (a, b) };
            for (int length = 3; length <= _maxPathLength && level.Count > 0 && starts.Count == 0; length++)
            {
                var further = new HashSet<(int Node, int Next)>();
                foreach (var (t, next) in level)
                {
                    if (!Arrow(next, t)) continue;
                    for (int x = 0; x < _count; x++)
                    {
                        if (x == a || x == b || x == c || !Arrow(x, t)) continue;
                        if (!Adjacent(x, c)) starts.Add(x);
                        else if (Parent(x, c) && !visited.Contains(x)) further.Add((x, t));
                    }
                }

                foreach (var (x, _) in further) visited.Add(x);
                level = further;
            }

            return starts;
        }

        /// <summary>
        /// Searches backwards from a for a path x *-> ... &lt;-> a &lt;-* b on which every variable between x and b is a
        /// collider and a parent of c, and x is not adjacent to c. If b belongs to the set that separates x and c,
        /// then b -> c, otherwise a &lt;-> b &lt;-> c. As in causal-learn, the variables of the path with and without b are
        /// tested first, and the separating set found earlier decides only when neither separates x and c.
        /// </summary>
        private bool OrientDiscriminatingPath(int a, int b, int c)
        {
            var next = new Dictionary<int, int> { [a] = b };
            var visited = new HashSet<int> { a, b };
            var stepsToA = new Dictionary<int, int> { [a] = 0 };
            var queue = new Queue<int>();
            queue.Enqueue(a);
            while (queue.Count > 0)
            {
                int t = queue.Dequeue();

                // A path over x and t has the edges x - t, t ... a, a - b and b - c. Paths come in order of length.
                if (stepsToA[t] + 3 > _maxPathLength) return false;
                if (!Arrow(next[t], t)) continue;
                for (int x = 0; x < _count; x++)
                {
                    if (x == c || visited.Contains(x) || !Arrow(x, t)) continue;
                    next[x] = t;
                    if (!Adjacent(x, c))
                    {
                        var path = new List<int>();
                        for (int v = t; v != b; v = next[v]) path.Add(v);
                        var withoutB = path.ToArray();
                        path.Add(b);

                        bool nonCollider = Independent(x, c, path.ToArray())
                            || (!Independent(x, c, withoutB) && Separator(x, c).Contains(b));
                        if (nonCollider)
                        {
                            Mark(c, b, EdgeEndpoint.Tail);
                        }
                        else if (Tail(a, b))
                        {
                            return false;
                        }
                        else
                        {
                            Mark(a, b, EdgeEndpoint.Arrow);
                            Mark(c, b, EdgeEndpoint.Arrow);
                        }

                        return true;
                    }

                    if (!Parent(x, c)) continue;
                    visited.Add(x);
                    stepsToA[x] = stepsToA[t] + 1;
                    queue.Enqueue(x);
                }
            }

            return false;
        }

        /// <summary>
        /// R5: a o-o b together with an uncovered path a o-o c o-o ... o-o e o-o b, in which a is not adjacent to e
        /// nor b to c, makes every edge of the cycle undirected.
        /// </summary>
        private bool ApplyR5()
        {
            bool changed = false;
            for (int a = 0; a < _count; a++)
            {
                for (int b = a + 1; b < _count; b++)
                {
                    for (int c = 0; c < _count && CircleEdge(a, b); c++)
                    {
                        if (c == b || !CircleEdge(a, c) || Adjacent(b, c)) continue;
                        var path = new List<int> { a, c };
                        if (!ExtendUncovered(path, b, CircleEdge, true)) continue;

                        // Every edge of the cycle gets its turn as a o-o b, so an order-independent result marks only that
                        // one: which cycle was found first doesn't matter then.
                        for (int k = _orderIndependent ? path.Count - 1 : 0; k < path.Count; k++)
                        {
                            int u = path[k], v = path[(k + 1) % path.Count];
                            Mark(u, v, EdgeEndpoint.Tail);
                            Mark(v, u, EdgeEndpoint.Tail);
                        }

                        changed = true;
                    }
                }
            }

            return changed;
        }

        private bool CircleEdge(int u, int v) => Circle(u, v) && Circle(v, u);

        /// <summary>Whether u *-* v may be u -> v: no arrowhead at u and no tail at v.</summary>
        private bool PossiblyDirected(int u, int v) => Adjacent(u, v) && !Arrow(v, u) && !Tail(u, v);

        /// <summary>
        /// Extends <paramref name="path"/>, by depth-first search, to an uncovered path (no two variables two steps
        /// apart are adjacent) that ends in <paramref name="target"/> and uses only allowed steps. With
        /// <paramref name="closing"/> the path must also stay uncovered when its two ends are joined. The path is
        /// unchanged when there is none.
        /// </summary>
        private bool ExtendUncovered(List<int> path, int target, Func<int, int, bool> allowed, bool closing)
        {
            int last = path[path.Count - 1];
            if (last == target) return true;
            for (int v = 0; v < _count; v++)
            {
                if (path.Contains(v) || !allowed(last, v) || Adjacent(path[path.Count - 2], v)) continue;
                if (closing && v == target && Adjacent(path[0], last)) continue;
                path.Add(v);
                if (ExtendUncovered(path, target, allowed, closing)) return true;
                path.RemoveAt(path.Count - 1);
            }

            return false;
        }

        /// <summary>
        /// R6: a — b o-* c gives a tail at b. R7: a -o b o-* c with a and c not adjacent gives a tail at b.
        /// </summary>
        private bool ApplyR6AndR7()
        {
            bool changed = false;
            for (int b = 0; b < _count; b++)
            {
                for (int c = 0; c < _count; c++)
                {
                    for (int a = 0; a < _count && Circle(c, b); a++)
                    {
                        if (a == c || !Tail(b, a)) continue;
                        if (!Tail(a, b) && (!Circle(a, b) || Adjacent(a, c))) continue;
                        Mark(c, b, EdgeEndpoint.Tail);
                        changed = true;
                    }
                }
            }

            return changed;
        }

        /// <summary>
        /// R8 to R10 turn a o-> c into a -> c: R8 when a -> b -> c or a -o b -> c; R9 when an uncovered possibly
        /// directed path leads from a to c whose second variable is not adjacent to c; R10 when b -> c &lt;- e and
        /// uncovered possibly directed paths lead from a to b and from a to e whose second variables differ and are
        /// not adjacent.
        /// </summary>
        private bool ApplyR8ToR10()
        {
            bool changed = false;
            for (int a = 0; a < _count; a++)
            {
                for (int c = 0; c < _count; c++)
                {
                    if (!Arrow(a, c) || !Circle(c, a)) continue;
                    if (!R8Holds(a, c) && !R9Holds(a, c) && !R10Holds(a, c)) continue;
                    Mark(c, a, EdgeEndpoint.Tail);
                    changed = true;
                }
            }

            return changed;
        }

        private bool R8Holds(int a, int c)
        {
            for (int b = 0; b < _count; b++)
                if (Tail(b, a) && (Arrow(a, b) || Circle(a, b)) && Parent(b, c)) return true;
            return false;
        }

        private bool R9Holds(int a, int c)
        {
            for (int b = 0; b < _count; b++)
            {
                if (b == c || !PossiblyDirected(a, b) || Adjacent(b, c)) continue;
                if (ExtendUncovered(new List<int> { a, b }, c, PossiblyDirected, false)) return true;
            }

            return false;
        }

        private bool R10Holds(int a, int c)
        {
            // For every parent of c, the second variables of the uncovered possibly directed paths from a to it.
            var starts = new List<List<int>>();
            for (int b = 0; b < _count; b++)
            {
                if (b == a || !Parent(b, c)) continue;
                var seconds = new List<int>();
                for (int u = 0; u < _count; u++)
                {
                    if (u != c && PossiblyDirected(a, u)
                        && ExtendUncovered(new List<int> { a, u }, b, PossiblyDirected, false))
                    {
                        seconds.Add(u);
                    }
                }

                foreach (var earlier in starts)
                    foreach (int u in earlier)
                        if (seconds.Any(v => v != u && !Adjacent(u, v))) return true;
                starts.Add(seconds);
            }

            return false;
        }
    }
}
