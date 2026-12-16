using AiDotNet.Enums;
using AiDotNet.Helpers;

namespace AiDotNet.CausalDiscovery.ScoreBased;

/// <summary>
/// Base class for score-based causal discovery algorithms (GES, FGES, Hill Climbing, Tabu, etc.).
/// </summary>
/// <remarks>
/// <para>
/// Score-based methods search over the space of DAGs by evaluating each candidate graph
/// using a scoring criterion (typically BIC or BDeu). They use search strategies like
/// greedy equivalence search, hill climbing, or tabu search to find high-scoring graphs.
/// </para>
/// <para>
/// <b>For Beginners:</b> Score-based methods give each possible causal graph a "grade"
/// (score) based on how well it explains the data. They then search for the graph
/// with the best grade. Higher scores mean the graph fits the data better while
/// remaining simple (not too many edges).
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
public abstract class ScoreBasedBase<T> : CausalDiscoveryBase<T>
{
    /// <inheritdoc/>
    public override CausalDiscoveryCategory Category => CausalDiscoveryCategory.ScoreBasedSearch;

    /// <summary>
    /// Two-way weights in this family's output are undirected edges: the skeleton or CPDAG edges whose
    /// direction the data do not identify.
    /// </summary>
    private protected override bool TwoWayWeightsAreUndirected => true;

    /// <summary>
    /// BIC penalty discount factor. Higher values favor sparser graphs.
    /// </summary>
    protected double PenaltyDiscount { get; set; } = 1.0;

    /// <summary>
    /// Maximum number of parents per node.
    /// </summary>
    protected int MaxParents { get; set; } = int.MaxValue;

    /// <summary>
    /// Applies options from CausalDiscoveryOptions.
    /// </summary>
    protected void ApplyScoreOptions(Models.Options.CausalDiscoveryOptions? options)
    {
        if (options == null) return;
        if (options.SparsityPenalty.HasValue) PenaltyDiscount = Math.Max(0, options.SparsityPenalty.Value);
        if (options.MaxParents.HasValue) MaxParents = Math.Max(1, options.MaxParents.Value);
        if (options.MaxIterations.HasValue) MaxIterations = Math.Max(1, options.MaxIterations.Value);
    }

    /// <summary>
    /// Maximum number of search iterations.
    /// </summary>
    protected int MaxIterations { get; set; } = 1000;

    /// <summary>
    /// Computes the BIC score for a variable given its parents.
    /// BIC = -n * log(RSS/n) - penalty * (k+1) * log(n)
    /// </summary>
    protected double ComputeBIC(Matrix<T> data, int target, HashSet<int> parents)
    {
        int n = data.Rows;
        int k = parents.Count;

        // No parents: the RSS about the mean, one parameter; otherwise k slopes + 1 intercept.
        T rss = k == 0
            ? CausalTensorHelpers.CenteredSumOfSquares(data, target)
            : CausalTensorHelpers.CenteredOlsRss(data, target, parents.ToList(), 1e-6);
        T fit = NumOps.Multiply(NumOps.FromDouble(-n),
            NumOps.Log(NumOps.Add(NumOps.Divide(rss, NumOps.FromDouble(n)), NumOps.FromDouble(1e-10))));
        return NumOps.ToDouble(NumOps.Subtract(fit, NumOps.FromDouble(PenaltyDiscount * (k + 1) * Math.Log(n))));
    }

    /// <summary>
    /// The [d x d] adjacency with weight max(|corr(from, to)|, <paramref name="minimumWeight"/>) on every
    /// edge from -> to with from in <paramref name="parentSets"/>[to], and 0 elsewhere, computed in T.
    /// </summary>
    private protected Matrix<T> CorrelationWeightedAdjacency(Matrix<T> data, HashSet<int>[] parentSets,
        double minimumWeight)
    {
        int d = data.Columns;
        var correlations = new Dictionary<int, T>();
        for (int to = 0; to < d; to++)
            foreach (int from in parentSets[to])
                correlations[from * d + to] = CausalTensorHelpers.PearsonCorrelation(data, from, to);

        if (correlations.Count == 0)
            return new Matrix<T>(d, d);

        var raw = Tensor<T>.FromMatrix(CausalTensorHelpers.FromValues(d, d, correlations));
        var selected = Tensor<T>.FromMatrix(CausalTensorHelpers.KeepPositions(Engine.TensorOnesLike(raw), correlations.Keys));
        var weighted = Engine.TensorMax(Engine.TensorAbs(raw), NumOps.FromDouble(minimumWeight));
        return Engine.TensorWhere(selected, weighted, Engine.TensorZerosLike(raw)).ToMatrix();
    }

    /// <summary>
    /// Computes the absolute Pearson correlation between two columns of data.
    /// </summary>
    protected double ComputeAbsCorrelation(Matrix<T> data, int col1, int col2)
    {
        return Math.Abs(NumOps.ToDouble(CausalTensorHelpers.PearsonCorrelation(data, col1, col2)));
    }

    /// <summary>
    /// Greedy Equivalence Search (Chickering 2002) over completed partially directed acyclic graphs
    /// (CPDAGs), with the local score <paramref name="localScore"/>(node, parents) (larger is better).
    /// </summary>
    /// <returns>
    /// The CPDAG as incoming-neighbour sets: <c>i</c> is in <c>result[j]</c> when the class has the edge
    /// i -&gt; j or the undirected edge i — j (an undirected edge therefore appears in both directions).
    /// </returns>
    /// <remarks>
    /// <para>
    /// The forward phase repeatedly applies the score-maximizing Insert(X, Y, T) operator: X and Y are
    /// non-adjacent, T is a subset of the neighbours of Y not adjacent to X, NA_{Y,X} ∪ T is a clique and
    /// every semi-directed path from Y to X passes through NA_{Y,X} ∪ T, with
    /// NA_{Y,X} = Ne(Y) ∩ Adj(X). Its gain is s(Y, NA ∪ T ∪ Pa(Y) ∪ {X}) - s(Y, NA ∪ T ∪ Pa(Y)).
    /// The backward phase applies Delete(X, Y, H): X and Y adjacent, H a subset of NA_{Y,X} such that
    /// NA_{Y,X} \ H is a clique, with gain s(Y, (NA \ H) ∪ Pa(Y) \ {X}) - s(Y, (NA \ H) ∪ Pa(Y) ∪ {X}).
    /// After every operator the graph is completed back to a CPDAG (consistent extension, then the
    /// v-structures of that DAG plus Meek's rules), so edge orientations are never locked in by the
    /// order in which edges were added.
    /// </para>
    /// <para>
    /// Both GES and FGES call this; FGES passes a memoizing <paramref name="localScore"/>.
    /// </para>
    /// </remarks>
    private protected HashSet<int>[] GreedyEquivalenceSearch(int d, Func<int, HashSet<int>, double> localScore)
    {
        // g[i, j] && !g[j, i]: i -> j;  g[i, j] && g[j, i]: i — j.
        var g = new bool[d, d];
        const double minimumGain = 1e-9;

        // Forward phase: Insert operators.
        for (int iteration = 0; iteration < MaxIterations; iteration++)
        {
            double bestGain = minimumGain;
            int bestX = -1, bestY = -1;
            List<int>? bestT = null;

            for (int y = 0; y < d; y++)
            {
                var parentsY = Parents(g, d, y);
                var neighboursY = Neighbours(g, d, y);
                for (int x = 0; x < d; x++)
                {
                    if (x == y || Adjacent(g, x, y)) continue;

                    var na = neighboursY.Where(z => Adjacent(g, z, x)).ToList();
                    if (!IsClique(g, na)) continue;
                    var tCandidates = neighboursY.Where(z => !Adjacent(g, z, x)).ToList();
                    // Every T that keeps NA ∪ T a clique and Pa(Y) ∪ NA ∪ T ∪ {X} within MaxParents.
                    long budget = (long)MaxParents - parentsY.Count - na.Count - 1;
                    if (budget < 0) continue;
                    foreach (var t in CliqueExtensions(g, na, tCandidates, budget))
                    {
                        var naT = new List<int>(na);
                        naT.AddRange(t);
                        if (HasSemiDirectedPathAvoiding(g, d, y, x, naT)) continue;

                        var without = new HashSet<int>(parentsY);
                        without.UnionWith(naT);
                        var with = new HashSet<int>(without) { x };
                        double gain = localScore(y, with) - localScore(y, without);
                        if (gain > bestGain)
                        {
                            bestGain = gain;
                            bestX = x;
                            bestY = y;
                            bestT = t;
                        }
                    }
                }
            }

            if (bestX < 0 || bestT is null) break;

            g[bestX, bestY] = true;
            foreach (int t in bestT)
                g[bestY, t] = false; // t — Y becomes t -> Y
            g = CompleteToCpdag(g, d);
        }

        // Backward phase: Delete operators.
        for (int iteration = 0; iteration < MaxIterations; iteration++)
        {
            double bestGain = minimumGain;
            int bestX = -1, bestY = -1;
            List<int>? bestH = null;

            for (int y = 0; y < d; y++)
            {
                var parentsY = Parents(g, d, y);
                var neighboursY = Neighbours(g, d, y);
                for (int x = 0; x < d; x++)
                {
                    // X -> Y or X — Y.
                    if (x == y || !g[x, y]) continue;

                    var na = neighboursY.Where(z => z != x && Adjacent(g, z, x)).ToList();
                    // H = NA \ retained for every retained subset of NA that is a clique.
                    foreach (var rest in CliqueExtensions(g, new List<int>(), na, long.MaxValue))
                    {
                        var h = na.Where(z => !rest.Contains(z)).ToList();

                        var without = new HashSet<int>(parentsY);
                        without.UnionWith(rest);
                        without.Remove(x);
                        var with = new HashSet<int>(without) { x };
                        double gain = localScore(y, without) - localScore(y, with);
                        if (gain > bestGain)
                        {
                            bestGain = gain;
                            bestX = x;
                            bestY = y;
                            bestH = h;
                        }
                    }
                }
            }

            if (bestX < 0 || bestH is null) break;

            g[bestX, bestY] = false;
            g[bestY, bestX] = false;
            foreach (int h in bestH)
            {
                g[h, bestY] = false; // Y — h becomes Y -> h
                if (g[bestX, h] && g[h, bestX])
                    g[h, bestX] = false; // X — h becomes X -> h
            }
            g = CompleteToCpdag(g, d);
        }

        var incoming = new HashSet<int>[d];
        for (int j = 0; j < d; j++)
        {
            incoming[j] = [];
            for (int i = 0; i < d; i++)
                if (g[i, j]) incoming[j].Add(i);
        }
        return incoming;
    }

    private static bool Adjacent(bool[,] g, int a, int b) => g[a, b] || g[b, a];

    private static List<int> Parents(bool[,] g, int d, int y)
    {
        var parents = new List<int>();
        for (int z = 0; z < d; z++)
            if (z != y && g[z, y] && !g[y, z]) parents.Add(z);
        return parents;
    }

    private static List<int> Neighbours(bool[,] g, int d, int y)
    {
        var neighbours = new List<int>();
        for (int z = 0; z < d; z++)
            if (z != y && g[z, y] && g[y, z]) neighbours.Add(z);
        return neighbours;
    }

    private static bool IsClique(bool[,] g, List<int> nodes)
    {
        for (int a = 0; a < nodes.Count; a++)
            for (int b = a + 1; b < nodes.Count; b++)
                if (!Adjacent(g, nodes[a], nodes[b])) return false;
        return true;
    }

    /// <summary>
    /// Every subset C of <paramref name="candidates"/> with at most <paramref name="maxSize"/> elements
    /// such that <paramref name="clique"/> ∪ C is a clique (<paramref name="clique"/> must already be
    /// one), including the empty set. Branches that break the clique are pruned, and no candidate is
    /// skipped because of its position in the list.
    /// </summary>
    private static IEnumerable<List<int>> CliqueExtensions(bool[,] g, List<int> clique, List<int> candidates, long maxSize)
    {
        var chosen = new List<int>();
        var results = new List<List<int>>();

        void Extend(int start)
        {
            results.Add(new List<int>(chosen));
            if (chosen.Count >= maxSize) return;
            for (int index = start; index < candidates.Count; index++)
            {
                int candidate = candidates[index];
                if (clique.Any(c => !Adjacent(g, c, candidate)) || chosen.Any(c => !Adjacent(g, c, candidate)))
                    continue;
                chosen.Add(candidate);
                Extend(index + 1);
                chosen.RemoveAt(chosen.Count - 1);
            }
        }

        Extend(0);
        return results;
    }

    /// <summary>
    /// True when a semi-directed path (every edge undirected or pointing forward) leads from
    /// <paramref name="from"/> to <paramref name="to"/> without visiting a node of <paramref name="blocked"/>.
    /// </summary>
    private static bool HasSemiDirectedPathAvoiding(bool[,] g, int d, int from, int to, List<int> blocked)
    {
        var visited = new bool[d];
        foreach (int b in blocked) visited[b] = true;
        visited[from] = true;
        var queue = new Queue<int>();
        queue.Enqueue(from);
        while (queue.Count > 0)
        {
            int current = queue.Dequeue();
            for (int next = 0; next < d; next++)
            {
                if (visited[next] || !g[current, next]) continue;
                if (next == to) return true;
                visited[next] = true;
                queue.Enqueue(next);
            }
        }
        return false;
    }

    /// <summary>
    /// Completes a PDAG to the CPDAG of its Markov equivalence class: a consistent DAG extension
    /// (Dor and Tarsi 1992), whose v-structures are kept directed and propagated with Meek's rules.
    /// A PDAG without a consistent extension is returned unchanged.
    /// </summary>
    private static bool[,] CompleteToCpdag(bool[,] pdag, int d)
    {
        var dag = ConsistentExtension(pdag, d);
        if (dag is null) return pdag;

        var cpdag = new bool[d, d];
        for (int i = 0; i < d; i++)
            for (int j = 0; j < d; j++)
                if (dag[i, j]) { cpdag[i, j] = true; cpdag[j, i] = true; }

        // v-structures a -> c <- b with a, b non-adjacent
        for (int c = 0; c < d; c++)
            for (int a = 0; a < d; a++)
            {
                if (!dag[a, c]) continue;
                for (int b = a + 1; b < d; b++)
                {
                    if (!dag[b, c] || dag[a, b] || dag[b, a]) continue;
                    cpdag[c, a] = false;
                    cpdag[c, b] = false;
                }
            }

        // Meek rules R1-R3 until nothing changes.
        bool changed = true;
        while (changed)
        {
            changed = false;
            for (int i = 0; i < d; i++)
                for (int j = 0; j < d; j++)
                {
                    if (i == j || !cpdag[i, j] || !cpdag[j, i]) continue;
                    if (MeekOrients(cpdag, d, i, j))
                    {
                        cpdag[j, i] = false;
                        changed = true;
                    }
                }
        }
        return cpdag;
    }

    /// <summary>Whether one of Meek's rules R1-R3 orients the undirected edge i — j as i -&gt; j.</summary>
    private static bool MeekOrients(bool[,] g, int d, int i, int j)
    {
        for (int k = 0; k < d; k++)
        {
            if (k == i || k == j) continue;
            bool kToI = g[k, i] && !g[i, k];
            // R1: k -> i — j, k and j non-adjacent
            if (kToI && !g[k, j] && !g[j, k]) return true;
            // R2: i -> k -> j
            if (g[i, k] && !g[k, i] && g[k, j] && !g[j, k]) return true;
        }

        // R3: i — k -> j and i — l -> j with k, l non-adjacent
        for (int k = 0; k < d; k++)
        {
            if (k == i || k == j || !(g[i, k] && g[k, i]) || !(g[k, j] && !g[j, k])) continue;
            for (int l = k + 1; l < d; l++)
            {
                if (l == i || l == j || !(g[i, l] && g[l, i]) || !(g[l, j] && !g[j, l])) continue;
                if (!g[k, l] && !g[l, k]) return true;
            }
        }
        return false;
    }

    /// <summary>
    /// Dor and Tarsi (1992): repeatedly removes a node x with no outgoing directed edge whose
    /// undirected neighbours are adjacent to every other node adjacent to x, directing those
    /// undirected edges into x. Null when no such node exists (no consistent extension).
    /// </summary>
    private static bool[,]? ConsistentExtension(bool[,] pdag, int d)
    {
        var work = (bool[,])pdag.Clone();
        var dag = new bool[d, d];
        for (int i = 0; i < d; i++)
            for (int j = 0; j < d; j++)
                if (pdag[i, j] && !pdag[j, i]) dag[i, j] = true;

        var alive = new bool[d];
        for (int i = 0; i < d; i++) alive[i] = true;

        for (int removed = 0; removed < d; removed++)
        {
            int sink = -1;
            for (int x = 0; x < d && sink < 0; x++)
            {
                if (!alive[x]) continue;
                bool hasOutgoing = false;
                for (int y = 0; y < d; y++)
                    if (alive[y] && work[x, y] && !work[y, x]) { hasOutgoing = true; break; }
                if (hasOutgoing) continue;

                bool ok = true;
                for (int y = 0; y < d && ok; y++)
                {
                    if (!alive[y] || y == x || !(work[x, y] && work[y, x])) continue;
                    for (int z = 0; z < d; z++)
                    {
                        if (!alive[z] || z == x || z == y) continue;
                        bool zAdjX = work[x, z] || work[z, x];
                        if (zAdjX && !(work[y, z] || work[z, y])) { ok = false; break; }
                    }
                }
                if (ok) sink = x;
            }

            if (sink < 0) return null;

            for (int y = 0; y < d; y++)
            {
                if (!alive[y] || y == sink) continue;
                if (work[sink, y] && work[y, sink]) dag[y, sink] = true;
                work[sink, y] = false;
                work[y, sink] = false;
            }
            alive[sink] = false;
        }
        return dag;
    }

    /// <summary>
    /// Checks if adding an edge from parent to child would create a cycle.
    /// </summary>
    protected static bool WouldCreateCycle(HashSet<int>[] parents, int from, int to)
    {
        var visited = new HashSet<int>();
        var queue = new Queue<int>();
        queue.Enqueue(from);

        while (queue.Count > 0)
        {
            int current = queue.Dequeue();
            if (current == to) return true;
            if (!visited.Add(current)) continue;

            foreach (int parent in parents[current])
                queue.Enqueue(parent);
        }

        return false;
    }

}
