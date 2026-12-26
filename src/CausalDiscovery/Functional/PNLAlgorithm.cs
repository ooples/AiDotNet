using AiDotNet.Attributes;
using AiDotNet.CausalDiscovery.ConstraintBased;
using AiDotNet.Enums;
using AiDotNet.Models.Options;

namespace AiDotNet.CausalDiscovery.Functional;

/// <summary>
/// PNL (Post-Nonlinear Causal Model) — x = f2(f1(parents) + e).
/// </summary>
/// <remarks>
/// <para>
/// PNL extends the Additive Noise Model by allowing a post-nonlinear distortion f2: every variable is
/// x = f2(f1(parents) + e), where f1 is the causal mechanism, e a disturbance independent of the parents and f2 an
/// invertible distortion. For more than two variables the paper (Section 4) proceeds in two steps:
/// <list type="number">
/// <item>Conditional independence tests (the PC algorithm) find the equivalence class: which variables are adjacent, and
/// the directions that follow from the independences alone.</item>
/// <item>For the directions this leaves open, each acyclic graph of the class is checked. The disturbance of every
/// variable is estimated as l2(x) - l1(parents), with l1 and l2 multi-layer perceptrons that minimize its mutual
/// information with the parents (Section 3). The graph is plausible if a kernel independence test (HSIC) accepts that
/// each disturbance is independent of the variable's parents (Theorem 11).</item>
/// </list>
/// </para>
/// <para>
/// An edge gets the direction that all plausible graphs agree on. If they disagree, both directions fit the model and
/// the data cannot tell them apart; if no graph is plausible, the data do not follow the model. In both cases the edge
/// is reported without a direction (an undirected edge). The directed edges never form a cycle.
/// </para>
/// <para>
/// <b>For Beginners:</b> Sometimes the relationship between cause and effect has two layers
/// of nonlinearity: first the cause produces an effect through some function, then
/// that result gets distorted by another function (like a sensor with nonlinear response).
/// PNL can handle this double-nonlinearity by "undoing" the outer distortion before
/// testing for the cause-effect direction.
/// </para>
/// <para>
/// Reference: Zhang and Hyvarinen (2009), "On the Identifiability of the
/// Post-Nonlinear Causal Model", UAI.
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelDomain(ModelDomain.Causal)]
[ModelCategory(ModelCategory.CausalModel)]
[ModelCategory(ModelCategory.Statistical)]
[ModelTask(ModelTask.CausalInference)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Matrix<>), typeof(Matrix<>))]
[ResearchPaper("On the Identifiability of the Post-Nonlinear Causal Model", "https://auai.org/uai2009/papers/UAI2009_0172_7af15a82e72625cee10a906ac00f34b0.pdf", Year = 2009, Authors = "Kun Zhang, Aapo Hyvarinen")]
public class PNLAlgorithm<T> : FunctionalBase<T>
{
    /// <summary>
    /// The most samples used by the kernel tests and the model fits, whose cost grows with the cube and the square of the
    /// number of samples. Longer data is subsampled without replacement.
    /// </summary>
    private const int MaxTestSamples = 1000;

    private readonly double? _minimumCorrelation;
    private readonly double _alpha = 0.05;
    private readonly int? _maxConditioningSetSize;
    private readonly int _seed;

    /// <inheritdoc/>
    public override string Name => "PNL";

    /// <inheritdoc/>
    public override bool SupportsNonlinear => true;

    /// <summary>
    /// Initializes PNL with optional configuration.
    /// </summary>
    /// <param name="options">
    /// <see cref="CausalDiscoveryOptions.SignificanceLevel"/> of all independence tests (default 0.05),
    /// <see cref="CausalDiscoveryOptions.MaxConditioningSetSize"/> of the first step (default: no limit),
    /// <see cref="CausalDiscoveryOptions.EdgeThreshold"/>, an absolute correlation below which an edge is left out
    /// (default: none, since a nonlinear effect can have no correlation), and
    /// <see cref="CausalDiscoveryOptions.Seed"/> of the model fits (default 42) are used.
    /// </param>
    public PNLAlgorithm(CausalDiscoveryOptions? options = null)
    {
        RejectForeignOptions(options);
        _seed = options?.Seed ?? 42;
        if (options is null) return;
        if (options.EdgeThreshold is { } threshold) _minimumCorrelation = Math.Max(0, Math.Min(1, threshold));
        if (options.SignificanceLevel is { } alpha)
        {
            if (!(alpha > 0 && alpha < 1))
                throw new ArgumentOutOfRangeException(nameof(options), alpha, "SignificanceLevel must be between 0 and 1.");
            _alpha = alpha;
        }

        _maxConditioningSetSize = options.MaxConditioningSetSize;
    }

    /// <inheritdoc/>
    protected override Matrix<T> DiscoverStructureCore(Matrix<T> data)
    {
        int d = data.Columns;
        var random = Tensors.Helpers.RandomHelper.CreateSeededRandom(_seed);
        var sample = data.Rows > MaxTestSamples ? SampleRows(data, random) : data;

        // Step 1: the equivalence class, with the kernel test because the dependences are nonlinear.
        var equivalenceClass = new PCAlgorithm<T>(new CausalDiscoveryOptions
        {
            SignificanceLevel = _alpha,
            MaxConditioningSetSize = _maxConditioningSetSize,
            IndependenceTest = ConditionalIndependenceTest.Kernel
        }).DiscoverStructure(sample);

        var orientation = new PartialOrientation(d);
        for (int i = 0; i < d; i++)
            for (int j = 0; j < d; j++)
                if (i != j && equivalenceClass.HasEdge(i, j))
                    orientation.Connect(i, j, directed: equivalenceClass.GetEndpoints(i, j) == (EdgeEndpoint.Tail, EdgeEndpoint.Arrow));
        orientation.ReopenCycles();

        // Step 2: the directions the independences leave open.
        if (sample.Rows >= HsicTest.MinimumSamples)
        {
            var plausibility = new Plausibility(CausalTensorHelpers.ToDoubles(Tensor<T>.FromMatrix(sample)),
                sample.Rows, d, _alpha, random);
            foreach (var edges in orientation.OpenComponents())
            {
                var agreed = AgreedDirections(orientation, edges, plausibility);
                foreach (var (from, to) in agreed) orientation.Orient(from, to);
            }
        }

        var statistics = StatisticsOf(data);
        var marks = new EdgeEndpoint[d, d];
        for (int i = 0; i < d; i++)
        {
            for (int j = 0; j < d; j++)
            {
                if (!orientation.Adjacent[i, j] || Math.Abs(statistics.Correlation(i, j)) < _minimumCorrelation) continue;
                marks[i, j] = orientation.Directed[i, j] ? EdgeEndpoint.Arrow : EdgeEndpoint.Tail;
            }
        }

        DiscoveredEdgeMarks = marks;
        return StructuralWeights(statistics, marks);
    }

    /// <summary><see cref="MaxTestSamples"/> rows without replacement, in their original order.</summary>
    private Matrix<T> SampleRows(Matrix<T> data, Random random)
    {
        var rows = Enumerable.Range(0, data.Rows).ToArray();
        for (int i = 0; i < MaxTestSamples; i++)
        {
            int other = i + random.Next(rows.Length - i);
            (rows[i], rows[other]) = (rows[other], rows[i]);
        }

        var chosen = rows.Take(MaxTestSamples).OrderBy(row => row).ToArray();
        return Engine.TensorIndexSelect(Tensor<T>.FromMatrix(data), new Tensor<int>(chosen, new[] { chosen.Length }), 0)
            .ToMatrix();
    }

    /// <summary>
    /// The directions of <paramref name="edges"/> that all plausible graphs of the equivalence class have in common.
    /// </summary>
    private static List<(int From, int To)> AgreedDirections(PartialOrientation orientation, List<(int A, int B)> edges,
        Plausibility plausibility)
    {
        var seen = new HashSet<(int From, int To)>();
        bool anyGraph = false;
        Search(orientation, newColliders: false);

        // Contradictory test results can describe a class without any graph. Its adjacencies are then all there is.
        if (!anyGraph) Search(orientation, newColliders: true);
        return edges.SelectMany(edge => new[] { edge, (edge.B, edge.A) })
            .Where(edge => seen.Contains(edge) && !seen.Contains((edge.Item2, edge.Item1)))
            .Select(edge => (edge.Item1, edge.Item2)).ToList();

        // Returns false to stop: once both directions of every edge were seen, further graphs add nothing.
        bool Search(PartialOrientation graph, bool newColliders)
        {
            if (!graph.Propagate(edges, newColliders)) return true;

            var open = edges.Where(edge => graph.IsOpen(edge.A, edge.B)).ToList();
            anyGraph |= open.Count == 0;
            var settled = edges.SelectMany(edge => new[] { edge.A, edge.B }).Distinct()
                .Where(node => !open.Any(edge => edge.A == node || edge.B == node));
            if (settled.Any(node => !plausibility.Accepts(node, graph.Parents(node)))) return true;
            if (open.Count == 0)
            {
                foreach (var (a, b) in edges) seen.Add(graph.Directed[a, b] ? (a, b) : (b, a));
                return seen.Count < 2 * edges.Count;
            }

            var (first, second) = open[0];
            foreach (var (from, to) in new[] { (first, second), (second, first) })
            {
                var next = graph.Clone();
                next.Orient(from, to);
                if (!Search(next, newColliders)) return false;
            }

            return true;
        }
    }

    /// <summary>Whether the disturbance of a variable is independent of a set of parents, by HSIC.</summary>
    private sealed class Plausibility
    {
        private readonly double[][] _columns;
        private readonly double _alpha;
        private readonly int _seed;
        private readonly Dictionary<string, bool> _known = new();

        public Plausibility(double[] values, int samples, int variables, double alpha, Random random)
        {
            _alpha = alpha;
            _seed = random.Next();
            _columns = new double[variables][];
            for (int j = 0; j < variables; j++)
            {
                var column = new double[samples];
                CausalColumns.Center(values, variables, j, column);
                double deviation = Math.Sqrt(column.Sum(v => v * v) / samples);
                for (int i = 0; i < samples && deviation > 0; i++) column[i] /= deviation;
                _columns[j] = column;
            }
        }

        public bool Accepts(int variable, int[] parents)
        {
            if (parents.Length == 0) return true;
            string key = $"{variable}|{string.Join(",", parents)}";
            if (_known.TryGetValue(key, out bool accepted)) return accepted;

            var causes = parents.Select(parent => _columns[parent]).ToArray();
            var disturbance = PostNonlinearFit.Disturbance(_columns[variable], causes,
                Tensors.Helpers.RandomHelper.CreateSeededRandom(_seed));
            return _known[key] = HsicTest.PValue(new HsicTest.Kernel(disturbance), new HsicTest.Kernel(causes)) > _alpha;
        }
    }

    /// <summary>A graph in which some edges have a direction and the others are still open.</summary>
    private sealed class PartialOrientation
    {
        private readonly int _count;

        public PartialOrientation(int count)
        {
            _count = count;
            Adjacent = new bool[count, count];
            Directed = new bool[count, count];
        }

        public bool[,] Adjacent { get; private set; }

        /// <summary>[i, j]: the edge i -> j.</summary>
        public bool[,] Directed { get; private set; }

        public PartialOrientation Clone()
            => new(_count) { Adjacent = Adjacent, Directed = (bool[,])Directed.Clone() };

        public void Connect(int from, int to, bool directed)
        {
            Adjacent[from, to] = Adjacent[to, from] = true;
            if (directed) Directed[from, to] = true;
        }

        public void Orient(int from, int to) => Directed[from, to] = true;

        public bool IsOpen(int a, int b) => Adjacent[a, b] && !Directed[a, b] && !Directed[b, a];

        public int[] Parents(int node) => Enumerable.Range(0, _count).Where(parent => Directed[parent, node]).ToArray();

        /// <summary>
        /// Opens every edge on a directed cycle again. Only contradictory independence test results lead to one, and then
        /// none of its directions is known.
        /// </summary>
        public void ReopenCycles()
        {
            var cyclic = new List<(int From, int To)>();
            for (int i = 0; i < _count; i++)
                for (int j = 0; j < _count; j++)
                    if (Directed[i, j] && HasDirectedPath(Directed, j, i)) cyclic.Add((i, j));
            foreach (var (from, to) in cyclic) Directed[from, to] = false;
        }

        /// <summary>The open edges, grouped by the connected components they form.</summary>
        public List<List<(int A, int B)>> OpenComponents()
        {
            var component = Enumerable.Range(0, _count).ToArray();
            var open = new List<(int A, int B)>();
            for (int i = 0; i < _count; i++)
                for (int j = i + 1; j < _count; j++)
                    if (IsOpen(i, j)) open.Add((i, j));
            foreach (var (a, b) in open)
            {
                int from = component[a], to = component[b];
                for (int v = 0; v < _count; v++)
                    if (component[v] == from) component[v] = to;
            }

            return open.GroupBy(edge => component[edge.A]).Select(group => group.ToList()).ToList();
        }

        /// <summary>
        /// Directs every open edge that has only one direction left which closes no cycle and, unless
        /// <paramref name="newColliders"/> is set, creates no collider that the equivalence class doesn't have. Returns
        /// false if some edge has none left.
        /// </summary>
        public bool Propagate(List<(int A, int B)> edges, bool newColliders)
        {
            bool changed = true;
            while (changed)
            {
                changed = false;
                foreach (var (a, b) in edges)
                {
                    if (!IsOpen(a, b)) continue;
                    bool forward = Allows(a, b, newColliders), backward = Allows(b, a, newColliders);
                    if (!forward && !backward) return false;
                    if (forward && backward) continue;
                    if (forward) Orient(a, b);
                    else Orient(b, a);
                    changed = true;
                }
            }

            return true;
        }

        private bool Allows(int from, int to, bool newColliders)
            => !HasDirectedPath(Directed, to, from)
                && (newColliders || !Enumerable.Range(0, _count)
                    .Any(other => other != from && Directed[other, to] && !Adjacent[other, from]));
    }
}
