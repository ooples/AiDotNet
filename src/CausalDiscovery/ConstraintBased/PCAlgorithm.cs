using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Models.Options;

namespace AiDotNet.CausalDiscovery.ConstraintBased;

/// <summary>
/// PC Algorithm — constraint-based causal discovery using conditional independence tests.
/// </summary>
/// <remarks>
/// <para>
/// The PC (Peter-Clark) algorithm learns a causal graph by:
/// <list type="number">
/// <item>Starting with a complete undirected graph</item>
/// <item>Removing the edge between two variables that are independent given some of the neighbours of one of
/// them, in the order-independent form of Colombo and Maathuis (2014)</item>
/// <item>Orienting the colliders x → y ← z, where y is in no set that separates x and z. By default a collider that
/// contradicts an earlier one is left out (<see cref="CausalDiscoveryOptions.ColliderPriority"/>)</item>
/// <item>Orienting every further edge that Meek's (1995) rules R1 to R3 determine</item>
/// </list>
/// An edge whose direction the data cannot tell stays undirected, so the result is a CPDAG. The defaults and results
/// are those of <c>causallearn.search.ConstraintBased.PC.pc</c>.
/// </para>
/// <para>
/// By default the independence test is Fisher's z-test of the partial correlation, which assumes linear relations with Gaussian
/// noise. A partial correlation that is undefined, because the conditioning set determines one of the two variables
/// exactly, does not remove an edge.
/// </para>
/// <para>
/// <b>For Beginners:</b> PC figures out which variables cause which by testing:
/// "Are X and Y still related after we account for other variables?" If X and Y
/// become unrelated (conditionally independent) given some set of variables, the
/// edge between them is removed. Then the edges whose direction follows from the pattern are given an arrow.
/// </para>
/// <para>
/// Reference: Spirtes, Glymour, and Scheines (2000), "Causation, Prediction, and Search".
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelDomain(ModelDomain.Causal)]
[ModelCategory(ModelCategory.CausalModel)]
[ModelCategory(ModelCategory.Statistical)]
[ModelTask(ModelTask.CausalInference)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Matrix<>), typeof(Matrix<>))]
[ResearchPaper("Causation, Prediction, and Search", "https://doi.org/10.7551/mitpress/1754.001.0001", Year = 2000, Authors = "Peter Spirtes, Clark Glymour, Richard Scheines")]
public class PCAlgorithm<T> : ConstraintBasedBase<T>
{
    /// <inheritdoc/>
    public override string Name => "PC Algorithm";

    /// <inheritdoc/>
    public override bool SupportsLatentConfounders => false;

    /// <inheritdoc/>
    public override bool SupportsNonlinear => false;

    /// <summary>
    /// Initializes the PC algorithm with optional configuration.
    /// </summary>
    /// <param name="options">
    /// <see cref="CausalDiscoveryOptions.SignificanceLevel"/> (default 0.05),
    /// <see cref="CausalDiscoveryOptions.MaxConditioningSetSize"/> (default: no limit),
    /// <see cref="CausalDiscoveryOptions.IndependenceTest"/> (default: Fisher's z-test),
    /// <see cref="CausalDiscoveryOptions.ColliderPriority"/> (default: the earlier collider),
    /// <see cref="CausalDiscoveryOptions.RequiredEdges"/> and <see cref="CausalDiscoveryOptions.ForbiddenEdges"/> (none)
    /// are used.
    /// </param>
    public PCAlgorithm(CausalDiscoveryOptions? options = null)
    {
        MaxConditioningSetSize = int.MaxValue;
        ApplyConstraintOptions(options);
        if (options?.ColliderPriority is not { } priority) return;
        if (!Enum.IsDefined(typeof(ColliderPriority), priority))
            throw new ArgumentOutOfRangeException(nameof(options), priority, "Unknown ColliderPriority.");
        _colliderPriority = priority;
    }

    private readonly ColliderPriority _colliderPriority = ColliderPriority.KeepExisting;

    private protected override MethodSpecificOptions HonouredOptions
        => MethodSpecificOptions.ColliderPriority | MethodSpecificOptions.RequiredEdges
            | MethodSpecificOptions.ForbiddenEdges | MethodSpecificOptions.IndependenceTest;

    /// <inheritdoc/>
    protected override Matrix<T> DiscoverStructureCore(Matrix<T> data)
    {
        int d = data.Columns;
        var statistics = StatisticsOf(data);
        var test = IndependenceTestOf(data);
        var (adjacent, separators) = StableSkeleton(test);

        var directed = new bool[d, d]; // directed[i, j]: an arrowhead at j; at both ends when colliders conflict
        for (int i = 0; i < d; i++)
            for (int j = 0; j < d; j++)
                directed[i, j] = adjacent[i, j] && Knowledge.Forbids(j, i);
        OrientColliders(test, adjacent, directed, separators);
        ApplyMeekRules(adjacent, directed);

        var marks = new EdgeEndpoint[d, d];
        for (int i = 0; i < d; i++)
            for (int j = 0; j < d; j++)
                if (adjacent[i, j]) marks[i, j] = directed[i, j] ? EdgeEndpoint.Arrow : EdgeEndpoint.Tail;

        DiscoveredEdgeMarks = marks;
        return StructuralWeights(statistics, marks);
    }

    /// <summary>Whether i -> j, with no arrowhead at i.</summary>
    private static bool Points(bool[,] directed, int i, int j) => directed[i, j] && !directed[j, i];

    /// <summary>
    /// Every (i, j, k) with edges i - j - k. The order decides the result when test results contradict each other; it is
    /// the order of causal-learn, where the edges without an arrow at their second variable come first.
    /// </summary>
    private static List<(int I, int J, int K)> Triples(bool[,] adjacent, bool[,] directed)
    {
        int d = adjacent.GetLength(0);
        var pairs = new List<(int From, int To)>();
        foreach (bool arrow in new[] { false, true })
            for (int j = 0; j < d; j++)
                for (int i = 0; i < d; i++)
                    if (adjacent[i, j] && directed[i, j] == arrow) pairs.Add((i, j));

        var outgoing = new List<int>[d];
        for (int i = 0; i < d; i++) outgoing[i] = new List<int>();
        foreach (var (from, to) in pairs) outgoing[from].Add(to);

        var triples = new List<(int I, int J, int K)>();
        foreach (var (i, j) in pairs)
            foreach (int k in outgoing[j])
                if (k != i) triples.Add((i, j, k));
        return triples;
    }

    /// <summary>
    /// Orients x -> y &lt;- z for every pair x, z that is not adjacent, has the common neighbour y and was separated
    /// without it, unless one of the two arrows is forbidden. <see cref="ColliderPriority"/> settles conflicts.
    /// </summary>
    private void OrientColliders(IIndependenceTest test, bool[,] adjacent, bool[,] directed,
        Dictionary<(int, int), HashSet<int>> separators)
    {
        IEnumerable<(int X, int Y, int Z)> colliders = Triples(adjacent, directed)
            .Where(t => t.I < t.K && !adjacent[t.I, t.K] && !separators[(t.I, t.K)].Contains(t.J)
                && !Knowledge.Forbids(t.I, t.J) && !Knowledge.Forbids(t.K, t.J))
            .ToList();
        if (_colliderPriority == ColliderPriority.StrongestFirst)
            colliders = colliders.OrderBy(t => LargestPValue(test, adjacent, t, withMiddle: true)).ToList();
        else if (_colliderPriority == ColliderPriority.StrongestFirstByPValue)
            colliders = colliders.OrderByDescending(t => LargestPValue(test, adjacent, t, withMiddle: false)).ToList();

        foreach (var (x, y, z) in colliders)
        {
            if (_colliderPriority == ColliderPriority.Overwrite)
            {
                directed[y, x] = false;
                directed[y, z] = false;
            }
            else if (_colliderPriority != ColliderPriority.Bidirected
                     && (Points(directed, y, x) || Points(directed, y, z)))
            {
                continue;
            }

            directed[x, y] = true;
            directed[z, y] = true;
        }
    }

    /// <summary>The largest p-value of the outer variables of a triple over all sets of neighbours of either that contain,
    /// or don't contain, the middle one.</summary>
    private static double LargestPValue(IIndependenceTest test, bool[,] adjacent, (int X, int Y, int Z) triple,
        bool withMiddle)
    {
        double largest = -1;
        foreach (int end in new[] { triple.X, triple.Z })
        {
            var neighbours = Enumerable.Range(0, test.Variables).Where(v => adjacent[end, v]).ToArray();
            for (int size = 0; size <= neighbours.Length; size++)
            {
                foreach (int[] subset in Subsets(neighbours.Length, size))
                {
                    var given = subset.Select(index => neighbours[index]).ToArray();
                    if (given.Contains(triple.Y) != withMiddle) continue;
                    largest = Math.Max(largest, test.PValue(triple.X, triple.Z, given, size));
                }
            }
        }

        return largest;
    }

    /// <summary>
    /// Applies Meek's rules R1 to R3 until no edge changes. An orientation that would close a directed cycle, which
    /// only contradictory test results can ask for, is left out, and so is a forbidden one.
    /// </summary>
    private void ApplyMeekRules(bool[,] adjacent, bool[,] directed)
    {
        int d = adjacent.GetLength(0);
        var triples = Triples(adjacent, directed);
        var open = triples.Where(t => !adjacent[t.I, t.K]).ToList();
        var triangles = triples.Where(t => adjacent[t.I, t.K]).ToList();

        bool Undirected(int a, int b) => adjacent[a, b] && !directed[a, b] && !directed[b, a];

        bool Orient(int from, int to)
        {
            if (Knowledge.Forbids(from, to) || Reaches(directed, to, from)) return false;
            directed[from, to] = true;
            return true;
        }

        bool changed = true;
        while (changed)
        {
            changed = false;

            // R1: i -> j — k with i and k not adjacent gives j -> k.
            foreach (var (i, j, k) in open)
                if (Points(directed, i, j) && Undirected(j, k)) changed |= Orient(j, k);

            // R2: i -> j -> k and i — k gives i -> k.
            foreach (var (i, j, k) in triangles)
                if (Points(directed, i, j) && Points(directed, j, k) && Undirected(i, k)) changed |= Orient(i, k);

            // R3: i — j -> l, i — k -> l and i — l with j and k not adjacent gives i -> l.
            foreach (var (i, j, l) in triangles)
            {
                if (!Undirected(i, j) || !Points(directed, j, l) || !Undirected(i, l)) continue;
                for (int k = j + 1; k < d; k++)
                {
                    if (k == l || k == i || adjacent[j, k] || !Undirected(i, k) || !Points(directed, k, l)) continue;
                    if (!Undirected(i, l)) break;
                    changed |= Orient(i, l);
                }
            }
        }
    }

    /// <summary>Whether a path of edges with one arrowhead leads from <paramref name="start"/> to
    /// <paramref name="target"/>.</summary>
    private static bool Reaches(bool[,] directed, int start, int target)
    {
        int d = directed.GetLength(0);
        var oneWay = new bool[d, d];
        for (int i = 0; i < d; i++)
            for (int j = 0; j < d; j++)
                oneWay[i, j] = Points(directed, i, j);
        return HasDirectedPath(oneWay, start, target);
    }
}
