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
/// <item>Orienting the colliders x → y ← z, where y is in no set that separates x and z. A collider that contradicts
/// an earlier one is left out</item>
/// <item>Orienting every further edge that Meek's (1995) rules R1 to R3 determine</item>
/// </list>
/// An edge whose direction the data cannot tell stays undirected, so the result is a CPDAG. The defaults and results
/// are those of <c>causallearn.search.ConstraintBased.PC.pc</c>.
/// </para>
/// <para>
/// The independence test is Fisher's z-test of the partial correlation, which assumes linear relations with Gaussian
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
    /// <see cref="CausalDiscoveryOptions.SignificanceLevel"/> (default 0.05) and
    /// <see cref="CausalDiscoveryOptions.MaxConditioningSetSize"/> (default: no limit) are used.
    /// </param>
    public PCAlgorithm(CausalDiscoveryOptions? options = null)
    {
        MaxConditioningSetSize = int.MaxValue;
        ApplyConstraintOptions(options);
    }

    /// <inheritdoc/>
    protected override Matrix<T> DiscoverStructureCore(Matrix<T> data)
    {
        int d = data.Columns;
        var statistics = StatisticsOf(data);
        var (adjacent, separators) = StableSkeleton(statistics);

        var directed = new bool[d, d]; // directed[i, j]: i -> j
        OrientColliders(adjacent, directed, separators);
        ApplyMeekRules(adjacent, directed);

        var marks = new EdgeEndpoint[d, d];
        for (int i = 0; i < d; i++)
            for (int j = 0; j < d; j++)
                if (adjacent[i, j]) marks[i, j] = directed[i, j] ? EdgeEndpoint.Arrow : EdgeEndpoint.Tail;

        DiscoveredEdgeMarks = marks;
        return StructuralWeights(statistics, marks);
    }

    /// <summary>
    /// Orients x -> y &lt;- z for every pair x, z that is not adjacent, has the common neighbour y and was separated
    /// without it, unless an earlier collider already points from y to x or z.
    /// </summary>
    private static void OrientColliders(bool[,] adjacent, bool[,] directed,
        Dictionary<(int, int), HashSet<int>> separators)
    {
        int d = adjacent.GetLength(0);
        for (int y = 0; y < d; y++)
        {
            for (int x = 0; x < d; x++)
            {
                if (!adjacent[x, y]) continue;
                for (int z = x + 1; z < d; z++)
                {
                    if (z == y || !adjacent[z, y] || adjacent[x, z] || separators[(x, z)].Contains(y)) continue;
                    if (directed[y, x] || directed[y, z]) continue;
                    directed[x, y] = true;
                    directed[z, y] = true;
                }
            }
        }
    }

    /// <summary>
    /// Applies Meek's rules R1 to R3 until no edge changes. An orientation that would close a directed cycle, which
    /// only contradictory test results can ask for, is left out.
    /// </summary>
    /// <remarks>
    /// The order of the triples decides the result when test results contradict each other; it is the order of
    /// causal-learn, where the edges without an arrow at their second variable come first.
    /// </remarks>
    private static void ApplyMeekRules(bool[,] adjacent, bool[,] directed)
    {
        int d = adjacent.GetLength(0);
        var pairs = new List<(int From, int To)>();
        foreach (bool arrow in new[] { false, true })
            for (int j = 0; j < d; j++)
                for (int i = 0; i < d; i++)
                    if (adjacent[i, j] && directed[i, j] == arrow) pairs.Add((i, j));

        var open = new List<(int I, int J, int K)>();
        var triangles = new List<(int I, int J, int K)>();
        foreach (var (i, j) in pairs)
        {
            foreach (var (from, k) in pairs)
            {
                if (from != j || k == i) continue;
                if (adjacent[i, k]) triangles.Add((i, j, k));
                else open.Add((i, j, k));
            }
        }

        bool Undirected(int a, int b) => adjacent[a, b] && !directed[a, b] && !directed[b, a];

        bool Orient(int from, int to)
        {
            if (HasDirectedPath(directed, to, from)) return false;
            directed[from, to] = true;
            return true;
        }

        bool changed = true;
        while (changed)
        {
            changed = false;

            // R1: i -> j — k with i and k not adjacent gives j -> k.
            foreach (var (i, j, k) in open)
                if (directed[i, j] && Undirected(j, k)) changed |= Orient(j, k);

            // R2: i -> j -> k and i — k gives i -> k.
            foreach (var (i, j, k) in triangles)
                if (directed[i, j] && directed[j, k] && Undirected(i, k)) changed |= Orient(i, k);

            // R3: i — j -> l, i — k -> l and i — l with j and k not adjacent gives i -> l.
            foreach (var (i, j, l) in triangles)
            {
                if (!Undirected(i, j) || !directed[j, l] || !Undirected(i, l)) continue;
                for (int k = j + 1; k < d; k++)
                {
                    if (k == l || k == i || adjacent[j, k] || !Undirected(i, k) || !directed[k, l]) continue;
                    if (!Undirected(i, l)) break;
                    changed |= Orient(i, l);
                }
            }
        }
    }
}
